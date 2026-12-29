"""SHAP-IQ feature-interaction explainer for multi-time-series forecasting models."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from xeries.core.base import AttributionExplainer
from xeries.core.types import InteractionValuesResult, ModelProtocol, ScaleSpace

if TYPE_CHECKING:
    from numpy.typing import NDArray

SHAPIQIndex = Literal["k-SII", "SII", "STII", "FSII", "BII", "SV", "BV", "FBII"]
SHAPIQExplainerType = Literal["auto", "tree", "tabular"]
SHAPIQBackgroundStrategy = Literal["series", "global"]
SHAPIQImputer = Literal["marginal", "baseline", "conditional"]


class ConditionalSHAPIQ(AttributionExplainer):
    """Multi-series Shapley Interaction Quantification (SHAP-IQ) explainer.

    Wraps :class:`shapiq.TreeExplainer` (exact TreeSHAP-IQ for tree ensembles
    such as RandomForest, ExtraTrees, LightGBM, XGBoost) and
    :class:`shapiq.TabularExplainer` (model-agnostic fallback with series-aware
    or global conditional backgrounds) behind the unified ``xeries`` API.

    Key multi-series features:
    - Automatically unwraps ``SkforecastAdapter`` / ``SklearnAdapter`` via
      :meth:`~xeries.adapters.BaseAdapter.get_underlying_model`.
    - Preserves ``_level_skforecast`` as an explicit model feature player so
      series-by-exogenous interactions (e.g. ``(_level_skforecast, promo_a)``)
      are explained directly.
    - Decodes ordinal series codes back to human-readable series names via
      ``forecaster.encoding_mapping_`` when available.
    - Tracks per-sample ``timestamps`` for day-level transient interaction
      analysis via :meth:`~xeries.core.types.InteractionValuesResult.local_interactions`.
    - Uses batched ``explain_X(..., n_jobs=...)`` and optional row ``mask`` filtering.

    Example:
        >>> from xeries import ConditionalSHAPIQ
        >>> explainer = ConditionalSHAPIQ(adapter, max_order=2, index="k-SII")
        >>> result = explainer.explain(X_train, mask=(X_train["promo_a"] == 1))
        >>> print(result.top_interactions(k=5))
    """

    SUPPORTED_INDICES: tuple[str, ...] = ("k-SII", "SII", "STII", "FSII", "BII", "SV", "BV", "FBII")
    TREE_SUPPORTED_INDICES: tuple[str, ...] = ("k-SII", "SII", "STII", "FSII", "BII", "SV")
    SUPPORTED_EXPLAINER_TYPES: tuple[str, ...] = ("auto", "tree", "tabular")
    SUPPORTED_BACKGROUND_STRATEGIES: tuple[str, ...] = ("series", "global")
    SUPPORTED_IMPUTERS: tuple[str, ...] = ("marginal", "baseline", "conditional")
    SUPPORTED_OUTPUT_SCALES: tuple[str, ...] = ("model", "original")

    def __init__(
        self,
        model: ModelProtocol | Any,
        background_data: pd.DataFrame | None = None,
        *,
        series_col: str = "level",
        time_col: str | None = None,
        max_order: int = 2,
        min_order: int = 0,
        index: SHAPIQIndex = "k-SII",
        explainer_type: SHAPIQExplainerType = "auto",
        background_strategy: SHAPIQBackgroundStrategy = "series",
        n_background_samples: int = 100,
        imputer: SHAPIQImputer = "marginal",
        budget: int | None = None,
        n_jobs: int | None = None,
        random_state: int | None = None,
        explainer: Any | None = None,
        series_scalers: Mapping[Any, Any] | Any | None = None,
        output_scale: ScaleSpace = "model",
    ) -> None:
        """Initialize the ConditionalSHAPIQ explainer.

        Args:
            model: Fitted model or ``BaseAdapter`` (e.g. ``SkforecastAdapter``,
                ``SklearnAdapter``).
            background_data: Background dataset for ``TabularExplainer``. Optional
                for tree models; required when using ``explainer_type="tabular"``
                or auto-detected non-tree models.
            series_col: Column or MultiIndex level containing series identifiers.
                Automatically falls back to ``"_level_skforecast"`` when set to
                ``"level"``.
            time_col: Optional column or MultiIndex level containing timestamps.
            max_order: Maximum interaction order (default ``2`` for pairwise).
            min_order: Minimum interaction order (default ``0``).
            index: Shapley interaction index (default ``"k-SII"``).
            explainer_type: ``"auto"``, ``"tree"``, or ``"tabular"``.
            background_strategy: ``"series"`` (series-specific conditional
                backgrounds) or ``"global"`` (tabular path only).
            n_background_samples: Maximum background rows sampled per series/globally.
            imputer: Tabular imputer (``"marginal"``, ``"baseline"``, or
                ``"conditional"``).
            budget: Optional approximation budget for ``TabularExplainer``.
            n_jobs: Number of parallel workers forwarded to ``explain_X``.
            random_state: Seed for ``np.random.default_rng`` (deterministic sampling).
            explainer: Optional pre-built ``shapiq`` explainer instance.
            series_scalers: Optional fitted affine scaler or per-series dict
                ``{series_id: scaler}``. Auto-extracted from ``model.get_series_transformers()``
                when omitted.
            output_scale: ``"model"`` (default) or ``"original"`` (back-transform
                interactions into original target units via exact affine scaling).

        Raises:
            ImportError: If optional dependency ``shapiq`` is not installed.
            ValueError: If parameters are invalid, ``background_data`` is missing
                for tabular models, or a tree model has degenerate single-leaf trees.
        """
        self._validate_params(
            index=index,
            max_order=max_order,
            min_order=min_order,
            explainer_type=explainer_type,
            background_strategy=background_strategy,
            imputer=imputer,
        )
        if output_scale not in self.SUPPORTED_OUTPUT_SCALES:
            raise ValueError(
                f"Unsupported output_scale '{output_scale}'. "
                f"Choose from {self.SUPPORTED_OUTPUT_SCALES}."
            )

        bg_for_base = background_data if background_data is not None else pd.DataFrame()
        super().__init__(model, bg_for_base, random_state)

        self._has_background_data = background_data is not None
        self.series_col = series_col
        self.time_col = time_col
        self.max_order = max_order
        self.min_order = min_order
        self.index: SHAPIQIndex = index
        self.explainer_type: SHAPIQExplainerType = explainer_type
        self.background_strategy: SHAPIQBackgroundStrategy = background_strategy
        self.n_background_samples = n_background_samples
        self.imputer: SHAPIQImputer = imputer
        self.budget = budget
        self.n_jobs = n_jobs
        self.output_scale: ScaleSpace = output_scale
        self._external_explainer = explainer

        unwrap = getattr(model, "get_underlying_model", None)
        self._raw_model: Any = unwrap() if callable(unwrap) else model
        self._series_code_to_name: dict[int, Any] = self._extract_series_code_mapping(model)

        if series_scalers is not None:
            self.series_scalers: Mapping[Any, Any] | Any | None = series_scalers
        else:
            get_tf = getattr(model, "get_series_transformers", None)
            extracted = get_tf() if callable(get_tf) else {}
            self.series_scalers = extracted if extracted else None

        if self.output_scale == "original" and self.series_scalers is None:
            raise ValueError(
                "output_scale='original' requires series_scalers or an adapter with "
                "fitted transformer_series_ (via get_series_transformers())."
            )

        self._shapiq: Any = None
        self._explainer: Any = None
        self._resolved_type: Literal["tree", "tabular"] = "tree"
        self._series_backgrounds: dict[Any, pd.DataFrame] = {}
        self._global_background: pd.DataFrame | None = None

        self._initialize()

    @classmethod
    def _validate_params(
        cls,
        *,
        index: str,
        max_order: int,
        min_order: int,
        explainer_type: str,
        background_strategy: str,
        imputer: str,
    ) -> None:
        if index not in cls.SUPPORTED_INDICES:
            raise ValueError(f"Unsupported index '{index}'. Choose from {cls.SUPPORTED_INDICES}.")
        if max_order < 1:
            raise ValueError(f"max_order must be >= 1, got {max_order}.")
        if min_order < 0 or min_order > max_order:
            raise ValueError(
                f"min_order must satisfy 0 <= min_order <= max_order ({max_order}), "
                f"got {min_order}."
            )
        if explainer_type not in cls.SUPPORTED_EXPLAINER_TYPES:
            raise ValueError(
                f"Unsupported explainer_type '{explainer_type}'. "
                f"Choose from {cls.SUPPORTED_EXPLAINER_TYPES}."
            )
        if background_strategy not in cls.SUPPORTED_BACKGROUND_STRATEGIES:
            raise ValueError(
                f"Unsupported background_strategy '{background_strategy}'. "
                f"Choose from {cls.SUPPORTED_BACKGROUND_STRATEGIES}."
            )
        if imputer not in cls.SUPPORTED_IMPUTERS:
            raise ValueError(
                f"Unsupported imputer '{imputer}'. Choose from {cls.SUPPORTED_IMPUTERS}."
            )

    @staticmethod
    def _extract_series_code_mapping(model: Any) -> dict[int, Any]:
        """Extract ordinal code -> series name mapping from a skforecast adapter if present."""
        forecaster = getattr(model, "forecaster", None)
        if forecaster is None:
            return {}
        encoding_mapping = getattr(forecaster, "encoding_mapping_", None)
        if isinstance(encoding_mapping, dict):
            return {int(code): name for name, code in encoding_mapping.items()}
        series_names = getattr(forecaster, "series_names_in_", None)
        if series_names is not None:
            return {int(i): name for i, name in enumerate(series_names)}
        return {}

    def _initialize(self) -> None:
        """Import shapiq lazily, detect explainer backend, and prepare backgrounds."""
        try:
            import shapiq

            self._shapiq = shapiq
        except ImportError as exc:
            raise ImportError(
                "shapiq package is required for ConditionalSHAPIQ. "
                "Install it with: pip install xeries[shapiq]"
            ) from exc

        if self._external_explainer is not None:
            self._explainer = self._external_explainer
            name = type(self._external_explainer).__name__.lower()
            self._resolved_type = "tree" if "tree" in name else "tabular"
            return

        if self.explainer_type == "auto":
            self._resolved_type = "tree" if self._is_tree_supported(self._raw_model) else "tabular"
        else:
            self._resolved_type = self.explainer_type

        if self._resolved_type == "tree":
            if self.index not in self.TREE_SUPPORTED_INDICES:
                raise ValueError(
                    f"Index '{self.index}' is not supported by shapiq.TreeExplainer. "
                    f"Choose from {self.TREE_SUPPORTED_INDICES} or use explainer_type='tabular'."
                )
            self._explainer = self._create_tree_explainer()
        else:
            if not self._has_background_data or self.background_data.empty:
                raise ValueError(
                    "background_data is required when using ConditionalSHAPIQ with "
                    "TabularExplainer (non-tree models or explainer_type='tabular')."
                )
            self._prepare_backgrounds()

    def _is_tree_supported(self, raw_model: Any) -> bool:
        """Return True if raw_model is supported by shapiq.TreeExplainer."""
        try:
            from shapiq.explainer.tree.validation import SUPPORTED_MODELS
        except ImportError:
            SUPPORTED_MODELS = set()

        cls = type(raw_model)
        full_name = f"{cls.__module__}.{cls.__qualname__}"
        short_name = f"{cls.__module__}.{cls.__name__}"
        if full_name in SUPPORTED_MODELS or short_name in SUPPORTED_MODELS:
            return True

        # Fallback: check base classes against SUPPORTED_MODELS
        for base in cls.__mro__:
            if f"{base.__module__}.{base.__qualname__}" in SUPPORTED_MODELS:
                return True
        return False

    def _create_tree_explainer(self) -> Any:
        """Instantiate shapiq.TreeExplainer with guard for degenerate single-leaf trees."""
        try:
            return self._shapiq.TreeExplainer(
                self._raw_model,
                max_order=self.max_order,
                min_order=self.min_order,
                index=self.index,
            )
        except TypeError as exc:
            raise ValueError(
                "Failed to initialize shapiq.TreeExplainer: degenerate or constant "
                "single-leaf trees are not supported by shapiq (leaf_sample_weights "
                "contains None). Ensure the tree ensemble has at least one split per "
                f"tree (e.g. lower min_child_samples / min_samples_leaf). Original error: {exc}"
            ) from exc

    def _prepare_backgrounds(self) -> None:
        """Sample global or per-series background datasets using self._rng."""
        if self.background_strategy == "global":
            self._global_background = self._sample_df(self.background_data)
            return

        series_ids = self._get_series_ids(self.background_data, required=True)
        assert series_ids is not None
        for sid in series_ids.unique():
            mask = (series_ids == sid).to_numpy(dtype=bool)
            self._series_backgrounds[sid] = self._sample_df(self.background_data.loc[mask])

    def _sample_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Subsample up to n_background_samples rows deterministically."""
        if len(df) > self.n_background_samples:
            indices = self._rng.choice(len(df), size=self.n_background_samples, replace=False)
            return df.iloc[indices]
        return df

    def _get_background_for_series(self, series_id: Any) -> pd.DataFrame:
        """Resolve background DataFrame for a specific series ID."""
        if self.background_strategy == "global":
            if self._global_background is None:
                self._global_background = self._sample_df(self.background_data)
            return self._global_background

        if series_id in self._series_backgrounds:
            return self._series_backgrounds[series_id]

        # Fallback for unseen series ID
        all_bg = pd.concat(list(self._series_backgrounds.values()), axis=0)
        return self._sample_df(all_bg)

    def _get_series_ids(
        self,
        X: pd.DataFrame,
        *,
        series_col: str | None = None,
        required: bool = False,
    ) -> pd.Series | None:
        """Extract series identifiers (decoded when skforecast encoding_mapping_ exists)."""
        col = series_col or self.series_col
        raw_series: pd.Series | None = None
        used_encoded_col = False

        if isinstance(X.index, pd.MultiIndex) and col in X.index.names:
            raw_series = X.index.get_level_values(col).to_series(index=X.index)
        elif col in X.columns:
            raw_series = X[col]
            used_encoded_col = col == "_level_skforecast"
        elif col == "level" and "_level_skforecast" in X.columns:
            raw_series = X["_level_skforecast"]
            used_encoded_col = True

        if raw_series is None:
            if required:
                raise KeyError(f"Series column '{col}' not found in DataFrame columns or index.")
            return None

        series = raw_series.reset_index(drop=True)
        if used_encoded_col and self._series_code_to_name:
            mapping = self._series_code_to_name
            series = series.map(lambda v: mapping.get(int(v), v) if pd.notna(v) else v)
        return series

    def _get_timestamps(self, X: pd.DataFrame) -> pd.Index | pd.Series | None:
        """Extract per-sample timestamps from time_col, DatetimeIndex, MultiIndex, or index."""
        if self.time_col is not None:
            if isinstance(X.index, pd.MultiIndex) and self.time_col in X.index.names:
                return X.index.get_level_values(self.time_col)
            if self.time_col in X.columns:
                return X[self.time_col].reset_index(drop=True)
            raise KeyError(
                f"Time column '{self.time_col}' not found in DataFrame columns or index."
            )

        if isinstance(X.index, pd.DatetimeIndex):
            return X.index

        if isinstance(X.index, pd.MultiIndex):
            for level_idx, name in enumerate(X.index.names):
                vals = X.index.get_level_values(level_idx)
                if pd.api.types.is_datetime64_any_dtype(vals):
                    return vals
                if name != self.series_col:
                    return vals

        return X.index

    def _infer_feature_names(self, X: pd.DataFrame) -> list[str]:
        """Infer model input feature names, preserving _level_skforecast when expected."""
        for attr in ("feature_name_", "feature_names_in_"):
            model_feats = getattr(self._raw_model, attr, None)
            if model_feats is not None:
                feat_list = [str(c) for c in model_feats]
                if all(c in X.columns for c in feat_list):
                    return feat_list

        return [col for col in X.columns if np.issubdtype(X[col].dtype, np.number)]

    def _make_predict_fn(
        self, feature_names: list[str]
    ) -> Callable[[NDArray[np.floating[Any]]], NDArray[np.floating[Any]]]:
        """Wrap model.predict to restore DataFrame column names for TabularExplainer."""

        def _predict(arr: NDArray[np.floating[Any]]) -> NDArray[np.floating[Any]]:
            arr_2d = np.atleast_2d(arr)
            df = pd.DataFrame(arr_2d, columns=feature_names)
            return np.asarray(self.model.predict(df), dtype=np.float64).reshape(-1)

        return _predict

    def _assemble_result(
        self,
        ivs: list[Any],
        feature_names: list[str],
        X_used: pd.DataFrame,
        series_ids: pd.Series | None,
        timestamps: pd.Index | pd.Series | None,
        *,
        effective_budget: int | None,
    ) -> InteractionValuesResult:
        """Convert a list of shapiq.InteractionValues into InteractionValuesResult."""
        n_samples = len(ivs)
        n_features = len(feature_names)

        base_values = np.empty(n_samples, dtype=np.float64)
        main_effects = np.zeros((n_samples, n_features), dtype=np.float64)
        interactions: dict[tuple[int, ...], NDArray[np.floating[Any]]] = {}

        for row_idx, iv in enumerate(ivs):
            base_values[row_idx] = float(iv.baseline_value)
            ord1 = np.asarray(iv.get_n_order_values(1), dtype=np.float64).reshape(-1)
            if len(ord1) == n_features:
                main_effects[row_idx] = ord1

            for raw_key, val in iv.dict_values.items():
                if 2 <= len(raw_key) <= self.max_order:
                    key = tuple(sorted(int(i) for i in raw_key))
                    if key not in interactions:
                        interactions[key] = np.zeros(n_samples, dtype=np.float64)
                    interactions[key][row_idx] = float(val)

        return InteractionValuesResult(
            feature_names=list(feature_names),
            index=self.index,
            max_order=self.max_order,
            min_order=self.min_order,
            base_values=base_values,
            main_effects=main_effects,
            interaction_values=interactions,
            data=X_used.copy(),
            series_ids=series_ids,
            timestamps=timestamps,
            metadata={
                "schema_version": "1.0.0",
                "explainer_type": self._resolved_type,
                "background_strategy": self.background_strategy,
                "budget": effective_budget,
            },
        )

    def explain(
        self,
        X: pd.DataFrame,
        *,
        mask: NDArray[np.bool_] | pd.Series | None = None,
        feature_names: list[str] | None = None,
        budget: int | None = None,
        n_jobs: int | None = None,
        **kwargs: Any,
    ) -> InteractionValuesResult:  # type: ignore[override]
        """Compute Shapley interaction values for instances in ``X``.

        Args:
            X: Input feature DataFrame.
            mask: Optional boolean mask selecting rows of ``X`` to explain
                (e.g. promo-active days), preserving aligned ``series_ids`` and
                ``timestamps``.
            feature_names: Explicit ordered feature columns. Defaults to exact
                model input columns (including ``_level_skforecast`` if used).
            budget: Sampling budget override for ``TabularExplainer``.
            n_jobs: Parallel worker count override passed to ``explain_X``.

        Returns:
            :class:`~xeries.core.types.InteractionValuesResult`.

        Raises:
            ValueError: If ``X`` or ``mask`` selects zero rows.
        """
        if len(X) == 0:
            raise ValueError("Input DataFrame X is empty.")

        X_eval = X
        if mask is not None:
            mask_arr = np.asarray(mask, dtype=bool).reshape(-1)
            if len(mask_arr) != len(X):
                raise ValueError(f"mask length ({len(mask_arr)}) does not match len(X) ({len(X)}).")
            if not np.any(mask_arr):
                raise ValueError("mask selected zero samples; at least one row is required.")
            X_eval = X.loc[mask_arr]

        resolved_features = (
            list(feature_names) if feature_names is not None else self._infer_feature_names(X_eval)
        )
        effective_n_jobs = self.n_jobs if n_jobs is None else n_jobs
        effective_budget = self.budget if budget is None else budget

        need_series = self._resolved_type == "tabular" and self.background_strategy == "series"
        series_ids = self._get_series_ids(X_eval, required=need_series)
        timestamps = self._get_timestamps(X_eval)

        if self._resolved_type == "tree":
            X_np = X_eval[resolved_features].to_numpy(dtype=np.float64)
            ivs = self._explainer.explain_X(X_np, n_jobs=effective_n_jobs)
            result = self._assemble_result(
                ivs,
                resolved_features,
                X_eval,
                series_ids,
                timestamps,
                effective_budget=None,
            )
        else:
            result = self._explain_tabular(
                X_eval,
                resolved_features,
                series_ids,
                timestamps,
                budget=effective_budget,
                n_jobs=effective_n_jobs,
            )

        if self.output_scale == "original" and self.series_scalers is not None:
            return result.inverse_transform(self.series_scalers)
        return result

    def _explain_tabular(
        self,
        X_eval: pd.DataFrame,
        feature_names: list[str],
        series_ids: pd.Series | None,
        timestamps: pd.Index | pd.Series | None,
        *,
        budget: int | None,
        n_jobs: int | None,
    ) -> InteractionValuesResult:
        """Compute interaction values via shapiq.TabularExplainer."""
        predict_fn = self._make_predict_fn(feature_names)
        explain_kwargs: dict[str, Any] = {}
        if budget is not None:
            explain_kwargs["budget"] = budget

        if self.background_strategy == "global" or series_ids is None:
            bg_df = self._get_background_for_series(None)
            bg_np = bg_df[feature_names].to_numpy(dtype=np.float64)
            child_seed = int(self._rng.integers(0, 2**31 - 1))
            tab_explainer = self._shapiq.TabularExplainer(
                predict_fn,
                data=bg_np,
                index=self.index,
                max_order=self.max_order,
                imputer=self.imputer,
                random_state=child_seed,
            )
            X_np = X_eval[feature_names].to_numpy(dtype=np.float64)
            ivs = tab_explainer.explain_X(
                X_np,
                n_jobs=n_jobs,
                random_state=child_seed,
                **explain_kwargs,
            )
            return self._assemble_result(
                ivs,
                feature_names,
                X_eval,
                series_ids,
                timestamps,
                effective_budget=budget,
            )

        ordered_ivs: list[Any] = [None] * len(X_eval)
        for sid in series_ids.unique():
            row_positions = np.where((series_ids == sid).to_numpy(dtype=bool))[0]
            bg_df = self._get_background_for_series(sid)
            bg_np = bg_df[feature_names].to_numpy(dtype=np.float64)
            child_seed = int(self._rng.integers(0, 2**31 - 1))
            tab_explainer = self._shapiq.TabularExplainer(
                predict_fn,
                data=bg_np,
                index=self.index,
                max_order=self.max_order,
                imputer=self.imputer,
                random_state=child_seed,
            )
            X_sub_np = X_eval.iloc[row_positions][feature_names].to_numpy(dtype=np.float64)
            sub_ivs = tab_explainer.explain_X(
                X_sub_np,
                n_jobs=n_jobs,
                random_state=child_seed,
                **explain_kwargs,
            )
            for pos, iv in zip(row_positions, sub_ivs, strict=True):
                ordered_ivs[int(pos)] = iv

        return self._assemble_result(
            ordered_ivs,
            feature_names,
            X_eval,
            series_ids,
            timestamps,
            effective_budget=budget,
        )

    def explain_instance(
        self,
        instance: pd.Series | pd.DataFrame,
        *,
        feature_names: list[str] | None = None,
        budget: int | None = None,
    ) -> InteractionValuesResult:
        """Explain a single observation.

        Args:
            instance: Single row as a ``pd.Series`` or 1-row ``pd.DataFrame``.
            feature_names: Optional explicit feature names.
            budget: Optional budget override for ``TabularExplainer``.

        Returns:
            Single-sample :class:`~xeries.core.types.InteractionValuesResult`.
        """
        if isinstance(instance, pd.Series):
            df_instance = instance.to_frame().T
            for col in df_instance.columns:
                try:
                    df_instance[col] = pd.to_numeric(df_instance[col])
                except (TypeError, ValueError):
                    pass
        else:
            df_instance = instance

        return self.explain(df_instance, feature_names=feature_names, budget=budget, n_jobs=1)

    def explain_per_series(
        self,
        X: pd.DataFrame,
        *,
        series_col: str | None = None,
        feature_names: list[str] | None = None,
        min_samples: int = 1,
        budget: int | None = None,
        n_jobs: int | None = None,
    ) -> dict[Any, InteractionValuesResult]:
        """Compute Shapley interaction values separately for each series.

        Args:
            X: Input feature DataFrame.
            series_col: Optional series column override (defaults to ``self.series_col``).
            feature_names: Optional explicit feature names.
            min_samples: Minimum rows required per series (smaller series are skipped).
            budget: Optional budget override for ``TabularExplainer``.
            n_jobs: Optional worker count override.

        Returns:
            Dictionary mapping each series ID to its ``InteractionValuesResult``.
        """
        series_ids = self._get_series_ids(X, series_col=series_col, required=True)
        assert series_ids is not None

        results: dict[Any, InteractionValuesResult] = {}
        for sid in series_ids.unique():
            mask = (series_ids == sid).to_numpy(dtype=bool)
            if int(mask.sum()) < min_samples:
                continue
            results[sid] = self.explain(
                X.loc[mask],
                feature_names=feature_names,
                budget=budget,
                n_jobs=n_jobs,
            )
        return results

    def global_interactions(
        self,
        X: pd.DataFrame,
        *,
        order: int = 2,
        n_samples: int | None = None,
        k: int = 15,
    ) -> pd.DataFrame:
        """Compute ranked global interaction summaries over ``X``.

        Args:
            X: Dataset to explain.
            order: Interaction order to summarize (default ``2``).
            n_samples: Optional maximum number of rows to subsample deterministically.
            k: Maximum number of ranked interactions to return.

        Returns:
            DataFrame returned by :meth:`InteractionValuesResult.top_interactions`.
        """
        X_sub = X
        if n_samples is not None and n_samples < len(X):
            indices = self._rng.choice(len(X), size=n_samples, replace=False)
            X_sub = X.iloc[indices]

        result = self.explain(X_sub)
        return result.top_interactions(k=k, order=order)
