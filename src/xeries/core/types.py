"""Type definitions for xeries."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from numpy.typing import NDArray

ArrayLike = np.ndarray | pd.Series | pd.DataFrame
GroupLabels = np.ndarray | pd.Series | list[Any]


class ModelProtocol(Protocol):
    """Protocol for models that can be used with xeries explainers."""

    def predict(
        self, X: ArrayLike | pd.DataFrame
    ) -> NDArray[np.floating[Any]] | np.ndarray | pd.Series:
        """Make predictions on input data."""
        ...


@dataclass
class BaseResult:
    """Base class for all explainability results."""

    pass


@dataclass
class FeatureImportanceResult(BaseResult):
    """Container for feature importance results.

    Attributes:
        feature_names: List of feature names.
        importances: Array of importance scores for each feature.
        std: Standard deviations of importance scores (from multiple permutations).
        baseline_score: The baseline model score before permutation.
        permuted_scores: Dictionary mapping feature names to their permuted scores.
        method: The method used to compute importance ('permutation', 'shap', etc.).
        n_repeats: Number of permutation repeats used.
    """

    feature_names: list[str]
    importances: NDArray[np.floating[Any]]
    std: NDArray[np.floating[Any]] | None = None
    baseline_score: float = 0.0
    permuted_scores: dict[str, list[float]] = field(default_factory=dict)
    method: str = "permutation"
    n_repeats: int = 1
    feature_groups: dict[str, list[str]] | None = None

    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to a pandas DataFrame."""
        data = {
            "feature": self.feature_names,
            "importance": self.importances,
        }
        if self.std is not None:
            data["std"] = self.std
        return pd.DataFrame(data).sort_values("importance", ascending=False)


@dataclass
class SHAPResult(BaseResult):
    """Container for SHAP explanation results.

    Attributes:
        shap_values: SHAP values array with shape (n_samples, n_features).
        base_values: Base/expected values for each sample.
        feature_names: List of feature names.
        data: The input data used for explanation.
        series_ids: Optional series identifiers for each sample (for hierarchical aggregation).
    """

    shap_values: NDArray[np.floating[Any]]
    base_values: NDArray[np.floating[Any]]
    feature_names: list[str]
    data: ArrayLike
    series_ids: pd.Series | None = None

    def to_dataframe(self) -> pd.DataFrame:
        """Convert SHAP values to a pandas DataFrame.

        Returns:
            DataFrame with samples as rows, features as columns, values are SHAP values.
        """
        return pd.DataFrame(
            self.shap_values,
            columns=self.feature_names,
        )

    def mean_abs_shap(self) -> pd.DataFrame:
        """Compute mean absolute SHAP values per feature."""
        mean_abs = np.abs(self.shap_values).mean(axis=0)
        return pd.DataFrame(
            {
                "feature": self.feature_names,
                "mean_abs_shap": mean_abs,
            }
        ).sort_values("mean_abs_shap", ascending=False)

    def mean_abs_shap_by_series(self) -> pd.DataFrame:
        """Compute mean absolute SHAP values per feature, grouped by series.

        Returns:
            DataFrame with series_id as index, features as columns, values are mean |SHAP|.

        Raises:
            ValueError: If series_ids is not set.
        """
        if self.series_ids is None:
            raise ValueError(
                "series_ids not set. Use ConditionalSHAP with series_col to track series."
            )

        result_data = {}
        for series_id in self.series_ids.unique():
            mask = self.series_ids == series_id
            series_shap = self.shap_values[mask]
            mean_abs = np.abs(series_shap).mean(axis=0)
            result_data[series_id] = dict(zip(self.feature_names, mean_abs, strict=True))

        return pd.DataFrame(result_data).T


def _aggregate_1d(
    values: NDArray[np.floating[Any]],
    agg: Literal["mean", "mean_abs", "median", "std", "max_abs"],
) -> float:
    """Aggregate a 1D numeric array according to the requested summary statistic."""
    if agg == "mean":
        return float(np.mean(values))
    if agg == "mean_abs":
        return float(np.mean(np.abs(values)))
    if agg == "median":
        return float(np.median(values))
    if agg == "std":
        return float(np.std(values))
    if agg == "max_abs":
        return float(np.max(np.abs(values)))
    raise ValueError(f"Unsupported aggregation '{agg}'")


def _serialize_timestamps(
    timestamps: pd.Series | pd.Index | None,
) -> tuple[list[Any] | None, bool]:
    """Convert timestamps to JSON-safe values plus a datetime indicator flag."""
    if timestamps is None:
        return None, False
    is_dt = bool(pd.api.types.is_datetime64_any_dtype(timestamps))
    if is_dt:
        return [pd.Timestamp(ts).isoformat() for ts in timestamps], True
    raw_list = list(timestamps)
    out: list[Any] = []
    for item in raw_list:
        if isinstance(item, pd.Timestamp):
            out.append(item.isoformat())
            is_dt = True
        elif isinstance(item, np.generic):
            out.append(item.item())
        else:
            out.append(item)
    return out, is_dt


def _deserialize_timestamps(
    values: list[Any] | None,
    is_datetime: bool,
) -> pd.Index | None:
    """Reconstruct timestamps from serialized values."""
    if values is None:
        return None
    if is_datetime:
        return pd.DatetimeIndex(pd.to_datetime(values))
    return pd.Index(values)


@dataclass
class InteractionValuesResult(BaseResult):
    """Container for any-order Shapley interaction values (SHAP-IQ).

    Stores order-0 baseline predictions, order-1 main effects, and sparse
    per-tuple interaction trajectories for orders ``2..max_order`` aligned with
    optional per-sample ``series_ids`` and ``timestamps``. Serialization via
    :meth:`to_dict`, :meth:`from_dict`, :meth:`save`, and :meth:`load` uses
    only Python stdlib, NumPy, and pandas so downstream consumers (such as
    ``xeries-dashboard``) never require ``shapiq`` at runtime.

    Attributes:
        feature_names: Ordered list of feature names matching the model input schema.
        index: SHAP-IQ interaction index (e.g. ``"k-SII"``, ``"FSII"``, ``"STII"``).
        max_order: Maximum interaction order represented.
        min_order: Minimum interaction order represented.
        base_values: Baseline / empty-coalition predictions with shape ``(n_samples,)``.
        main_effects: Order-1 attributions with shape ``(n_samples, n_features)``.
        interaction_values: Mapping from sorted feature-index tuples ``S``
            (``2 <= len(S) <= max_order``) to 1D arrays of shape ``(n_samples,)``.
        data: Optional input feature DataFrame or array used for explanation.
        series_ids: Optional series identifier per sample.
        timestamps: Optional timestamp or index value per sample.
        metadata: Free-form JSON-serializable metadata dictionary.
    """

    feature_names: list[str]
    index: str
    max_order: int
    min_order: int
    base_values: NDArray[np.floating[Any]]
    main_effects: NDArray[np.floating[Any]]
    interaction_values: dict[tuple[int, ...], NDArray[np.floating[Any]]]
    data: pd.DataFrame | ArrayLike | None = None
    series_ids: pd.Series | None = None
    timestamps: pd.Series | pd.Index | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.base_values = np.asarray(self.base_values, dtype=np.float64).reshape(-1)
        main = np.asarray(self.main_effects, dtype=np.float64)
        if main.ndim == 1:
            main = main.reshape(len(self.base_values), -1)
        self.main_effects = main

        canonical: dict[tuple[int, ...], NDArray[np.floating[Any]]] = {}
        for key, vals in self.interaction_values.items():
            norm_key = tuple(sorted(int(i) for i in key))
            canonical[norm_key] = np.asarray(vals, dtype=np.float64).reshape(-1)
        self.interaction_values = canonical

        if self.series_ids is not None:
            self.series_ids = pd.Series(self.series_ids).reset_index(drop=True)

    @property
    def n_samples(self) -> int:
        """Number of explained instances."""
        return len(self.base_values)

    @property
    def n_features(self) -> int:
        """Number of features."""
        return len(self.feature_names)

    def _name_to_idx(self) -> dict[str, int]:
        return {name: idx for idx, name in enumerate(self.feature_names)}

    def _resolve_tuple_key(self, features: tuple[str, ...]) -> tuple[int, ...]:
        name_to_idx = self._name_to_idx()
        indices: list[int] = []
        for feat in features:
            if feat not in name_to_idx:
                raise KeyError(
                    f"Unknown feature '{feat}'. Available features: {self.feature_names}"
                )
            indices.append(name_to_idx[feat])
        return tuple(sorted(indices))

    def _format_tuple_label(self, key: tuple[int, ...]) -> str:
        return " x ".join(self.feature_names[i] for i in key)

    def _resolve_row_mask(
        self,
        *,
        series_id: Any | None = None,
        mask: NDArray[np.bool_] | pd.Series | None = None,
    ) -> NDArray[np.bool_]:
        row_mask = np.ones(self.n_samples, dtype=bool)
        if series_id is not None:
            if self.series_ids is None:
                raise ValueError(
                    "series_ids is not set on this InteractionValuesResult; "
                    "cannot filter by series_id."
                )
            row_mask &= (self.series_ids == series_id).to_numpy(dtype=bool)
        if mask is not None:
            mask_arr = np.asarray(mask, dtype=bool).reshape(-1)
            if len(mask_arr) != self.n_samples:
                raise ValueError(
                    f"mask length ({len(mask_arr)}) does not match n_samples ({self.n_samples})"
                )
            row_mask &= mask_arr
        if not np.any(row_mask):
            raise ValueError("Selected row mask is empty; no samples matched.")
        return row_mask

    def get_interaction(self, features: tuple[str, ...]) -> NDArray[np.floating[Any]]:
        """Return the per-sample interaction values array for a named feature tuple.

        Args:
            features: Feature name tuple (order-independent), e.g. ``("promo", "weekend")``.

        Returns:
            1D float64 array of shape ``(n_samples,)``.

        Raises:
            KeyError: If any feature name is unknown or order exceeds ``max_order``.
        """
        if not features:
            return self.base_values.copy()
        key = self._resolve_tuple_key(features)
        if len(key) == 1:
            return self.main_effects[:, key[0]].copy()
        if key in self.interaction_values:
            return self.interaction_values[key].copy()
        if len(key) <= self.max_order:
            return np.zeros(self.n_samples, dtype=np.float64)
        raise KeyError(
            f"Interaction order {len(key)} exceeds max_order={self.max_order} for {features}"
        )

    def pairwise_matrix(
        self,
        agg: Literal["mean", "mean_abs", "median", "std"] = "mean",
        *,
        series_id: Any | None = None,
        mask: NDArray[np.bool_] | pd.Series | None = None,
        include_main_effects: bool = True,
    ) -> pd.DataFrame:
        """Compute a symmetric ``(n_features, n_features)`` pairwise interaction matrix.

        Args:
            agg: Aggregation function across selected samples.
            series_id: Optional series identifier to filter samples before aggregating.
            mask: Optional boolean sample mask.
            include_main_effects: If True, populate the diagonal with aggregated
                order-1 main effects; otherwise leave the diagonal at 0.0.

        Returns:
            Symmetric pandas DataFrame indexed and columned by ``feature_names``.
        """
        row_mask = self._resolve_row_mask(series_id=series_id, mask=mask)
        d = self.n_features
        mat = np.zeros((d, d), dtype=np.float64)

        if include_main_effects:
            for i in range(d):
                mat[i, i] = _aggregate_1d(self.main_effects[row_mask, i], agg)

        for key, vals in self.interaction_values.items():
            if len(key) == 2:
                i, j = key
                score = _aggregate_1d(vals[row_mask], agg)
                mat[i, j] = score
                mat[j, i] = score

        return pd.DataFrame(mat, index=self.feature_names, columns=self.feature_names)

    def top_interactions(
        self,
        k: int = 10,
        *,
        order: int | None = 2,
        agg: Literal["mean_abs", "mean", "max_abs"] = "mean_abs",
        series_id: Any | None = None,
    ) -> pd.DataFrame:
        """Rank interactions across samples.

        Args:
            k: Maximum number of rows to return.
            order: Exact interaction order to include (e.g. ``2`` for pairs, ``1`` for
                main effects, or ``None`` for all orders ``>= 1``).
            agg: Ranking statistic (``"mean_abs"``, ``"mean"``, or ``"max_abs"``).
            series_id: Optional series identifier filter.

        Returns:
            DataFrame with columns
            ``["features", "order", "mean", "mean_abs", "std", "positive_frac"]``.
        """
        row_mask = self._resolve_row_mask(series_id=series_id)
        rows: list[dict[str, Any]] = []

        if order is None or order == 1:
            for i, name in enumerate(self.feature_names):
                vals = self.main_effects[row_mask, i]
                rows.append(
                    {
                        "features": (name,),
                        "order": 1,
                        "mean": float(np.mean(vals)),
                        "mean_abs": float(np.mean(np.abs(vals))),
                        "std": float(np.std(vals)),
                        "positive_frac": float(np.mean(vals > 0.0)),
                        "_sort_key": _aggregate_1d(vals, agg),
                    }
                )

        for key, raw_vals in self.interaction_values.items():
            if order is not None and len(key) != order:
                continue
            vals = raw_vals[row_mask]
            rows.append(
                {
                    "features": tuple(self.feature_names[i] for i in key),
                    "order": len(key),
                    "mean": float(np.mean(vals)),
                    "mean_abs": float(np.mean(np.abs(vals))),
                    "std": float(np.std(vals)),
                    "positive_frac": float(np.mean(vals > 0.0)),
                    "_sort_key": _aggregate_1d(vals, agg),
                }
            )

        cols = ["features", "order", "mean", "mean_abs", "std", "positive_frac"]
        if not rows:
            return pd.DataFrame(columns=cols)

        df = pd.DataFrame(rows).sort_values("_sort_key", ascending=False).head(k)
        return df[cols].reset_index(drop=True)

    def by_series(
        self,
        *,
        order: int = 2,
        agg: Literal["mean", "mean_abs", "std"] = "mean",
    ) -> pd.DataFrame:
        """Aggregate interaction values per series.

        Args:
            order: Interaction order to aggregate (default ``2`` for pairs).
            agg: Aggregation statistic (``"mean"``, ``"mean_abs"``, or ``"std"``).

        Returns:
            DataFrame indexed by ``series_id`` with one column per feature tuple.

        Raises:
            ValueError: If ``series_ids`` is not set.
        """
        if self.series_ids is None:
            raise ValueError(
                "series_ids is not set on this InteractionValuesResult. "
                "Provide series_col to ConditionalSHAPIQ to track series."
            )

        keys = (
            [(i,) for i in range(self.n_features)]
            if order == 1
            else [k for k in sorted(self.interaction_values) if len(k) == order]
        )

        result_data: dict[Any, dict[str, float]] = {}
        for sid in self.series_ids.unique():
            mask = (self.series_ids == sid).to_numpy(dtype=bool)
            row: dict[str, float] = {}
            for key in keys:
                vals = (
                    self.main_effects[mask, key[0]]
                    if len(key) == 1
                    else self.interaction_values[key][mask]
                )
                row[self._format_tuple_label(key)] = _aggregate_1d(vals, agg)
            result_data[sid] = row

        return pd.DataFrame.from_dict(result_data, orient="index")

    def local_interactions(
        self,
        *,
        pairs: Sequence[tuple[str, ...]] | None = None,
        series_id: Any | None = None,
    ) -> pd.DataFrame:
        """Return day-level / sample-level local interaction trajectories.

        Args:
            pairs: Optional sequence of feature tuples (e.g.
                ``[("_level_skforecast", "promo_a")]``). Defaults to all order-2 pairs.
            series_id: Optional series identifier filter.

        Returns:
            DataFrame with columns ``["timestamp", "series_id", "features", "value"]``.
        """
        row_mask = self._resolve_row_mask(series_id=series_id)
        indices = np.where(row_mask)[0]

        if pairs is None:
            target_pairs: list[tuple[str, ...]] = [
                tuple(self.feature_names[i] for i in key)
                for key in sorted(self.interaction_values)
                if len(key) == 2
            ]
        else:
            target_pairs = [tuple(p) for p in pairs]

        ts_source = np.asarray(self.timestamps)[indices] if self.timestamps is not None else indices
        sid_source = (
            self.series_ids.iloc[indices].to_numpy()
            if self.series_ids is not None
            else np.full(len(indices), None, dtype=object)
        )

        frames: list[pd.DataFrame] = []
        for pair in target_pairs:
            vals = self.get_interaction(pair)[indices]
            label = " x ".join(pair)
            frames.append(
                pd.DataFrame(
                    {
                        "timestamp": ts_source,
                        "series_id": sid_source,
                        "features": label,
                        "value": vals,
                    }
                )
            )

        if not frames:
            return pd.DataFrame(columns=["timestamp", "series_id", "features", "value"])
        return pd.concat(frames, ignore_index=True)

    def slice_regime(
        self,
        mask: NDArray[np.bool_]
        | pd.Series
        | Callable[[pd.DataFrame], pd.Series | NDArray[np.bool_]],
    ) -> InteractionValuesResult:
        """Return a filtered view restricted to samples matching a regime mask.

        Does not mutate ``self``.

        Args:
            mask: Boolean array/Series of length ``n_samples``, or a callable taking
                ``self.data`` (as a DataFrame) and returning a boolean mask.

        Returns:
            New ``InteractionValuesResult`` containing only the selected samples.

        Raises:
            ValueError: If callable is passed when ``data`` is not a DataFrame,
                mask length mismatches, or the mask selects zero samples.
        """
        if callable(mask):
            if not isinstance(self.data, pd.DataFrame):
                raise ValueError(
                    "Callable regime mask requires self.data to be a pandas DataFrame."
                )
            raw_mask = mask(self.data)
        else:
            raw_mask = mask

        mask_arr = np.asarray(raw_mask, dtype=bool).reshape(-1)
        if len(mask_arr) != self.n_samples:
            raise ValueError(
                f"Regime mask length ({len(mask_arr)}) does not match n_samples ({self.n_samples})."
            )
        if not np.any(mask_arr):
            raise ValueError("Regime mask is empty; at least one sample must be selected.")

        sliced_data: pd.DataFrame | ArrayLike | None = None
        if isinstance(self.data, pd.DataFrame | pd.Series):
            sliced_data = self.data.iloc[mask_arr].copy()
        elif isinstance(self.data, np.ndarray):
            sliced_data = self.data[mask_arr].copy()

        sliced_series = (
            self.series_ids.iloc[mask_arr].reset_index(drop=True)
            if self.series_ids is not None
            else None
        )

        sliced_ts: pd.Series | pd.Index | None = None
        if isinstance(self.timestamps, pd.Index):
            sliced_ts = self.timestamps[mask_arr]
        elif isinstance(self.timestamps, pd.Series):
            sliced_ts = self.timestamps.iloc[mask_arr].reset_index(drop=True)

        return InteractionValuesResult(
            feature_names=list(self.feature_names),
            index=self.index,
            max_order=self.max_order,
            min_order=self.min_order,
            base_values=self.base_values[mask_arr].copy(),
            main_effects=self.main_effects[mask_arr].copy(),
            interaction_values={k: v[mask_arr].copy() for k, v in self.interaction_values.items()},
            data=sliced_data,
            series_ids=sliced_series,
            timestamps=sliced_ts,
            metadata=dict(self.metadata),
        )

    def to_dataframe(self, *, order: int | None = None) -> pd.DataFrame:
        """Convert interaction values to a tidy long-format DataFrame.

        Args:
            order: Optional exact order to include (``None`` includes orders ``1..max_order``).

        Returns:
            DataFrame with columns
            ``["sample_idx", "series_id", "timestamp", "features", "order", "value"]``.
        """
        sample_idx = np.arange(self.n_samples, dtype=np.int64)
        sid_arr = (
            self.series_ids.to_numpy()
            if self.series_ids is not None
            else np.full(self.n_samples, None, dtype=object)
        )
        ts_arr = (
            np.asarray(self.timestamps)
            if self.timestamps is not None
            else np.full(self.n_samples, None, dtype=object)
        )

        frames: list[pd.DataFrame] = []
        if order is None or order == 1:
            for i, name in enumerate(self.feature_names):
                frames.append(
                    pd.DataFrame(
                        {
                            "sample_idx": sample_idx,
                            "series_id": sid_arr,
                            "timestamp": ts_arr,
                            "features": name,
                            "order": 1,
                            "value": self.main_effects[:, i],
                        }
                    )
                )

        for key in sorted(self.interaction_values):
            if order is not None and len(key) != order:
                continue
            frames.append(
                pd.DataFrame(
                    {
                        "sample_idx": sample_idx,
                        "series_id": sid_arr,
                        "timestamp": ts_arr,
                        "features": self._format_tuple_label(key),
                        "order": len(key),
                        "value": self.interaction_values[key],
                    }
                )
            )

        cols = ["sample_idx", "series_id", "timestamp", "features", "order", "value"]
        if not frames:
            return pd.DataFrame(columns=cols)
        return pd.concat(frames, ignore_index=True)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary without requiring ``shapiq``."""
        ts_list, ts_is_dt = _serialize_timestamps(self.timestamps)
        series_list: list[Any] | None = None
        if self.series_ids is not None:
            series_list = [
                item.item() if isinstance(item, np.generic) else item
                for item in self.series_ids.tolist()
            ]
        return {
            "schema_version": str(self.metadata.get("schema_version", "1.0.0")),
            "feature_names": list(self.feature_names),
            "index": self.index,
            "max_order": int(self.max_order),
            "min_order": int(self.min_order),
            "base_values": self.base_values.tolist(),
            "main_effects": self.main_effects.tolist(),
            "interaction_values": {
                ",".join(str(i) for i in k): v.tolist()
                for k, v in sorted(self.interaction_values.items())
            },
            "series_ids": series_list,
            "timestamps": ts_list,
            "timestamps_is_datetime": ts_is_dt,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> InteractionValuesResult:
        """Deserialize from a dictionary produced by :meth:`to_dict`."""
        interactions: dict[tuple[int, ...], NDArray[np.floating[Any]]] = {}
        for key_str, vals in payload.get("interaction_values", {}).items():
            key_tuple = tuple(int(part) for part in key_str.split(",") if part != "")
            interactions[key_tuple] = np.asarray(vals, dtype=np.float64)

        raw_series = payload.get("series_ids")
        series_ids = pd.Series(raw_series) if raw_series is not None else None
        timestamps = _deserialize_timestamps(
            payload.get("timestamps"),
            bool(payload.get("timestamps_is_datetime", False)),
        )

        return cls(
            feature_names=list(payload["feature_names"]),
            index=str(payload["index"]),
            max_order=int(payload["max_order"]),
            min_order=int(payload["min_order"]),
            base_values=np.asarray(payload["base_values"], dtype=np.float64),
            main_effects=np.asarray(payload["main_effects"], dtype=np.float64),
            interaction_values=interactions,
            data=None,
            series_ids=series_ids,
            timestamps=timestamps,
            metadata=dict(payload.get("metadata", {})),
        )

    def save(self, path: str | Path) -> Path:
        """Save to a self-contained ``.npz`` archive readable without ``shapiq``.

        Args:
            path: Target file path (``.npz`` suffix is appended if omitted).

        Returns:
            Resolved ``Path`` of the written archive.
        """
        target = Path(path)
        if target.suffix != ".npz":
            target = target.with_suffix(".npz")
        target.parent.mkdir(parents=True, exist_ok=True)

        sorted_keys = sorted(self.interaction_values.keys())
        ts_list, ts_is_dt = _serialize_timestamps(self.timestamps)
        series_list: list[Any] | None = None
        if self.series_ids is not None:
            series_list = [
                item.item() if isinstance(item, np.generic) else item
                for item in self.series_ids.tolist()
            ]

        header = {
            "schema_version": str(self.metadata.get("schema_version", "1.0.0")),
            "feature_names": list(self.feature_names),
            "index": self.index,
            "max_order": int(self.max_order),
            "min_order": int(self.min_order),
            "tuple_keys": [list(k) for k in sorted_keys],
            "series_ids": series_list,
            "timestamps": ts_list,
            "timestamps_is_datetime": ts_is_dt,
            "metadata": dict(self.metadata),
        }

        if sorted_keys:
            inter_mat = np.vstack([self.interaction_values[k] for k in sorted_keys]).astype(
                np.float64
            )
        else:
            inter_mat = np.zeros((0, self.n_samples), dtype=np.float64)

        np.savez_compressed(
            target,
            __metadata__=np.array(json.dumps(header)),
            base_values=self.base_values.astype(np.float64),
            main_effects=self.main_effects.astype(np.float64),
            interaction_matrix=inter_mat,
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> InteractionValuesResult:
        """Load an :class:`InteractionValuesResult` saved via :meth:`save`.

        Does not import ``shapiq`` and uses ``allow_pickle=False``.
        """
        target = Path(path)
        with np.load(target, allow_pickle=False) as archive:
            header = json.loads(str(archive["__metadata__"].item()))
            base_values = np.asarray(archive["base_values"], dtype=np.float64)
            main_effects = np.asarray(archive["main_effects"], dtype=np.float64)
            inter_mat = np.asarray(archive["interaction_matrix"], dtype=np.float64)

        interactions: dict[tuple[int, ...], NDArray[np.floating[Any]]] = {}
        for row_idx, raw_key in enumerate(header.get("tuple_keys", [])):
            key_tuple = tuple(int(i) for i in raw_key)
            interactions[key_tuple] = inter_mat[row_idx].copy()

        raw_series = header.get("series_ids")
        series_ids = pd.Series(raw_series) if raw_series is not None else None
        timestamps = _deserialize_timestamps(
            header.get("timestamps"),
            bool(header.get("timestamps_is_datetime", False)),
        )

        return cls(
            feature_names=list(header["feature_names"]),
            index=str(header["index"]),
            max_order=int(header["max_order"]),
            min_order=int(header["min_order"]),
            base_values=base_values,
            main_effects=main_effects,
            interaction_values=interactions,
            data=None,
            series_ids=series_ids,
            timestamps=timestamps,
            metadata=dict(header.get("metadata", {})),
        )


@dataclass
class RefutationResult(BaseResult):
    """Container for causal refutation test results.

    Attributes:
        method: The refutation method used (e.g. 'placebo_treatment').
        original_effect: The original estimated causal effect.
        refuted_effect: The effect estimated under the refutation.
        p_value: Statistical significance of the refutation test.
        passed: True if the refutation confirms the original estimate.
    """

    method: str = ""
    original_effect: float = 0.0
    refuted_effect: float = 0.0
    p_value: float | None = None
    passed: bool = True


@dataclass
class CausalResult(BaseResult):
    """Container for causal feature importance results.

    Attributes:
        feature_names: List of treatment feature names.
        treatment_effects: Average Treatment Effect per feature.
        confidence_intervals: (n_features, 2) array of (lower, upper) bounds.
        p_values: Statistical significance per feature.
        causal_graph: The causal DAG used (networkx DiGraph or similar).
        estimator_name: Name of the causal estimator used.
        refutation: Optional refutation result for robustness check.
    """

    feature_names: list[str] = field(default_factory=list)
    treatment_effects: NDArray[np.floating[Any]] = field(default_factory=lambda: np.array([]))
    confidence_intervals: NDArray[np.floating[Any]] | None = None
    p_values: NDArray[np.floating[Any]] | None = None
    causal_graph: Any = None
    estimator_name: str = "causal_forest"
    refutation: RefutationResult | None = None

    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to a pandas DataFrame."""
        data: dict[str, Any] = {
            "feature": self.feature_names,
            "treatment_effect": self.treatment_effects,
        }
        if self.confidence_intervals is not None:
            data["ci_lower"] = self.confidence_intervals[:, 0]
            data["ci_upper"] = self.confidence_intervals[:, 1]
        if self.p_values is not None:
            data["p_value"] = self.p_values
        return pd.DataFrame(data).sort_values("treatment_effect", ascending=False, key=abs)

    def significant_features(self, alpha: float = 0.05) -> list[str]:
        """Return features with statistically significant causal effects."""
        if self.p_values is None:
            return list(self.feature_names)
        return [
            name for name, p in zip(self.feature_names, self.p_values, strict=True) if p < alpha
        ]


# Type alias for metric functions that take true and predicted values and return a score.
MetricFunction: TypeAlias = Callable[[ArrayLike, ArrayLike], float | int]
