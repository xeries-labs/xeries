"""Conditional Permutation Feature Importance implementation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray

from xeries.core.base import BasePartitioner, MetricBasedExplainer
from xeries.core.types import (
    ArrayLike,
    FeatureImportanceResult,
    GroupLabels,
    MetricFunction,
    ModelProtocol,
)
from xeries.partitioners.tree import TreePartitioner


class ConditionalPermutationImportance(MetricBasedExplainer):
    """Conditional Permutation Feature Importance calculator.

    This implements conditional permutation importance where feature values
    (or correlated feature groups via ``feature_groups``) are only shuffled
    within defined subgroups, preserving the correlation structure between
    features.

    Supports two strategies:
    - ``'auto'``: Uses tree-based cs-PFI to automatically learn subgroups
    - ``'manual'``: Uses pre-defined groups provided by the user

    Example:
        >>> explainer = ConditionalPermutationImportance(model, metric='mse')
        >>> result = explainer.explain(X, y, features=['lag_1', 'lag_2'])
        >>> grouped = explainer.explain(
        ...     X, y, feature_groups={'lags': ['lag_1', 'lag_2'], 'exog': ['exog']}
        ... )
    """

    def __init__(
        self,
        model: ModelProtocol,
        metric: MetricFunction | str = "mse",
        strategy: str = "auto",
        partitioner: BasePartitioner | None = None,
        n_repeats: int = 5,
        n_jobs: int = -1,
        random_state: int | None = None,
        greater_is_better: bool | None = None,
    ) -> None:
        """Initialize the conditional permutation importance calculator.

        Args:
            model: A model with a predict method.
            metric: Scoring metric ('mse', 'mae', 'rmse', 'r2') or callable.
            strategy: Grouping strategy ('auto' for tree-based, 'manual' for user-defined).
            partitioner: Custom partitioner instance. If None, uses TreePartitioner for 'auto'.
            n_repeats: Number of times to repeat permutation for each feature/group.
            n_jobs: Number of parallel jobs (-1 for all cores).
            random_state: Random seed for reproducibility (``0`` is a valid seed).
            greater_is_better: Whether higher metric values indicate better performance.
                Defaults to ``True`` when ``metric == "r2"`` and ``False`` otherwise.
        """
        super().__init__(model, metric, random_state)
        self.strategy = strategy
        self.partitioner = partitioner
        self.n_repeats = n_repeats
        self.n_jobs = n_jobs
        if greater_is_better is None:
            self.greater_is_better = isinstance(metric, str) and metric == "r2"
        else:
            self.greater_is_better = greater_is_better

    def _score_delta(self, baseline_score: float, permuted_score: float) -> float:
        """Compute sign-corrected importance delta (higher = more important)."""
        if self.greater_is_better:
            return float(baseline_score - permuted_score)
        return float(permuted_score - baseline_score)

    def _make_rng(self, item_idx: int, repeat: int) -> np.random.Generator:
        """Create a deterministic per-(item, repeat) generator when random_state is set."""
        if self.random_state is not None:
            seed_seq = np.random.SeedSequence([self.random_state, item_idx, repeat])
            return np.random.default_rng(seed_seq)
        return np.random.default_rng()

    @staticmethod
    def _validate_feature_groups(
        X: pd.DataFrame,
        feature_groups: Mapping[str, Sequence[str]],
    ) -> dict[str, list[str]]:
        """Validate and normalize feature_groups mapping."""
        if not feature_groups:
            raise ValueError("feature_groups must not be empty.")

        normalized: dict[str, list[str]] = {}
        missing_cols: list[str] = []
        for group_name, cols in feature_groups.items():
            col_list = list(cols)
            if not col_list:
                raise ValueError(f"Feature group '{group_name}' must not be empty.")
            for col in col_list:
                if col not in X.columns and col not in missing_cols:
                    missing_cols.append(col)
            normalized[str(group_name)] = col_list

        if missing_cols:
            raise ValueError(f"Columns in feature_groups not found in DataFrame X: {missing_cols}")
        return normalized

    def explain(
        self,
        X: pd.DataFrame,
        y: ArrayLike,
        features: list[str] | None = None,
        groups: GroupLabels | None = None,
        *,
        feature_groups: Mapping[str, Sequence[str]] | None = None,
        **kwargs: Any,
    ) -> FeatureImportanceResult:  # type: ignore[override]
        """Compute conditional permutation importance for features or feature groups.

        Args:
            X: Input features DataFrame.
            y: Target values.
            features: List of features to compute importance for.
                If None (and ``feature_groups`` is None), uses all columns in X.
                Mutually exclusive with ``feature_groups``.
            groups: Pre-defined subgroup labels for 'manual' strategy.
                Required when strategy='manual' and no partitioner is provided.
            feature_groups: Optional mapping from group name to sequence of column
                names to permute jointly within each conditional subgroup (e.g.
                ``{"lags": ["lag_1", "lag_2"], "exog": ["exog"]}``). Mutually
                exclusive with ``features``.

        Returns:
            FeatureImportanceResult containing importance scores.
        """
        if features is not None and feature_groups is not None:
            raise ValueError("Cannot specify both 'features' and 'feature_groups'.")

        y_array = np.asarray(y)
        baseline_pred = self.model.predict(X)
        baseline_score = float(self.metric(y_array, baseline_pred))

        if feature_groups is not None:
            normalized_groups = self._validate_feature_groups(X, feature_groups)
            items: list[tuple[str, list[str]]] = list(normalized_groups.items())
            method = "grouped_conditional_permutation"
        else:
            feature_list = features if features is not None else list(X.columns)
            normalized_groups = None
            items = [(feat, [feat]) for feat in feature_list]
            method = "conditional_permutation"

        results = Parallel(n_jobs=self.n_jobs)(
            delayed(self._compute_group_importance)(X, y_array, cols, groups, item_idx)
            for item_idx, (_name, cols) in enumerate(items)
        )

        names: list[str] = []
        importances: list[float] = []
        stds: list[float] = []
        permuted_scores: dict[str, list[float]] = {}

        for (name, _cols), scores in zip(items, results, strict=True):
            importance_values = [self._score_delta(baseline_score, s) for s in scores]
            names.append(name)
            importances.append(float(np.mean(importance_values)))
            stds.append(float(np.std(importance_values)))
            permuted_scores[name] = scores

        return FeatureImportanceResult(
            feature_names=names,
            importances=np.array(importances, dtype=np.float64),
            std=np.array(stds, dtype=np.float64),
            baseline_score=baseline_score,
            permuted_scores=permuted_scores,
            method=method,
            n_repeats=self.n_repeats,
            feature_groups=normalized_groups,
        )

    def _compute_group_importance(
        self,
        X: pd.DataFrame,
        y: NDArray[np.floating[Any]],
        cols: list[str],
        groups: GroupLabels | None,
        item_idx: int,
    ) -> list[float]:
        """Compute permuted scores for a single feature or feature group across repeats."""
        target: str | list[str] = cols[0] if len(cols) == 1 else cols
        group_labels = self._get_groups(X, target, groups)

        scores: list[float] = []
        for repeat in range(self.n_repeats):
            rng = self._make_rng(item_idx, repeat)
            X_permuted = self._conditional_permute_group(X, cols, group_labels, rng)
            permuted_pred = self.model.predict(X_permuted)
            score = float(self.metric(y, permuted_pred))
            scores.append(score)

        return scores

    def _get_groups(
        self,
        X: pd.DataFrame,
        feature: str | Sequence[str],
        groups: GroupLabels | None,
    ) -> NDArray[np.intp]:
        """Get subgroup labels for conditional permutation."""
        if groups is not None:
            return np.asarray(groups).astype(np.intp)

        if self.partitioner is not None:
            return self.partitioner.fit_get_groups(X, feature)

        if self.strategy == "auto":
            partitioner = TreePartitioner(random_state=self.random_state)
            return partitioner.fit_get_groups(X, feature)

        raise ValueError("For strategy='manual', either provide 'groups' or a 'partitioner'")

    def explain_per_series(
        self,
        X: pd.DataFrame,
        y: ArrayLike,
        series_col: str,
        features: list[str] | None = None,
        min_samples: int = 10,
        *,
        feature_groups: Mapping[str, Sequence[str]] | None = None,
    ) -> dict[Any, FeatureImportanceResult]:
        """Compute conditional permutation importance separately for each series.

        Filters the data by each unique series ID and computes feature (or
        feature-group) importance independently within each individual series.

        Args:
            X: Input features DataFrame.
            y: Target values.
            series_col: Name of the column or MultiIndex level containing series IDs.
            features: List of features to compute importance for.
                If None (and ``feature_groups`` is None), uses all columns except ``series_col``.
                Mutually exclusive with ``feature_groups``.
            min_samples: Minimum number of samples required per series.
                Series with fewer samples are skipped.
            feature_groups: Optional mapping from group name to sequence of column
                names to permute jointly within each series. Mutually exclusive
                with ``features``.

        Returns:
            Dictionary mapping series IDs to FeatureImportanceResult objects.
        """
        if features is not None and feature_groups is not None:
            raise ValueError("Cannot specify both 'features' and 'feature_groups'.")

        y_array = np.asarray(y)
        series_ids = self._get_series_ids_from_data(X, series_col)
        unique_series = series_ids.unique()

        normalized_groups: dict[str, list[str]] | None = None
        if feature_groups is not None:
            normalized_groups = self._validate_feature_groups(X, feature_groups)
        elif features is None:
            exclude_cols = {series_col}
            features = [c for c in X.columns if c not in exclude_cols]

        results: dict[Any, FeatureImportanceResult] = {}

        for series_id in unique_series:
            mask = series_ids == series_id
            X_series = X.loc[mask]
            y_series = y_array[mask]

            if len(X_series) < min_samples:
                continue

            result = self._compute_series_importance(
                X_series,
                y_series,
                features=features,
                feature_groups=normalized_groups,
            )
            results[series_id] = result

        return results

    def _get_series_ids_from_data(
        self,
        X: pd.DataFrame,
        series_col: str,
    ) -> pd.Series:
        """Extract series identifiers from DataFrame."""
        if isinstance(X.index, pd.MultiIndex) and series_col in X.index.names:
            return X.index.get_level_values(series_col).to_series(index=X.index)

        if series_col in X.columns:
            return X[series_col]

        raise KeyError(f"Series column '{series_col}' not found in DataFrame columns or index")

    def _compute_series_importance(
        self,
        X: pd.DataFrame,
        y: NDArray[np.floating[Any]],
        *,
        features: list[str] | None = None,
        feature_groups: dict[str, list[str]] | None = None,
    ) -> FeatureImportanceResult:
        """Compute importance for a single series (jointly for groups if provided)."""
        baseline_pred = self.model.predict(X)
        baseline_score = float(self.metric(y, baseline_pred))

        if feature_groups is not None:
            items: list[tuple[str, list[str]]] = list(feature_groups.items())
            method = "per_series_grouped_permutation"
        else:
            valid_features = [f for f in (features or []) if f in X.columns]
            items = [(f, [f]) for f in valid_features]
            method = "per_series_permutation"

        names: list[str] = []
        importances: list[float] = []
        stds: list[float] = []
        permuted_scores: dict[str, list[float]] = {}
        single_group = np.zeros(len(X), dtype=np.intp)

        for item_idx, (name, cols) in enumerate(items):
            scores: list[float] = []
            for repeat in range(self.n_repeats):
                rng = self._make_rng(item_idx, repeat)
                X_permuted = self._conditional_permute_group(X, cols, single_group, rng)
                permuted_pred = self.model.predict(X_permuted)
                score = float(self.metric(y, permuted_pred))
                scores.append(score)

            importance_values = [self._score_delta(baseline_score, s) for s in scores]
            names.append(name)
            importances.append(float(np.mean(importance_values)))
            stds.append(float(np.std(importance_values)))
            permuted_scores[name] = scores

        return FeatureImportanceResult(
            feature_names=names,
            importances=np.array(importances, dtype=np.float64),
            std=np.array(stds, dtype=np.float64),
            baseline_score=baseline_score,
            permuted_scores=permuted_scores,
            method=method,
            n_repeats=self.n_repeats,
            feature_groups=feature_groups,
        )

    def _conditional_permute_group(
        self,
        X: pd.DataFrame,
        cols: Sequence[str],
        groups: NDArray[np.intp],
        rng: np.random.Generator,
    ) -> pd.DataFrame:
        """Jointly permute one or more columns within subgroups using a shared row permutation.

        Using one row permutation per subgroup preserves the exact joint
        distribution among columns within ``cols`` while breaking dependence
        with ``y`` conditioned on ``groups``.
        """
        X_permuted = X.copy()
        perm_order = np.arange(len(X), dtype=np.intp)

        for group in np.unique(groups):
            idx = np.where(groups == group)[0]
            perm_order[idx] = rng.permutation(idx)

        for col in cols:
            values = X[col].to_numpy()
            X_permuted[col] = values[perm_order]

        return X_permuted

    def _conditional_permute(
        self,
        X: pd.DataFrame,
        feature: str,
        groups: NDArray[np.intp],
        rng: np.random.Generator,
    ) -> pd.DataFrame:
        """Permute a single feature column within subgroups."""
        return self._conditional_permute_group(X, [feature], groups, rng)
