"""Tree-based partitioner for automated conditional subgroup discovery (cs-PFI)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from xeries.core.base import BasePartitioner


class TreePartitioner(BasePartitioner):
    """Partitioner using decision tree leaf nodes for subgroup discovery.

    This implements the Conditional Subgroup Permutation Feature Importance
    (cs-PFI) algorithm. A decision tree is trained to predict the feature (or
    correlated feature group) of interest using all other features. The leaf
    nodes of this tree define homogeneous subgroups for conditional permutation.

    Example:
        >>> partitioner = TreePartitioner(max_depth=4, min_samples_leaf=0.05)
        >>> groups = partitioner.fit_get_groups(X, feature='lag_1')
        >>> lag_groups = partitioner.fit_get_groups(X, feature=['lag_1', 'lag_2'])
    """

    def __init__(
        self,
        max_depth: int | None = 4,
        min_samples_leaf: int | float = 0.05,
        series_col: str | None = None,
        random_state: int | None = None,
    ) -> None:
        """Initialize the tree partitioner.

        Args:
            max_depth: Maximum depth of the decision tree.
            min_samples_leaf: Minimum samples required in a leaf node.
                Can be int (absolute) or float (fraction of total samples).
            series_col: Column with series identifiers to one-hot encode.
                ``None`` (default) auto-detects ``_level_skforecast`` (skforecast 0.21+)
                or ``level`` (MultiIndex / legacy).
            random_state: Random seed for reproducibility.
        """
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.series_col = series_col
        self.random_state = random_state

        self._tree: DecisionTreeRegressor | None = None
        self._encoder: OneHotEncoder | None = None
        self._features: list[str] | None = None
        self._single_group_fallback = False
        self._fitted = False

    @staticmethod
    def _normalize_features(feature: str | Sequence[str]) -> list[str]:
        cols = [feature] if isinstance(feature, str) else list(feature)
        if not cols:
            raise ValueError("feature must be a non-empty column name or sequence of column names.")
        return cols

    def fit(self, X: pd.DataFrame, feature: str | Sequence[str]) -> TreePartitioner:
        """Fit the decision tree to predict the feature or feature group of interest.

        When ``feature`` is a sequence of column names, ALL columns in the group
        are excluded from the conditioning predictor matrix ``X_tree``, and a
        multi-output ``DecisionTreeRegressor`` is fitted on column-standardized
        group targets so all group members contribute equally to splits. If no
        numeric conditioning columns remain after exclusion, the partitioner
        falls back to a single group (label ``0`` for all rows).

        Args:
            X: Input features DataFrame.
            feature: Feature name or sequence of grouped feature names to predict.

        Returns:
            Self for method chaining.
        """
        cols = self._normalize_features(feature)
        missing = [c for c in cols if c not in X.columns]
        if missing:
            raise KeyError(f"Target feature(s) not found in DataFrame: {missing}")

        self._features = cols
        self._encoder = None
        self._tree = None
        self._single_group_fallback = False

        X_tree = self._prepare_tree_features(X, cols)
        if X_tree.shape[1] == 0:
            self._single_group_fallback = True
            self._fitted = True
            return self

        if len(cols) == 1:
            y_tree = X[cols[0]].to_numpy()
        else:
            raw_y = X[cols].to_numpy(dtype=np.float64)
            means = np.mean(raw_y, axis=0)
            stds = np.std(raw_y, axis=0)
            stds = np.where(stds > 0.0, stds, 1.0)
            y_tree = (raw_y - means) / stds

        self._tree = DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
        )
        self._tree.fit(X_tree, y_tree)
        self._fitted = True

        return self

    def get_groups(self, X: pd.DataFrame) -> NDArray[np.intp]:
        """Get leaf node indices as group labels.

        Args:
            X: Input features DataFrame.

        Returns:
            Array of leaf node indices (group labels).

        Raises:
            ValueError: If partitioner has not been fitted.
        """
        if not self._fitted or self._features is None:
            raise ValueError("Partitioner must be fitted before calling get_groups")

        if self._single_group_fallback or self._tree is None:
            return np.zeros(len(X), dtype=np.intp)

        X_tree = self._prepare_tree_features(X, self._features)
        return self._tree.apply(X_tree).astype(np.intp)

    def _prepare_tree_features(
        self,
        X: pd.DataFrame,
        features: list[str],
    ) -> NDArray[np.floating[Any]]:
        """Prepare conditioning features for the decision tree.

        Args:
            X: Input features DataFrame.
            features: Feature column(s) to exclude (targets for tree).

        Returns:
            Prepared feature array for tree training/prediction.
        """
        X_reset = X.reset_index() if isinstance(X.index, pd.MultiIndex) else X.copy()
        X_tree = X_reset.drop(columns=features, errors="ignore")

        if "date" in X_tree.columns:
            X_tree = X_tree.drop(columns=["date"])

        resolved = self._resolve_series_col(X_tree)
        if resolved is not None:
            series_data = X_tree[[resolved]]

            if self._encoder is None:
                self._encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
                encoded = self._encoder.fit_transform(series_data)
            else:
                encoded = self._encoder.transform(series_data)

            encoded_df = pd.DataFrame(
                encoded,
                columns=self._encoder.get_feature_names_out([resolved]),
                index=X_tree.index,
            )
            X_tree = pd.concat(
                [X_tree.drop(columns=[resolved]), encoded_df],
                axis=1,
            )

        numeric_cols = X_tree.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return np.empty((len(X_tree), 0), dtype=np.float64)
        return X_tree[numeric_cols].to_numpy()

    def _resolve_series_col(self, X_tree: pd.DataFrame) -> str | None:
        """Pick series identifier column for encoding."""
        if self.series_col is not None:
            return self.series_col if self.series_col in X_tree.columns else None
        if "_level_skforecast" in X_tree.columns:
            return "_level_skforecast"
        if "level" in X_tree.columns:
            return "level"
        return None

    @property
    def n_groups(self) -> int:
        """Return the number of leaf nodes (groups)."""
        if self._single_group_fallback:
            return 1
        if self._tree is None:
            return 0
        return int(self._tree.get_n_leaves())

    @property
    def tree(self) -> DecisionTreeRegressor | None:
        """Return the fitted decision tree."""
        return self._tree
