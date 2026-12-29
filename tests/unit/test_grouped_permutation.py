"""Contract tests for grouped conditional PFI, r2 sign fix, and random_state=0 (spec 015)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from xeries import (
    ConditionalPermutationImportance,
    FeatureImportanceResult,
    ManualPartitioner,
    TreePartitioner,
)


def _make_correlated_lag_panel(
    n_per_series: int = 80,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build multi-series panel where lag_1 and lag_2 are highly correlated."""
    rng = np.random.default_rng(seed)
    frames = []
    targets = []
    for s_code, scale in enumerate([1.0, 2.0, 3.0]):
        base = rng.normal(10.0 * scale, 2.0 * scale, size=n_per_series)
        lag_1 = base + rng.normal(0.0, 0.1 * scale, size=n_per_series)
        lag_2 = base + rng.normal(0.0, 0.1 * scale, size=n_per_series)
        exog = rng.normal(0.0, 1.0, size=n_per_series)
        noise = rng.normal(0.0, 1.0, size=n_per_series)
        # Strong lag signal + moderate exog signal (only series 0 & 1) + pure noise
        exog_coef = 3.0 if s_code < 2 else 0.0
        y = 0.5 * lag_1 + 0.5 * lag_2 + exog_coef * exog + rng.normal(0.0, 0.3, size=n_per_series)
        frames.append(
            pd.DataFrame(
                {
                    "lag_1": lag_1,
                    "lag_2": lag_2,
                    "exog": exog,
                    "noise": noise,
                    "level": s_code,
                }
            )
        )
        targets.append(y)

    X = pd.concat(frames, ignore_index=True)
    y_series = pd.Series(np.concatenate(targets), name="y")
    return X, y_series


class TestMultiColumnPartitioners:
    """Contract tests for multi-column conditioning/exclusion in partitioners."""

    def test_tree_partitioner_excludes_entire_group_from_conditioning_set(self) -> None:
        X, _ = _make_correlated_lag_panel(n_per_series=40, seed=1)
        # Drop 'level' OHE ambiguity by using explicit numeric features only
        X_num = X[["lag_1", "lag_2", "exog", "noise"]].copy()

        tp = TreePartitioner(max_depth=3, min_samples_leaf=0.1, random_state=0)
        groups = tp.fit_get_groups(X_num, feature=["lag_1", "lag_2"])

        assert groups.shape == (len(X_num),)
        assert groups.dtype == np.intp
        assert tp.tree is not None
        # Only ["exog", "noise"] remain in X_tree (2 features, NOT 3!)
        assert tp.tree.n_features_in_ == 2
        assert tp.n_groups >= 1

    def test_tree_partitioner_single_group_fallback_when_all_columns_in_group(self) -> None:
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 4.0, 6.0, 8.0]})
        tp = TreePartitioner(max_depth=3, random_state=0)
        groups = tp.fit_get_groups(X, feature=["a", "b"])
        assert groups.shape == (4,)
        assert np.all(groups == 0)
        assert tp.n_groups == 1

    def test_manual_partitioner_accepts_feature_sequence(self) -> None:
        X, _ = _make_correlated_lag_panel(n_per_series=20, seed=2)
        mp = ManualPartitioner({0: "g0", 1: "g1", 2: "g1"}, series_col="level")
        groups = mp.fit_get_groups(X, feature=["lag_1", "lag_2"])
        assert groups.shape == (len(X),)
        assert mp.n_groups == 2


class TestGroupedConditionalPFI:
    """Contract tests for feature_groups joint conditional permutation."""

    def test_grouped_pfi_ranks_correlated_lag_group_and_sets_metadata(self) -> None:
        X, y = _make_correlated_lag_panel(n_per_series=60, seed=10)
        model = RandomForestRegressor(n_estimators=20, max_depth=6, random_state=10).fit(X, y)

        groups_spec = {
            "lags": ["lag_1", "lag_2"],
            "exog": ["exog"],
            "noise": ["noise"],
        }
        explainer = ConditionalPermutationImportance(
            model=model,
            metric="mse",
            strategy="auto",
            n_repeats=5,
            n_jobs=1,
            random_state=42,
        )
        result = explainer.explain(X, y, feature_groups=groups_spec)

        assert isinstance(result, FeatureImportanceResult)
        assert result.feature_names == ["lags", "exog", "noise"]
        assert result.method == "grouped_conditional_permutation"
        assert result.feature_groups == groups_spec
        assert result.std is not None
        assert len(result.std) == 3

        df = result.to_dataframe().set_index("feature")
        assert df.loc["lags", "importance"] > df.loc["noise", "importance"]

    def test_joint_permutation_preserves_intragroup_pairs_within_subgroups(self) -> None:
        X, y = _make_correlated_lag_panel(n_per_series=40, seed=12)
        # Construct exact paired values: lag_2 == 2 * lag_1 + 1.0
        X = X.copy()
        X["lag_2"] = 2.0 * X["lag_1"] + 1.0
        seen_frames: list[pd.DataFrame] = []

        class RecordingModel:
            def predict(self, df: pd.DataFrame) -> np.ndarray:
                seen_frames.append(df.copy())
                return (0.5 * df["lag_1"] + 0.5 * df["lag_2"] + df["exog"]).to_numpy()

        mp = ManualPartitioner({0: "A", 1: "B", 2: "C"}, series_col="level")
        explainer = ConditionalPermutationImportance(
            model=RecordingModel(),
            metric="mse",
            strategy="manual",
            partitioner=mp,
            n_repeats=3,
            n_jobs=1,
            random_state=7,
        )
        explainer.explain(X, y, feature_groups={"lags": ["lag_1", "lag_2"]})

        # First call is baseline; next 3 calls are permuted repeats
        assert len(seen_frames) == 4
        orig_pairs_by_level = {
            lvl: set(
                zip(
                    X.loc[X["level"] == lvl, "lag_1"],
                    X.loc[X["level"] == lvl, "lag_2"],
                    strict=True,
                )
            )
            for lvl in [0, 1, 2]
        }
        for perm_df in seen_frames[1:]:
            # Exact linear invariant lag_2 == 2*lag_1 + 1 MUST hold row-by-row (joint move!)
            np.testing.assert_allclose(
                perm_df["lag_2"].to_numpy(),
                2.0 * perm_df["lag_1"].to_numpy() + 1.0,
                atol=1e-12,
            )
            # Every permuted row's (lag_1, lag_2) tuple MUST come from its own subgroup
            for lvl in [0, 1, 2]:
                perm_pairs = set(
                    zip(
                        perm_df.loc[perm_df["level"] == lvl, "lag_1"],
                        perm_df.loc[perm_df["level"] == lvl, "lag_2"],
                        strict=True,
                    )
                )
                assert perm_pairs == orig_pairs_by_level[lvl]
            # And values were actually permuted
            assert not np.array_equal(perm_df["lag_1"].to_numpy(), X["lag_1"].to_numpy())

    def test_explain_per_series_with_feature_groups(self) -> None:
        X, y = _make_correlated_lag_panel(n_per_series=50, seed=15)
        model = Ridge().fit(X, y)
        groups_spec = {"lags": ["lag_1", "lag_2"], "exog": ["exog"], "noise": ["noise"]}

        explainer = ConditionalPermutationImportance(
            model=model,
            metric="mse",
            n_repeats=5,
            n_jobs=1,
            random_state=0,
        )
        per_series = explainer.explain_per_series(
            X, y, series_col="level", feature_groups=groups_spec
        )
        assert set(per_series.keys()) == {0, 1, 2}
        for res in per_series.values():
            assert res.feature_names == ["lags", "exog", "noise"]
            assert res.method == "per_series_grouped_permutation"
            assert res.feature_groups == groups_spec
            df = res.to_dataframe().set_index("feature")
            assert df.loc["lags", "importance"] > df.loc["noise", "importance"]

    def test_feature_groups_validation_errors(self) -> None:
        X, y = _make_correlated_lag_panel(n_per_series=20, seed=3)
        model = Ridge().fit(X, y)
        explainer = ConditionalPermutationImportance(model=model, n_jobs=1, random_state=0)

        with pytest.raises(ValueError, match="features.*feature_groups"):
            explainer.explain(X, y, features=["lag_1"], feature_groups={"lags": ["lag_1", "lag_2"]})

        with pytest.raises(ValueError, match="empty"):
            explainer.explain(X, y, feature_groups={})

        with pytest.raises(ValueError, match="empty"):
            explainer.explain(X, y, feature_groups={"lags": []})

        with pytest.raises(ValueError, match="missing_col"):
            explainer.explain(X, y, feature_groups={"bad": ["lag_1", "missing_col"]})

        with pytest.raises(ValueError, match="features.*feature_groups"):
            explainer.explain_per_series(
                X,
                y,
                series_col="level",
                features=["lag_1"],
                feature_groups={"lags": ["lag_1", "lag_2"]},
            )


class TestR2SignAndRandomStateZeroFixes:
    """Contract tests for r2 sign inversion and random_state=0 determinism."""

    def test_r2_metric_gives_positive_importance_for_informative_features(self) -> None:
        X, y = _make_correlated_lag_panel(n_per_series=60, seed=21)
        model = Ridge().fit(X, y)

        explainer = ConditionalPermutationImportance(
            model=model,
            metric="r2",
            strategy="auto",
            n_repeats=5,
            n_jobs=1,
            random_state=42,
        )
        res_single = explainer.explain(X, y, features=["lag_1", "exog", "noise"])
        df_single = res_single.to_dataframe().set_index("feature")
        assert df_single.loc["lag_1", "importance"] > 0.0
        assert df_single.loc["exog", "importance"] > 0.0
        assert df_single.loc["lag_1", "importance"] > df_single.loc["noise", "importance"]

        res_grouped = explainer.explain(
            X, y, feature_groups={"lags": ["lag_1", "lag_2"], "noise": ["noise"]}
        )
        df_grouped = res_grouped.to_dataframe().set_index("feature")
        assert df_grouped.loc["lags", "importance"] > 0.0
        assert df_grouped.loc["lags", "importance"] > df_grouped.loc["noise", "importance"]

        per_series = explainer.explain_per_series(
            X,
            y,
            series_col="level",
            feature_groups={"lags": ["lag_1", "lag_2"], "noise": ["noise"]},
        )
        for res in per_series.values():
            ps_df = res.to_dataframe().set_index("feature")
            assert ps_df.loc["lags", "importance"] > 0.0

    @pytest.mark.parametrize("seed", [0, 42])
    def test_determinism_with_random_state_zero_and_42(self, seed: int) -> None:
        X, y = _make_correlated_lag_panel(n_per_series=40, seed=9)
        model = Ridge().fit(X, y)
        groups_spec = {"lags": ["lag_1", "lag_2"], "exog": ["exog"]}

        e1 = ConditionalPermutationImportance(
            model=model, metric="r2", n_repeats=5, n_jobs=1, random_state=seed
        )
        e2 = ConditionalPermutationImportance(
            model=model, metric="r2", n_repeats=5, n_jobs=1, random_state=seed
        )

        r1 = e1.explain(X, y, feature_groups=groups_spec)
        r2 = e2.explain(X, y, feature_groups=groups_spec)
        np.testing.assert_array_equal(r1.importances, r2.importances)
        assert r1.std is not None and r2.std is not None
        np.testing.assert_array_equal(r1.std, r2.std)

        p1 = e1.explain_per_series(X, y, series_col="level", feature_groups=groups_spec)
        p2 = e2.explain_per_series(X, y, series_col="level", feature_groups=groups_spec)
        for sid in p1:
            np.testing.assert_array_equal(p1[sid].importances, p2[sid].importances)
