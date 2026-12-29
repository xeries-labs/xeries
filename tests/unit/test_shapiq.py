"""Contract and unit tests for ConditionalSHAPIQ and InteractionValuesResult (spec 008)."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from xeries import ConditionalSHAPIQ, InteractionValuesResult
from xeries.adapters import BaseAdapter, SkforecastAdapter, SklearnAdapter, from_skforecast
from xeries.core.types import BaseResult


def _make_panel_df(n_per_series: int = 40, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """Create a small deterministic multi-series tabular DataFrame with interaction signal."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_per_series, freq="D")
    rows = []
    targets = []
    for code, _name in enumerate(["A", "B", "C"]):
        lag_1 = rng.normal(10.0 + 2.0 * code, 1.5, size=n_per_series)
        promo = (rng.random(n_per_series) < 0.35).astype(float)
        weekend = (dates.day_of_week >= 5).astype(float)
        # Positive synergy for A (code=0), negative for B (code=1), none for C (code=2)
        synergy = (2.5 if code == 0 else (-2.0 if code == 1 else 0.0)) * promo * weekend
        y = 0.6 * lag_1 + (1.5 if code == 0 else 0.5) * promo + 1.0 * weekend + synergy
        y += rng.normal(0.0, 0.2, size=n_per_series)
        for t in range(n_per_series):
            rows.append(
                {
                    "ds": dates[t],
                    "lag_1": lag_1[t],
                    "promo": promo[t],
                    "weekend": weekend[t],
                    "level": code,
                }
            )
            targets.append(y[t])

    df = pd.DataFrame(rows).set_index("ds")
    return df, pd.Series(targets, index=df.index, name="y")


def _make_skforecast_p6_setup(
    n_days: int = 60,
    seed: int = 42,
) -> tuple[SkforecastAdapter, pd.DataFrame, pd.Series]:
    """Build a 7-feature P6-shaped skforecast ForecasterRecursiveMultiSeries setup."""
    from skforecast.recursive import ForecasterRecursiveMultiSeries

    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    promo_a = ((np.arange(n_days) % 14) < 7).astype(int)
    promo_b = ((np.arange(n_days) % 14) >= 7).astype(int)
    weekend = (dates.day_of_week >= 5).astype(int)

    series = {
        "product_a": pd.Series(
            100.0 + 15.0 * promo_a - 10.0 * promo_b + 8.0 * weekend + rng.normal(0, 2.0, n_days),
            index=dates,
            name="product_a",
        ),
        "product_b": pd.Series(
            120.0 - 12.0 * promo_a + 18.0 * promo_b + 8.0 * weekend + rng.normal(0, 2.0, n_days),
            index=dates,
            name="product_b",
        ),
        "product_c": pd.Series(
            110.0 + 8.0 * weekend + rng.normal(0, 2.0, n_days),
            index=dates,
            name="product_c",
        ),
    }
    exog = pd.DataFrame(
        {"promo_a": promo_a, "promo_b": promo_b, "weekend": weekend},
        index=dates,
    )

    fc = ForecasterRecursiveMultiSeries(
        estimator=RandomForestRegressor(
            n_estimators=8,
            max_depth=4,
            min_samples_leaf=2,
            random_state=seed,
        ),
        lags=[1, 2, 7],
        encoding="ordinal",
    )
    fc.fit(series=series, exog=exog, suppress_warnings=True)
    adapter = from_skforecast(fc, series=series, exog=exog)
    X, y = adapter.get_training_data(suppress_warnings=True)
    return adapter, X, y


class TestAdapterUnderlyingModel:
    """Contract tests for BaseAdapter.get_underlying_model()."""

    def test_base_adapter_default_returns_self(self) -> None:
        class DummyAdapter(BaseAdapter):
            def get_training_data(
                self, *args: Any, **kwargs: Any
            ) -> tuple[pd.DataFrame, pd.Series]:
                return pd.DataFrame(), pd.Series(dtype=float)

            def predict(self, X: pd.DataFrame) -> np.ndarray:
                return np.zeros(len(X))

            def get_feature_names(self) -> list[str]:
                return []

            def get_series_column(self) -> str:
                return "level"

        adapter = DummyAdapter()
        assert adapter.get_underlying_model() is adapter

    def test_sklearn_adapter_returns_wrapped_model(self) -> None:
        X, y = _make_panel_df(20)
        rf = RandomForestRegressor(n_estimators=5, random_state=0).fit(X, y)
        adapter = SklearnAdapter(rf, X, y, series_col="level")
        assert adapter.get_underlying_model() is rf

    def test_skforecast_adapter_returns_fitted_estimator(self) -> None:
        adapter, _, _ = _make_skforecast_p6_setup(n_days=35)
        assert adapter.get_underlying_model() is adapter.forecaster.estimator


class TestConditionalSHAPIQValidation:
    """Contract tests for input validation and error handling."""

    def test_missing_shapiq_raises_actionable_import_error(self) -> None:
        X, y = _make_panel_df(15)
        rf = RandomForestRegressor(n_estimators=5, random_state=0).fit(X, y)
        real_import = builtins.__import__

        def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "shapiq" or name.startswith("shapiq."):
                raise ImportError("No module named 'shapiq'")
            return real_import(name, *args, **kwargs)

        with (
            patch.object(builtins, "__import__", side_effect=blocked_import),
            pytest.raises(ImportError, match=r"xeries\[shapiq\]"),
        ):
            ConditionalSHAPIQ(rf, series_col="level")

    def test_invalid_parameters_raise_value_error(self) -> None:
        X, y = _make_panel_df(15)
        rf = RandomForestRegressor(n_estimators=5, random_state=0).fit(X, y)

        with pytest.raises(ValueError, match="index"):
            ConditionalSHAPIQ(rf, index="NOT_AN_INDEX")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="max_order"):
            ConditionalSHAPIQ(rf, max_order=0)

        with pytest.raises(ValueError, match="explainer_type"):
            ConditionalSHAPIQ(rf, explainer_type="invalid")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="background_strategy"):
            ConditionalSHAPIQ(rf, background_strategy="invalid")  # type: ignore[arg-type]

    def test_tabular_without_background_raises_value_error(self) -> None:
        X, y = _make_panel_df(20)
        ridge = Ridge().fit(X, y)
        with pytest.raises(ValueError, match="background_data"):
            ConditionalSHAPIQ(ridge, background_data=None, series_col="level")

    def test_single_leaf_tree_guard_raises_clear_value_error(self) -> None:
        X, y = _make_panel_df(20)
        rf = RandomForestRegressor(n_estimators=5, random_state=0).fit(X, y)

        with (
            patch(
                "shapiq.TreeExplainer",
                side_effect=TypeError("unsupported operand type(s) for *: 'float' and 'NoneType'"),
            ),
            pytest.raises(ValueError, match="single-leaf"),
        ):
            ConditionalSHAPIQ(rf, series_col="level", explainer_type="tree")


class TestConditionalSHAPIQTreeAndSkforecast:
    """Contract tests for TreeExplainer path, SkforecastAdapter, and P6 7-feature schema."""

    def test_tree_explainer_efficiency_and_sklearn_adapter_unwrapping(self) -> None:
        X, y = _make_panel_df(30, seed=7)
        rf = RandomForestRegressor(n_estimators=10, max_depth=4, random_state=7).fit(X, y)
        adapter = SklearnAdapter(rf, X, y, series_col="level")

        explainer = ConditionalSHAPIQ(adapter, series_col="level", max_order=2, index="k-SII")
        X_sub = X.iloc[:12]
        result = explainer.explain(X_sub, n_jobs=1)

        assert isinstance(result, InteractionValuesResult)
        assert isinstance(result, BaseResult)
        assert result.feature_names == list(X.columns)
        assert result.index == "k-SII"
        assert result.max_order == 2
        assert result.base_values.shape == (12,)
        assert result.main_effects.shape == (12, X.shape[1])

        # Verify exact k-SII efficiency: base + sum(order 1) + sum(order 2) == predict(X)
        preds = rf.predict(X_sub)
        reconstructed = result.base_values + result.main_effects.sum(axis=1)
        for pair_vals in result.interaction_values.values():
            reconstructed = reconstructed + pair_vals
        np.testing.assert_allclose(reconstructed, preds, atol=1e-6)

    def test_skforecast_p6_7_features_decoding_mask_and_batched_explain_x(self) -> None:
        adapter, X, _ = _make_skforecast_p6_setup(n_days=50, seed=11)
        expected_features = [
            "lag_1",
            "lag_2",
            "lag_7",
            "_level_skforecast",
            "promo_a",
            "promo_b",
            "weekend",
        ]
        assert list(X.columns) == expected_features

        explainer = ConditionalSHAPIQ(adapter, max_order=2, index="k-SII", n_jobs=1)
        active_mask = (X["promo_a"] == 1) & (X["weekend"] == 1)
        assert int(active_mask.sum()) > 0

        with patch.object(
            explainer._explainer,
            "explain_X",
            wraps=explainer._explainer.explain_X,
        ) as spy_explain_x:
            result = explainer.explain(X, mask=active_mask, n_jobs=1)
            assert spy_explain_x.call_count == 1

        n_active = int(active_mask.sum())
        assert result.feature_names == expected_features
        assert "_level_skforecast" in result.feature_names
        assert result.base_values.shape == (n_active,)
        assert result.series_ids is not None
        assert set(result.series_ids.unique()).issubset({"product_a", "product_b", "product_c"})
        assert result.timestamps is not None
        assert len(result.timestamps) == n_active

        # Verify exact k-SII efficiency on masked rows
        preds = adapter.predict(X.loc[active_mask])
        reconstructed = result.base_values + result.main_effects.sum(axis=1)
        for pair_vals in result.interaction_values.values():
            reconstructed = reconstructed + pair_vals
        np.testing.assert_allclose(reconstructed, preds, atol=1e-6)

        # Verify local_interactions() day-level trajectory
        local_df = result.local_interactions(
            pairs=[("_level_skforecast", "promo_a")],
            series_id="product_a",
        )
        assert list(local_df.columns) == ["timestamp", "series_id", "features", "value"]
        assert (local_df["series_id"] == "product_a").all()
        assert len(local_df) == int((result.series_ids == "product_a").sum())

    def test_empty_mask_raises_value_error(self) -> None:
        X, y = _make_panel_df(20)
        rf = RandomForestRegressor(n_estimators=5, random_state=0).fit(X, y)
        explainer = ConditionalSHAPIQ(rf, series_col="level")
        empty_mask = np.zeros(len(X), dtype=bool)
        with pytest.raises(ValueError, match="mask"):
            explainer.explain(X, mask=empty_mask)

    def test_explain_instance_per_series_and_global_interactions(self) -> None:
        X, y = _make_panel_df(25, seed=3)
        rf = RandomForestRegressor(n_estimators=8, max_depth=4, random_state=3).fit(X, y)
        explainer = ConditionalSHAPIQ(rf, series_col="level", max_order=2)

        single = explainer.explain_instance(X.iloc[0])
        assert isinstance(single, InteractionValuesResult)
        assert single.base_values.shape == (1,)

        per_series = explainer.explain_per_series(X.iloc[:30], min_samples=1)
        assert len(per_series) >= 1
        assert all(isinstance(r, InteractionValuesResult) for r in per_series.values())

        global_df = explainer.global_interactions(X, order=2, n_samples=15)
        assert isinstance(global_df, pd.DataFrame)
        assert "features" in global_df.columns
        assert "mean_abs" in global_df.columns


class TestConditionalSHAPIQTabular:
    """Contract tests for model-agnostic TabularExplainer path."""

    @pytest.mark.parametrize("strategy", ["series", "global"])
    def test_tabular_deterministic_with_fixed_random_state(self, strategy: str) -> None:
        X, y = _make_panel_df(20, seed=5)
        ridge = Ridge().fit(X, y)

        exp1 = ConditionalSHAPIQ(
            ridge,
            background_data=X,
            series_col="level",
            explainer_type="auto",
            background_strategy=strategy,  # type: ignore[arg-type]
            n_background_samples=15,
            budget=32,
            random_state=123,
        )
        exp2 = ConditionalSHAPIQ(
            ridge,
            background_data=X,
            series_col="level",
            explainer_type="auto",
            background_strategy=strategy,  # type: ignore[arg-type]
            n_background_samples=15,
            budget=32,
            random_state=123,
        )

        X_eval = X.iloc[[0, 1, 20, 21]]
        r1 = exp1.explain(X_eval)
        r2 = exp2.explain(X_eval)

        assert r1.metadata["explainer_type"] == "tabular"
        np.testing.assert_allclose(r1.base_values, r2.base_values, atol=1e-10)
        np.testing.assert_allclose(r1.main_effects, r2.main_effects, atol=1e-10)
        for key in r1.interaction_values:
            np.testing.assert_allclose(
                r1.interaction_values[key],
                r2.interaction_values[key],
                atol=1e-10,
            )


class TestInteractionValuesResultHelpersAndSerialization:
    """Contract tests for InteractionValuesResult methods and zero-shapiq serialization."""

    @pytest.fixture
    def sample_result(self) -> InteractionValuesResult:
        rng = np.random.default_rng(99)
        n = 12
        dates = pd.date_range("2025-01-01", periods=6, freq="D").tolist() * 2
        series_ids = pd.Series(["A"] * 6 + ["B"] * 6, name="series_id")
        data = pd.DataFrame(
            {
                "promo": [1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0],
                "weekend": [0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0],
                "lag_1": rng.normal(10.0, 1.0, size=n),
            },
            index=pd.DatetimeIndex(dates),
        )
        return InteractionValuesResult(
            feature_names=["promo", "weekend", "lag_1"],
            index="k-SII",
            max_order=2,
            min_order=0,
            base_values=np.full(n, 5.0, dtype=np.float64),
            main_effects=rng.normal(0.0, 1.0, size=(n, 3)),
            interaction_values={
                (0, 1): np.array(
                    [0.5, 1.2, 0.0, 0.1, 1.1, 0.0, -0.4, -0.1, 0.0, -0.8, 0.0, 0.0],
                    dtype=np.float64,
                ),
                (0, 2): rng.normal(0.0, 0.2, size=n),
                (1, 2): rng.normal(0.0, 0.1, size=n),
            },
            data=data,
            series_ids=series_ids,
            timestamps=pd.DatetimeIndex(dates),
            metadata={"explainer_type": "tree", "schema_version": "1.0.0"},
        )

    def test_pairwise_top_by_series_and_to_dataframe(
        self, sample_result: InteractionValuesResult
    ) -> None:
        mat = sample_result.pairwise_matrix(agg="mean")
        assert mat.shape == (3, 3)
        assert list(mat.index) == ["promo", "weekend", "lag_1"]
        np.testing.assert_allclose(mat.to_numpy(), mat.to_numpy().T)

        # Order-independent pair lookup
        v1 = sample_result.get_interaction(("promo", "weekend"))
        v2 = sample_result.get_interaction(("weekend", "promo"))
        np.testing.assert_array_equal(v1, v2)

        with pytest.raises(KeyError, match="nonexistent"):
            sample_result.get_interaction(("promo", "nonexistent"))

        top = sample_result.top_interactions(k=2, order=2)
        assert len(top) == 2
        assert list(top.columns) == [
            "features",
            "order",
            "mean",
            "mean_abs",
            "std",
            "positive_frac",
        ]

        by_s = sample_result.by_series(order=2, agg="mean")
        assert set(by_s.index) == {"A", "B"}

        df = sample_result.to_dataframe(order=2)
        assert {"sample_idx", "series_id", "timestamp", "features", "order", "value"}.issubset(
            df.columns
        )

    def test_slice_regime_boolean_and_callable_non_mutating(
        self, sample_result: InteractionValuesResult
    ) -> None:
        orig_len = len(sample_result.base_values)
        sliced = sample_result.slice_regime(lambda df: df["promo"] == 1)
        assert len(sample_result.base_values) == orig_len
        assert len(sliced.base_values) == 5
        assert sliced.series_ids is not None
        assert len(sliced.series_ids) == 5
        assert sliced.timestamps is not None
        assert len(sliced.timestamps) == 5

        with pytest.raises(ValueError, match="empty"):
            sample_result.slice_regime(np.zeros(orig_len, dtype=bool))

    def test_shapiq_free_serialization_dict_and_npz_roundtrip(
        self,
        sample_result: InteractionValuesResult,
        tmp_path: Path,
    ) -> None:
        out_path = tmp_path / "interactions.npz"
        real_import = builtins.__import__

        def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "shapiq" or name.startswith("shapiq."):
                raise ImportError("shapiq is not installed")
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=blocked_import):
            payload = sample_result.to_dict()
            from_d = InteractionValuesResult.from_dict(payload)
            saved = sample_result.save(out_path)
            loaded = InteractionValuesResult.load(saved)

        for restored in (from_d, loaded):
            assert restored.feature_names == sample_result.feature_names
            assert restored.index == sample_result.index
            assert restored.max_order == sample_result.max_order
            assert restored.min_order == sample_result.min_order
            np.testing.assert_allclose(restored.base_values, sample_result.base_values)
            np.testing.assert_allclose(restored.main_effects, sample_result.main_effects)
            assert set(restored.interaction_values.keys()) == set(
                sample_result.interaction_values.keys()
            )
            for k, arr in sample_result.interaction_values.items():
                np.testing.assert_allclose(restored.interaction_values[k], arr)
            assert restored.series_ids is not None
            assert list(restored.series_ids) == list(sample_result.series_ids)  # type: ignore[arg-type]
            assert restored.timestamps is not None
            assert len(restored.timestamps) == len(sample_result.timestamps)  # type: ignore[arg-type]
            assert restored.metadata["explainer_type"] == "tree"
