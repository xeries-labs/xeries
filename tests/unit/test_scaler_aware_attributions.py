"""Contract tests for scaler-aware attributions and adapter-unwrapped ConditionalSHAP (spec 016)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, RobustScaler, StandardScaler

from xeries import (
    ConditionalSHAP,
    ConditionalSHAPIQ,
    InteractionValuesResult,
    SkforecastAdapter,
    SklearnAdapter,
    from_skforecast,
)
from xeries.core.types import SHAPResult


def _make_scaled_skforecast_p6(
    n_days: int = 55,
    seed: int = 42,
    transformer_series: Any = None,
) -> tuple[SkforecastAdapter, pd.DataFrame, pd.Series]:
    """Build a 7-feature P6-shaped scaled ForecasterRecursiveMultiSeries setup."""
    from skforecast.recursive import ForecasterRecursiveMultiSeries

    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    promo_a = ((np.arange(n_days) % 14) < 7).astype(int)
    promo_b = ((np.arange(n_days) % 14) >= 7).astype(int)
    weekend = (dates.day_of_week >= 5).astype(int)

    # Deliberately distinct scales across series (A ~ 200, B ~ 2400, C ~ 50)
    series = {
        "product_a": pd.Series(
            200.0 + 30.0 * promo_a - 20.0 * promo_b + 15.0 * weekend + rng.normal(0, 4.0, n_days),
            index=dates,
            name="product_a",
        ),
        "product_b": pd.Series(
            2400.0
            - 200.0 * promo_a
            + 350.0 * promo_b
            + 120.0 * weekend
            + rng.normal(0, 30.0, n_days),
            index=dates,
            name="product_b",
        ),
        "product_c": pd.Series(
            50.0 + 5.0 * weekend + rng.normal(0, 1.5, n_days),
            index=dates,
            name="product_c",
        ),
    }
    exog = pd.DataFrame(
        {"promo_a": promo_a, "promo_b": promo_b, "weekend": weekend},
        index=dates,
    )

    tf = StandardScaler() if transformer_series is None else transformer_series
    fc = ForecasterRecursiveMultiSeries(
        estimator=RandomForestRegressor(
            n_estimators=8,
            max_depth=4,
            min_samples_leaf=2,
            random_state=seed,
        ),
        lags=[1, 2, 7],
        encoding="ordinal",
        transformer_series=tf,
    )
    fc.fit(series=series, exog=exog, suppress_warnings=True)
    adapter = from_skforecast(fc, series=series, exog=exog)
    X, y = adapter.get_training_data(suppress_warnings=True)
    return adapter, X, y


class TestAffineInverseTransformMath:
    """Contract tests for exact slope-only attributions + affine base value back-transform."""

    @pytest.mark.parametrize(
        "scaler_cls",
        [StandardScaler, MinMaxScaler, RobustScaler],
    )
    def test_shap_result_inverse_transform_single_scaler_exact_additivity(
        self, scaler_cls: type[Any]
    ) -> None:
        rng = np.random.default_rng(1)
        y_orig = rng.normal(loc=500.0, scale=75.0, size=(30, 1))
        scaler = scaler_cls().fit(y_orig)

        z_hat = rng.normal(0.0, 1.0, size=10)
        base_z = np.full(10, 0.25, dtype=np.float64)
        # Construct synthetic SHAP values that sum exactly to z_hat - base_z
        shap_z = rng.normal(0.0, 0.4, size=(10, 3))
        shap_z[:, -1] = (z_hat - base_z) - shap_z[:, :-1].sum(axis=1)

        res = SHAPResult(
            shap_values=shap_z.copy(),
            base_values=base_z.copy(),
            feature_names=["lag_1", "promo", "weekend"],
            data=np.zeros((10, 3)),
        )
        res_orig = res.inverse_transform(scaler)

        # Non-mutating check
        np.testing.assert_array_equal(res.shap_values, shap_z)
        np.testing.assert_array_equal(res.base_values, base_z)
        assert res.scale_space == "model"
        assert res_orig.scale_space == "original"

        # Expected original predictions via scaler.inverse_transform
        y_hat_orig = scaler.inverse_transform(z_hat.reshape(-1, 1)).ravel()
        reconstructed = res_orig.base_values + res_orig.shap_values.sum(axis=1)
        np.testing.assert_allclose(reconstructed, y_hat_orig, atol=1e-6)

        # Verify naive scaler.inverse_transform(shap_values) trap is AVOIDED (intercept NOT added!)
        naive_first_col = scaler.inverse_transform(shap_z[:, :1]).ravel()
        assert not np.allclose(res_orig.shap_values[:, 0], naive_first_col)

    def test_shap_result_inverse_transform_mixed_per_series_scalers(self) -> None:
        rng = np.random.default_rng(2)
        scalers = {
            "A": StandardScaler().fit(rng.normal(100.0, 10.0, size=(40, 1))),
            "B": MinMaxScaler().fit(rng.uniform(500.0, 1500.0, size=(40, 1))),
            "C": RobustScaler().fit(rng.normal(20.0, 3.0, size=(40, 1))),
        }

        series_ids = pd.Series(["A", "A", "B", "B", "C", "C"])
        z_hat = rng.normal(0.0, 1.0, size=6)
        base_z = np.full(6, 0.1, dtype=np.float64)
        shap_z = rng.normal(0.0, 0.3, size=(6, 4))
        shap_z[:, -1] = (z_hat - base_z) - shap_z[:, :-1].sum(axis=1)

        res = SHAPResult(
            shap_values=shap_z,
            base_values=base_z,
            feature_names=["f0", "f1", "f2", "f3"],
            data=np.zeros((6, 4)),
            series_ids=series_ids,
        )
        res_orig = res.inverse_transform(scalers)

        expected_y = np.array(
            [
                scalers[sid].inverse_transform(np.array([[z]])).ravel()[0]
                for sid, z in zip(series_ids, z_hat, strict=True)
            ]
        )
        reconstructed = res_orig.base_values + res_orig.shap_values.sum(axis=1)
        np.testing.assert_allclose(reconstructed, expected_y, atol=1e-6)

    def test_interaction_values_result_inverse_transform_preserves_ksii_efficiency(self) -> None:
        rng = np.random.default_rng(3)
        scalers = {
            "A": StandardScaler().fit(rng.normal(200.0, 25.0, size=(40, 1))),
            "B": MinMaxScaler().fit(rng.uniform(1000.0, 3000.0, size=(40, 1))),
        }
        series_ids = pd.Series(["A", "A", "A", "B", "B", "B"])
        z_hat = rng.normal(0.0, 1.0, size=6)
        base_z = np.full(6, 0.2, dtype=np.float64)
        main_z = rng.normal(0.0, 0.3, size=(6, 3))
        inter_01 = rng.normal(0.0, 0.15, size=6)
        inter_02 = (z_hat - base_z) - main_z.sum(axis=1) - inter_01

        iv_res = InteractionValuesResult(
            feature_names=["f0", "f1", "f2"],
            index="k-SII",
            max_order=2,
            min_order=0,
            base_values=base_z.copy(),
            main_effects=main_z.copy(),
            interaction_values={(0, 1): inter_01.copy(), (0, 2): inter_02.copy()},
            series_ids=series_ids,
        )
        iv_orig = iv_res.inverse_transform(scalers)

        # Non-mutating
        np.testing.assert_array_equal(iv_res.base_values, base_z)
        assert iv_orig.metadata["scale_space"] == "original"

        expected_y = np.array(
            [
                scalers[sid].inverse_transform(np.array([[z]])).ravel()[0]
                for sid, z in zip(series_ids, z_hat, strict=True)
            ]
        )
        reconstructed = (
            iv_orig.base_values
            + iv_orig.main_effects.sum(axis=1)
            + iv_orig.interaction_values[(0, 1)]
            + iv_orig.interaction_values[(0, 2)]
        )
        np.testing.assert_allclose(reconstructed, expected_y, atol=1e-6)

    def test_inverse_transform_validation_errors(self) -> None:
        log_tf = FunctionTransformer(func=np.log1p, inverse_func=np.expm1)
        res = SHAPResult(
            shap_values=np.ones((4, 2)),
            base_values=np.zeros(4),
            feature_names=["a", "b"],
            data=np.zeros((4, 2)),
            series_ids=pd.Series(["A", "A", "B", "B"]),
        )
        with pytest.raises(ValueError, match="affine"):
            res.inverse_transform(log_tf)

        std_a = StandardScaler().fit(np.array([[10.0], [20.0]]))
        with pytest.raises(KeyError, match="B"):
            res.inverse_transform({"A": std_a})

        res_no_sid = SHAPResult(
            shap_values=np.ones((4, 2)),
            base_values=np.zeros(4),
            feature_names=["a", "b"],
            data=np.zeros((4, 2)),
            series_ids=None,
        )
        with pytest.raises(ValueError, match="series_ids"):
            res_no_sid.inverse_transform({"A": std_a})


class TestAdapterUnwrappingAndOriginalScaleEndToEnd:
    """Contract tests for SkforecastAdapter transformers and ConditionalSHAP/SHAPIQ unwrapping."""

    def test_skforecast_adapter_exposes_series_transformers_by_name_and_code(self) -> None:
        adapter, _, _ = _make_scaled_skforecast_p6(n_days=40)
        transformers = adapter.get_series_transformers()
        assert "product_a" in transformers
        assert "product_b" in transformers
        assert "product_c" in transformers
        # Also keyed by ordinal codes from encoding_mapping_
        for name, code in adapter.forecaster.encoding_mapping_.items():
            assert transformers[code] is transformers[name]

    def test_conditional_shap_unwraps_sklearn_adapter_to_tree_explainer(self) -> None:
        rng = np.random.default_rng(7)
        X = pd.DataFrame(
            {
                "lag_1": rng.normal(size=40),
                "promo": rng.integers(0, 2, size=40).astype(float),
                "level": np.repeat([0, 1], 20),
            }
        )
        y = 2.0 * X["lag_1"] + 3.0 * X["promo"] + rng.normal(0, 0.1, size=40)
        rf = RandomForestRegressor(n_estimators=10, max_depth=4, random_state=7).fit(X, y)
        adapter = SklearnAdapter(rf, X, y, series_col="level")

        explainer = ConditionalSHAP(adapter, X, series_col="level", explainer_type="auto")
        assert explainer._is_batch_capable is True
        assert "tree" in type(explainer._explainer).__name__.lower()

        res = explainer.explain(X.iloc[:10])
        assert res.feature_names == ["lag_1", "promo", "level"]
        np.testing.assert_allclose(
            res.base_values + res.shap_values.sum(axis=1),
            rf.predict(X.iloc[:10]),
            atol=1e-6,
        )

    def test_conditional_shap_and_shapiq_on_7_feature_scaled_skforecast_original_scale(
        self,
    ) -> None:
        adapter, X, _ = _make_scaled_skforecast_p6(n_days=50, seed=13)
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
        X_sub = X.iloc[:18]

        # 1st-order ConditionalSHAP baseline (unwrapped to TreeExplainer, preserves _level_skforecast)
        shap_exp = ConditionalSHAP(adapter, X, output_scale="original")
        assert shap_exp._is_batch_capable is True
        assert "tree" in type(shap_exp._explainer).__name__.lower()

        shap_res = shap_exp.explain(X_sub)
        assert shap_res.feature_names == expected_features
        assert shap_res.scale_space == "original"
        assert shap_res.series_ids is not None
        assert set(shap_res.series_ids.unique()).issubset({"product_a", "product_b", "product_c"})

        # Compute exact original-scale predictions via each series' fitted StandardScaler
        z_preds = adapter.predict(X_sub)
        transformers = adapter.get_series_transformers()
        y_preds_orig = np.array(
            [
                transformers[sid].inverse_transform(np.array([[z]])).ravel()[0]
                for sid, z in zip(shap_res.series_ids, z_preds, strict=True)
            ]
        )
        np.testing.assert_allclose(
            shap_res.base_values + shap_res.shap_values.sum(axis=1),
            y_preds_orig,
            atol=1e-5,
        )

        # 2nd-order ConditionalSHAPIQ in original demand units
        shapiq_exp = ConditionalSHAPIQ(adapter, max_order=2, index="k-SII", output_scale="original")
        shapiq_res = shapiq_exp.explain(X_sub, n_jobs=1)
        assert shapiq_res.metadata["scale_space"] == "original"
        reconstructed = shapiq_res.base_values + shapiq_res.main_effects.sum(axis=1)
        for pair_vals in shapiq_res.interaction_values.values():
            reconstructed = reconstructed + pair_vals
        np.testing.assert_allclose(reconstructed, y_preds_orig, atol=1e-5)
