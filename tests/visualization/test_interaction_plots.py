"""Contract and smoke tests for SHAP-IQ interaction visualization functions (spec 008)."""

from __future__ import annotations

import builtins
from typing import Any
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from xeries import (
    InteractionValuesResult,
    plot_interaction_bar,
    plot_interaction_heatmap,
    plot_interaction_network,
    plot_transient_interactions,
)


@pytest.fixture
def sample_interaction_result() -> InteractionValuesResult:
    """Create a deterministic InteractionValuesResult without importing shapiq."""
    rng = np.random.default_rng(42)
    n_days = 20
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    series_ids = pd.Series(["product_a"] * n_days + ["product_b"] * n_days, name="series_id")
    timestamps = pd.DatetimeIndex(list(dates) * 2)
    n = len(timestamps)
    features = ["lag_1", "_level_skforecast", "promo_a", "promo_b", "weekend"]

    pair_level_promo_a = np.concatenate(
        [
            np.where(np.arange(n_days) < 7, 0.35, 0.02),
            np.where(np.arange(n_days) < 7, -0.25, -0.05),
        ]
    )
    pair_promo_weekend = rng.normal(0.1, 0.05, size=n)

    return InteractionValuesResult(
        feature_names=features,
        index="k-SII",
        max_order=2,
        min_order=0,
        base_values=np.full(n, 100.0, dtype=np.float64),
        main_effects=rng.normal(0.0, 0.5, size=(n, len(features))),
        interaction_values={
            (1, 2): pair_level_promo_a,
            (2, 4): pair_promo_weekend,
            (0, 2): rng.normal(0.0, 0.08, size=n),
            (1, 3): rng.normal(-0.1, 0.06, size=n),
        },
        series_ids=series_ids,
        timestamps=timestamps,
        metadata={"explainer_type": "tree"},
    )


class TestInteractionPlots:
    """Contract tests for the 4 pure-matplotlib interaction plots."""

    def test_plot_interaction_heatmap_returns_fig_ax_and_accepts_ax(
        self, sample_interaction_result: InteractionValuesResult
    ) -> None:
        base_copy = sample_interaction_result.base_values.copy()
        fig, ax = plot_interaction_heatmap(sample_interaction_result, series_id="product_a")
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        np.testing.assert_array_equal(sample_interaction_result.base_values, base_copy)
        plt.close(fig)

        fig2, ax2 = plt.subplots()
        out_fig, out_ax = plot_interaction_heatmap(sample_interaction_result, ax=ax2)
        assert out_fig is fig2
        assert out_ax is ax2
        plt.close(fig2)

    def test_plot_interaction_bar_returns_fig_ax_and_accepts_ax(
        self, sample_interaction_result: InteractionValuesResult
    ) -> None:
        fig, ax = plot_interaction_bar(sample_interaction_result, top_n=3, show_std=True)
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        plt.close(fig)

        fig2, ax2 = plt.subplots()
        out_fig, out_ax = plot_interaction_bar(
            sample_interaction_result, agg="mean", show_std=False, ax=ax2
        )
        assert out_fig is fig2
        assert out_ax is ax2
        plt.close(fig2)

    def test_plot_interaction_network_returns_fig_ax_and_accepts_ax(
        self, sample_interaction_result: InteractionValuesResult
    ) -> None:
        fig, ax = plot_interaction_network(sample_interaction_result, top_n=4)
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        plt.close(fig)

        fig2, ax2 = plt.subplots()
        out_fig, out_ax = plot_interaction_network(
            sample_interaction_result, series_id="product_a", ax=ax2
        )
        assert out_fig is fig2
        assert out_ax is ax2
        plt.close(fig2)

    def test_plot_transient_interactions_returns_fig_ax_and_highlight_mask(
        self, sample_interaction_result: InteractionValuesResult
    ) -> None:
        highlight = np.zeros(len(sample_interaction_result.base_values), dtype=bool)
        highlight[:7] = True

        fig, ax = plot_transient_interactions(
            sample_interaction_result,
            pairs=[("_level_skforecast", "promo_a"), ("promo_a", "weekend")],
            series_id="product_a",
            window=3,
            highlight_mask=highlight,
        )
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        plt.close(fig)

        fig2, ax2 = plt.subplots()
        out_fig, out_ax = plot_transient_interactions(
            sample_interaction_result, top_n=2, series_id="product_b", ax=ax2
        )
        assert out_fig is fig2
        assert out_ax is ax2
        plt.close(fig2)

    def test_all_plots_work_without_shapiq_installed(
        self, sample_interaction_result: InteractionValuesResult
    ) -> None:
        real_import = builtins.__import__

        def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "shapiq" or name.startswith("shapiq."):
                raise ImportError("shapiq is not installed")
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=blocked_import):
            f1, _ = plot_interaction_heatmap(sample_interaction_result)
            f2, _ = plot_interaction_bar(sample_interaction_result)
            f3, _ = plot_interaction_network(sample_interaction_result)
            f4, _ = plot_transient_interactions(sample_interaction_result, series_id="product_a")
            for f in (f1, f2, f3, f4):
                plt.close(f)
