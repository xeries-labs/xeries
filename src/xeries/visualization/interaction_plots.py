"""Pure-matplotlib visualization helpers for SHAP-IQ interaction values."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    from xeries.core.types import InteractionValuesResult


def plot_interaction_heatmap(
    result: InteractionValuesResult,
    *,
    agg: Literal["mean", "mean_abs", "median", "std"] = "mean",
    series_id: Any | None = None,
    top_n: int | None = 15,
    include_main_effects: bool = True,
    ax: Axes | None = None,
    figsize: tuple[int, int] = (10, 8),
    cmap: str = "RdBu_r",
    annot: bool = True,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot a symmetric heatmap of pairwise Shapley interaction values.

    Uses a 0-centered diverging colormap when ``agg`` is signed (``"mean"`` or
    ``"median"``) so positive synergies and negative cannibalizations are
    visually distinct.

    Args:
        result: :class:`~xeries.core.types.InteractionValuesResult` to plot.
        agg: Aggregation statistic across samples.
        series_id: Optional series identifier filter.
        top_n: Maximum number of features to display (ranked by total interaction
            magnitude). ``None`` displays all features.
        include_main_effects: Whether to display order-1 main effects on the diagonal.
        ax: Optional existing matplotlib Axes to draw on.
        figsize: Figure size used when ``ax`` is None.
        cmap: Matplotlib colormap name.
        annot: Whether to annotate cells with numeric values.
        title: Optional custom plot title.

    Returns:
        Tuple of ``(Figure, Axes)``.
    """
    mat = result.pairwise_matrix(
        agg=agg,
        series_id=series_id,
        include_main_effects=include_main_effects,
    )

    if top_n is not None and len(mat) > top_n:
        scores = mat.abs().sum(axis=1).sort_values(ascending=False)
        selected = list(scores.head(top_n).index)
        mat = mat.loc[selected, selected]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()  # type: ignore[assignment]

    values = mat.to_numpy(dtype=np.float64)
    if agg in ("mean", "median"):
        vmax = float(np.max(np.abs(values))) if values.size > 0 else 1.0
        vmax = vmax if vmax > 0.0 else 1.0
        vmin = -vmax
    else:
        vmin = 0.0
        vmax = float(np.max(values)) if values.size > 0 else 1.0
        vmax = vmax if vmax > 0.0 else 1.0

    im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = list(mat.index)
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    if annot:
        span = max(vmax - vmin, 1e-12)
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                val = values[i, j]
                norm_dist = abs(val - (vmin + vmax) / 2.0) / (span / 2.0)
                text_color = "white" if norm_dist > 0.6 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=8)

    default_title = f"Pairwise {result.index} Interactions ({agg})"
    if series_id is not None:
        default_title = f"{default_title} — {series_id}"
    ax.set_title(title or default_title)
    return fig, ax


def plot_interaction_bar(
    result: InteractionValuesResult,
    *,
    order: int | None = 2,
    top_n: int = 15,
    agg: Literal["mean_abs", "mean", "max_abs"] = "mean_abs",
    series_id: Any | None = None,
    show_std: bool = True,
    ax: Axes | None = None,
    figsize: tuple[int, int] = (10, 6),
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot a ranked horizontal bar chart of top Shapley interactions.

    Args:
        result: :class:`~xeries.core.types.InteractionValuesResult` to plot.
        order: Interaction order to plot (default ``2`` for pairwise).
        top_n: Maximum number of bars.
        agg: Statistic to plot (``"mean_abs"``, ``"mean"``, or ``"max_abs"``).
        series_id: Optional series identifier filter.
        show_std: Whether to draw standard deviation error bars.
        ax: Optional existing matplotlib Axes.
        figsize: Figure size when ``ax`` is None.
        title: Optional custom plot title.

    Returns:
        Tuple of ``(Figure, Axes)``.
    """
    top_df = result.top_interactions(k=top_n, order=order, agg=agg, series_id=series_id)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()  # type: ignore[assignment]

    if top_df.empty:
        ax.set_title(title or f"Top {result.index} Interactions (empty)")
        return fig, ax

    plot_df = top_df.iloc[::-1].reset_index(drop=True)
    labels = [" x ".join(t) for t in plot_df["features"]]
    metric_col = "mean" if agg == "mean" else "mean_abs"
    values = plot_df[metric_col].to_numpy(dtype=np.float64)
    y_pos = np.arange(len(labels))

    colors = ["#d62728" if v < 0 else "#1f77b4" for v in values]
    xerr = plot_df["std"].to_numpy(dtype=np.float64) if show_std else None

    ax.barh(y_pos, values, xerr=xerr, color=colors, alpha=0.85, capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.axvline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel(f"{result.index} ({metric_col})")

    default_title = f"Top {len(labels)} {result.index} Interactions"
    if series_id is not None:
        default_title = f"{default_title} — {series_id}"
    ax.set_title(title or default_title)
    return fig, ax


def plot_interaction_network(
    result: InteractionValuesResult,
    *,
    top_n: int = 15,
    series_id: Any | None = None,
    threshold: float = 0.0,
    ax: Axes | None = None,
    figsize: tuple[int, int] = (8, 8),
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot a pure-matplotlib circular feature-interaction network graph.

    Node sizes reflect mean ``|main_effect|``; edge widths reflect mean
    ``|interaction|`` and edge colors encode sign (blue positive, red negative).
    Requires no ``networkx`` or ``shapiq`` dependency.

    Args:
        result: :class:`~xeries.core.types.InteractionValuesResult` to plot.
        top_n: Maximum number of pairwise edges to display.
        series_id: Optional series identifier filter.
        threshold: Minimum ``mean_abs`` interaction magnitude required to draw an edge.
        ax: Optional existing matplotlib Axes.
        figsize: Figure size when ``ax`` is None.
        title: Optional custom plot title.

    Returns:
        Tuple of ``(Figure, Axes)``.
    """
    top_df = result.top_interactions(k=top_n, order=2, agg="mean_abs", series_id=series_id)
    top_df = top_df[top_df["mean_abs"] >= threshold].reset_index(drop=True)

    main_mat = result.pairwise_matrix(
        agg="mean_abs",
        series_id=series_id,
        include_main_effects=True,
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()  # type: ignore[assignment]

    nodes = list(result.feature_names)
    n_nodes = len(nodes)
    angles = np.linspace(0.0, 2.0 * np.pi, n_nodes, endpoint=False)
    coords = {
        name: (float(np.cos(a)), float(np.sin(a))) for name, a in zip(nodes, angles, strict=True)
    }

    max_edge = float(top_df["mean_abs"].max()) if not top_df.empty else 1.0
    max_edge = max_edge if max_edge > 0.0 else 1.0

    for _, row in top_df.iterrows():
        f1, f2 = row["features"]
        x1, y1 = coords[f1]
        x2, y2 = coords[f2]
        width = 0.8 + 4.5 * (float(row["mean_abs"]) / max_edge)
        color = "#1f77b4" if float(row["mean"]) >= 0.0 else "#d62728"
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=width, alpha=0.75, zorder=1)

    diag_vals = np.array([float(main_mat.loc[n, n]) for n in nodes], dtype=np.float64)
    max_node = float(np.max(diag_vals)) if diag_vals.size > 0 else 1.0
    max_node = max_node if max_node > 0.0 else 1.0
    sizes = 200.0 + 700.0 * (diag_vals / max_node)

    xs = [coords[n][0] for n in nodes]
    ys = [coords[n][1] for n in nodes]
    ax.scatter(xs, ys, s=sizes, color="#2b5c8f", edgecolors="white", linewidths=1.5, zorder=2)

    for name in nodes:
        x, y = coords[name]
        ax.text(x * 1.18, y * 1.18, name, ha="center", va="center", fontsize=9, fontweight="bold")

    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")

    default_title = f"{result.index} Interaction Network"
    if series_id is not None:
        default_title = f"{default_title} — {series_id}"
    ax.set_title(title or default_title)
    return fig, ax


def plot_transient_interactions(
    result: InteractionValuesResult,
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    top_n: int = 5,
    series_id: Any | None = None,
    window: int | None = None,
    highlight_mask: pd.Series | NDArray[np.bool_] | None = None,
    ax: Axes | None = None,
    figsize: tuple[int, int] = (12, 5),
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot day-level local interaction trajectories over time.

    Designed for transient interaction analysis (e.g. promo-onset vs. lagged
    decay trajectories), with optional rolling smoothing and shaded event windows.

    Args:
        result: :class:`~xeries.core.types.InteractionValuesResult` to plot.
        pairs: Optional explicit list of feature name pairs to plot. Defaults to
            the top ``top_n`` pairs by ``mean_abs``.
        top_n: Number of top pairs plotted when ``pairs`` is None.
        series_id: Optional series identifier filter.
        window: Optional rolling-mean window size overlaid as a smoothed curve.
        highlight_mask: Optional boolean mask of length ``result.n_samples`` (or
            length matching the selected ``series_id`` rows) whose True intervals
            are shaded on the timeline.
        ax: Optional existing matplotlib Axes.
        figsize: Figure size when ``ax`` is None.
        title: Optional custom plot title.

    Returns:
        Tuple of ``(Figure, Axes)``.
    """
    if pairs is None:
        top_df = result.top_interactions(k=top_n, order=2, agg="mean_abs", series_id=series_id)
        selected_pairs: list[tuple[str, ...]] = [tuple(p) for p in top_df["features"]]
    else:
        selected_pairs = [tuple(p) for p in pairs]

    local_df = result.local_interactions(pairs=selected_pairs, series_id=series_id)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()  # type: ignore[assignment]

    for pair in selected_pairs:
        label = " x ".join(pair)
        sub = local_df[local_df["features"] == label]
        x_vals = sub["timestamp"].to_numpy()
        y_vals = sub["value"].to_numpy(dtype=np.float64)

        if window is not None and window > 1 and len(y_vals) >= window:
            (line,) = ax.plot(x_vals, y_vals, alpha=0.35, linewidth=1.0)
            rolled = pd.Series(y_vals).rolling(window=window, min_periods=1).mean().to_numpy()
            ax.plot(
                x_vals,
                rolled,
                color=line.get_color(),
                linewidth=2.0,
                label=f"{label} (roll {window})",
            )
        else:
            ax.plot(x_vals, y_vals, linewidth=1.6, label=label)

    if highlight_mask is not None and not local_df.empty:
        mask_arr = np.asarray(highlight_mask, dtype=bool).reshape(-1)
        if (
            series_id is not None
            and result.series_ids is not None
            and len(mask_arr) == result.n_samples
        ):
            s_mask = (result.series_ids == series_id).to_numpy(dtype=bool)
            mask_arr = mask_arr[s_mask]

        first_label = " x ".join(selected_pairs[0])
        x_ref = local_df[local_df["features"] == first_label]["timestamp"].to_numpy()
        if len(mask_arr) == len(x_ref):
            in_span = False
            start_idx = 0
            for idx, active in enumerate(mask_arr):
                if active and not in_span:
                    start_idx = idx
                    in_span = True
                elif not active and in_span:
                    ax.axvspan(
                        x_ref[start_idx], x_ref[idx - 1], color="#ffdd99", alpha=0.35, zorder=0
                    )
                    in_span = False
            if in_span:
                ax.axvspan(x_ref[start_idx], x_ref[-1], color="#ffdd99", alpha=0.35, zorder=0)

    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Local {result.index} Interaction")
    if selected_pairs:
        ax.legend(loc="best", fontsize=8)

    default_title = f"Transient {result.index} Interactions"
    if series_id is not None:
        default_title = f"{default_title} — {series_id}"
    ax.set_title(title or default_title)
    return fig, ax
