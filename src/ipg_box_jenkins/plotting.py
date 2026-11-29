"""Figures in the shared article style."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ipg_box_jenkins.config import SERIES_TITLES

STYLE_PATH = Path(__file__).with_name("article.mplstyle")  # shared Medium article style
MONTH_LABELS = tuple("JFMAMJJASOND")
ZERO_LINE_COLOR = "0.5"
ZERO_LINE_WIDTH = 0.8  # points
# One look per plotted line: color (gray level), line style, marker.
LINE_LOOKS = (
    ("black", "-", "o"),
    ("0.35", "--", "s"),
    ("0.35", "-.", "^"),
    ("0.55", ":", "D"),
    ("0.55", "-", "x"),
    ("0.75", "--", "v"),
)
BAR_COLORS = ("black", "0.3", "0.45", "0.6", "0.75", "0.88")  # gray level per bar
LEGEND_ANCHOR = (1, 0.5)  # axes fraction: outside the right edge, centered
PANEL_FIGSIZE = (11, 4)  # inches, two panels side by side
BAR_LABEL_ROTATION_DEG = 25
BAR_LABEL_FONT_SIZE = 9  # points


def apply_style() -> None:
    """Load the shared article style."""
    plt.style.use(STYLE_PATH)


def save_figure(fig: Figure, path: Path, show: bool) -> Path:
    """Save a figure, then optionally show it, then close it.

    Args:
        fig: Figure to save.
        path: Output PNG path; parent directories are created.
        show: Display the figure after saving.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, metadata={"Software": None})  # no version stamp: reruns are byte-identical
    if show:
        plt.show()
    plt.close(fig)
    return path


def draw_zero_line(ax: Axes) -> None:
    """Draw a thin horizontal line at zero.

    Args:
        ax: Axes to draw on.
    """
    ax.axhline(0, color=ZERO_LINE_COLOR, linewidth=ZERO_LINE_WIDTH, linestyle="-")


def plot_mae_by_horizon(
    summary: pd.DataFrame, short: str, labels: Mapping[str, str], path: Path, show: bool
) -> Path:
    """Plot mean absolute error against horizon for one series.

    Args:
        summary: Output of ``benchmark.summarize_mae``.
        short: Series label (``SA`` or ``NSA``).
        labels: Legend label per model name, in plotting order.
        path: Output PNG path.
        show: Display the figure after saving.

    Returns:
        The path written.
    """
    fig, ax = plt.subplots()
    subset = summary[summary["series_short"] == short]
    for (model, label), (color, style, marker) in zip(labels.items(), LINE_LOOKS, strict=False):
        scores = subset[subset["model"] == model].sort_values("horizon")
        ax.plot(
            scores["horizon"],
            scores["MAE"],
            color=color,
            linestyle=style,
            marker=marker,
            label=label,
        )
    ax.set_xticks(sorted(subset["horizon"].unique()))
    ax.set_xlabel("Horizon (months)")
    ax.set_ylabel("MAE (index points)")
    ax.set_title(f"{SERIES_TITLES[short]}: MAE by horizon, monthly origins")
    ax.legend(loc="center left", bbox_to_anchor=LEGEND_ANCHOR)
    return save_figure(fig, path, show)


def plot_mae_bars(
    summary: pd.DataFrame, horizon: int, labels: Mapping[str, str], path: Path, show: bool
) -> Path:
    """Plot one bar per model at one horizon, one panel per series.

    Args:
        summary: Output of ``benchmark.summarize_mae``.
        horizon: Horizon (months ahead).
        labels: Bar label per model name, in plotting order.
        path: Output PNG path.
        show: Display the figure after saving.

    Returns:
        The path written.
    """
    fig, axes = plt.subplots(1, len(SERIES_TITLES), figsize=PANEL_FIGSIZE)
    for ax, short in zip(axes, SERIES_TITLES, strict=True):
        chosen = summary[(summary["series_short"] == short) & (summary["horizon"] == horizon)]
        values = chosen.set_index("model")["MAE"].loc[list(labels)]
        draw_bars(ax, list(labels.values()), values.tolist())
        ax.set_title(f"{SERIES_TITLES[short]}")
        ax.set_ylabel(f"{horizon}-month MAE (index points)")
    return save_figure(fig, path, show)


def draw_bars(ax: Axes, names: Sequence[str], values: Sequence[float]) -> None:
    """Draw labelled gray bars.

    Args:
        ax: Axes to draw on.
        names: Bar labels.
        values: Bar heights.
    """
    ax.bar(names, values, color=BAR_COLORS[: len(names)])
    ax.tick_params(axis="x", labelrotation=BAR_LABEL_ROTATION_DEG, labelsize=BAR_LABEL_FONT_SIZE)
