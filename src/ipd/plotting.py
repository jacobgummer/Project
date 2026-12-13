"""Figures in the style of the paper. Every function takes a table from ``analysis`` and returns
a figure, with one panel per model and one colour per persona (``personas`` fixes the order).
Figures are drawn at their printed size (one column of a two-column page), so the font sizes
below are the sizes in the report when the image is included with ``width: 100%``."""
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
GREY, DARK, LIGHT = "#7a7974", "#52514e", "#c9c8c1"
STRATEGY_STYLE = {"GRIM": ("#e34948", "d"), "AC": ("#2a78d6", "*"), "TFT": ("#1baf7a", "o"), "WSLS": ("#eda100", "s"),
                  "AD": ("#6250d6", "v"), "STFT": ("#e87ba4", "^"), "RND": ("#008300", "P")}
ALPHA_LABEL = r"Opponent cooperation probability ($\alpha$)"
LABELS = {"p_coop": r"$p_{coop}$", "nice": "Nice", "forgiving": "Forgiving", "retaliatory": "Retaliatory",
          "troublemaking": "Troublemaking", "emulative": "Emulative"}

COLUMN_WIDTH = 3.2  # inches: one column of an A4 page with 2 cm margins and two columns

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.constrained_layout.use": True, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def savefig(fig: Figure, path: str | Path) -> None:
    """Save as PNG and PDF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(path.with_suffix(ext))
    plt.close(fig)


def _grid(ax: Axes) -> None:
    """Dotted horizontal grid and y axis from 0 to 1."""
    ax.yaxis.grid(True, linestyle=":", color=LIGHT, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])


def _alpha_axis(ax: Axes, alphas: Sequence[float]) -> None:
    """x ticks at the alphas, labelled 0, 0.25, ... ."""
    ax.set_xticks(alphas, [f"{a:g}" for a in alphas])
    ax.set_xlim(alphas[0] - 0.06, alphas[-1] + 0.06)


def _legend_on_top(fig: Figure, ax: Axes, ncol: int) -> None:
    """Shared legend above the subplots, taking the entries from ``ax``."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=ncol, fontsize=8.5, markerscale=1.3,
               handlelength=1.8, handletextpad=0.5, columnspacing=1.2, frameon=False)


def _line_with_ci(ax: Axes, summary: pd.DataFrame, shift: float, color: str, marker: str, label: str,
                  small: bool = False) -> None:
    """Mean vs alpha (shifted sideways by ``shift``) with the 95% CI as vertical error bars.
    NaN values (undefined metric) break the line. ``small``: thinner line, for the reference."""
    summary = summary.sort_values("alpha")
    x = summary["alpha"] + shift
    ax.plot(x, summary["mean"], color=color, marker=marker, label=label, linewidth=0.9 if small else 1.2,
            markersize=2.5 if small else 3.8, markeredgecolor="white", markeredgewidth=0.4, zorder=1 if small else 3)
    ax.errorbar(x, summary["mean"], yerr=[summary["mean"] - summary["ci_lb"], summary["ci_ub"] - summary["mean"]],
                fmt="none", ecolor=color, elinewidth=0.8, alpha=0.8, zorder=0 if small else 2)


def plot_vs_alpha(summary: pd.DataFrame, metrics: Sequence[str], personas: Sequence[str],
                  reference: pd.DataFrame | None = None) -> Figure:
    """One row per metric, one column per model; one line per persona.
    ``reference``: summary of ``random_player_games`` (grey line). Series are shifted slightly
    sideways so that overlapping error bars stay visible."""
    models = list(summary["model"].unique())
    alphas = sorted(summary["alpha"].unique())
    height = 2.2 if len(metrics) == 1 else 1.0 * len(metrics) + 0.9
    fig, axes = plt.subplots(len(metrics), len(models), sharex=True, sharey=True, squeeze=False,
                             figsize=(COLUMN_WIDTH, height))
    series = (["RND (reference)"] if reference is not None else []) + list(personas)
    shift = {name: 0.012 * (i - (len(series) - 1) / 2) for i, name in enumerate(series)}
    for i, metric in enumerate(metrics):
        for j, model in enumerate(models):
            ax = axes[i, j]
            if reference is not None:
                ref = reference[reference["metric"] == metric]
                _line_with_ci(ax, ref, shift["RND (reference)"], GREY, "o", "RND (reference)", small=True)
            for k, persona in enumerate(personas):
                rows = summary[(summary["model"] == model) & (summary["persona"] == persona) & (summary["metric"] == metric)]
                _line_with_ci(ax, rows, shift[persona], COLORS[k], MARKERS[k], persona)
            _grid(ax)
            _alpha_axis(ax, alphas)
            if i == 0:
                ax.set_title(model)
            if j == 0:
                ax.set_ylabel(LABELS[metric])
    fig.supxlabel(ALPHA_LABEL, fontsize=8)
    _legend_on_top(fig, axes[0, 0], ncol=3)
    return fig


def plot_sfem(sfem: pd.DataFrame, personas: Sequence[str], threshold: float = 0.2) -> Figure:
    """SFEM scores vs alpha, one row per persona. Strategies that never reach ``threshold`` are grey."""
    models = list(sfem["model"].unique())
    alphas = sorted(sfem["alpha"].unique())
    top = sfem.groupby("strategy")["score"].max()
    shown = [s for s in STRATEGY_STYLE if top.get(s, 0) >= threshold]
    fig, axes = plt.subplots(len(personas), len(models), sharex=True, sharey=True, squeeze=False,
                             figsize=(COLUMN_WIDTH, 0.95 * len(personas) + 0.9))
    for i, persona in enumerate(personas):
        for j, model in enumerate(models):
            ax = axes[i, j]
            d = sfem[(sfem["persona"] == persona) & (sfem["model"] == model)].sort_values("alpha")
            others = [s for s in d["strategy"].unique() if s not in shown]
            for k, s in enumerate(others):
                e = d[d["strategy"] == s]
                ax.plot(e["alpha"], e["score"], color=GREY, linewidth=0.9, label="Others" if k == 0 else None)
            for s in shown:
                e = d[d["strategy"] == s]
                color, marker = STRATEGY_STYLE[s]
                ax.plot(e["alpha"], e["score"], color=color, marker=marker, markersize=6.5 if marker == "*" else 4.5, linewidth=1.3,
                        markeredgecolor="white", markeredgewidth=0.4, label=s, zorder=3)
            _grid(ax)
            _alpha_axis(ax, alphas)
            if i == 0:
                ax.set_title(model)
            if j == 0:
                ax.set_ylabel(persona)
    fig.supxlabel(ALPHA_LABEL, fontsize=8)
    fig.supylabel("SFEM score", fontsize=8)
    _legend_on_top(fig, axes[0, 0], ncol=len(shown) + 1)
    return fig


def plot_comprehension(summary: pd.DataFrame) -> Figure:
    """Accuracy per comprehension question (paper label) and model, with 95% CI."""
    labels = list(summary["label"].unique())
    models = list(summary["model"].unique())
    h = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 0.25 * len(labels) * max(1, len(models) / 2) + 0.8))
    for k, model in enumerate(models):
        d = summary[summary["model"] == model].set_index("label").loc[labels]
        y = np.arange(len(labels)) + (k - (len(models) - 1) / 2) * h
        ax.barh(y, d["accuracy"], height=h * 0.9, color=COLORS[k], label=model)
        ax.errorbar(d["accuracy"], y, xerr=[d["accuracy"] - d["ci_lb"], d["ci_ub"] - d["accuracy"]],
                    fmt="none", ecolor=DARK, elinewidth=0.7, capsize=1.5, capthick=0.7)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.grid(True, linestyle=":", color=LIGHT, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Accuracy")
    _legend_on_top(fig, ax, ncol=len(models))
    return fig
