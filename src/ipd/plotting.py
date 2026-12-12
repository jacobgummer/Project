"""Figures in the style of the paper. Every function takes a table from ``analysis`` and returns
a figure, with one panel per model and one colour per persona (``personas`` fixes the order)."""
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap

from .analysis import MEMORY_ONE_STATES

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
GREY, DARK, LIGHT = "#7a7974", "#52514e", "#c9c8c1"
STRATEGY_STYLE = {"GRIM": ("#e34948", "d"), "AC": ("#2a78d6", "*"), "TFT": ("#1baf7a", "o"), "WSLS": ("#eda100", "s"),
                  "AD": ("#6250d6", "v"), "STFT": ("#e87ba4", "^"), "RND": ("#008300", "P")}
BLUES = LinearSegmentedColormap.from_list("blues", ["#f0efec", "#b7d3f5", "#6da7ec", "#2a78d6", "#184f95"])
RED_BLUE = LinearSegmentedColormap.from_list("red_blue", ["#b8302f", "#ec8a89", "#f0efec", "#6da7ec", "#184f95"])
ALPHA_LABEL = r"Opponent cooperation probability ($\alpha$)"
LABELS = {"p_coop": r"$p_{coop}$", "nice": "Nice", "forgiving": "Forgiving", "retaliatory": "Retaliatory",
          "troublemaking": "Troublemaking", "emulative": "Emulative"}

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.fontsize": 9, "savefig.dpi": 200, "savefig.bbox": "tight"})


def savefig(fig: Figure, path: str | Path) -> None:
    """Save as PNG and PDF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(path.with_suffix(ext))
    plt.close(fig)


def _grid(ax: Axes) -> None:
    """Dotted horizontal grid and y axis from 0 to 1."""
    ax.yaxis.grid(True, linestyle=":", color=LIGHT)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.05, 1.05)


def _line_with_ci(ax: Axes, summary: pd.DataFrame, shift: float, color: str, marker: str, label: str,
                  small: bool = False) -> None:
    """Mean vs alpha (shifted sideways by ``shift``) with the 95% CI as vertical error bars.
    NaN values (undefined metric) break the line. ``small``: thinner line, for the reference."""
    summary = summary.sort_values("alpha")
    x = summary["alpha"] + shift
    ax.plot(x, summary["mean"], color=color, marker=marker, label=label, linewidth=1.3 if small else 1.8,
            markersize=4 if small else 6.5, markeredgecolor="white", zorder=1 if small else 3)
    ax.errorbar(x, summary["mean"], yerr=[summary["mean"] - summary["ci_lb"], summary["ci_ub"] - summary["mean"]],
                fmt="none", ecolor=color, elinewidth=1.2, alpha=0.8, zorder=0 if small else 2)


def plot_vs_alpha(summary: pd.DataFrame, metrics: Sequence[str], personas: Sequence[str],
                  reference: pd.DataFrame | None = None) -> Figure:
    """One row per metric, one column per model; one line per persona.
    ``reference``: summary of ``random_player_games`` (grey line). Series are shifted slightly
    sideways so that overlapping error bars stay visible."""
    models = list(summary["model"].unique())
    alphas = sorted(summary["alpha"].unique())
    fig, axes = plt.subplots(len(metrics), len(models), sharex=True, sharey=True, squeeze=False,
                             figsize=(4.6 * len(models), (3.0 if len(metrics) == 1 else 1.75) * len(metrics) + 1.0))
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
            ax.set_xticks(alphas)
            ax.set_xlim(alphas[0] - 0.06, alphas[-1] + 0.06)
            if i == 0:
                ax.set_title(model)
            if j == 0:
                ax.set_ylabel(LABELS[metric])
    for ax in axes[-1]:
        ax.set_xlabel(ALPHA_LABEL)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.4 / fig.get_figheight(), 1, 1))  # leave room for the legend
    return fig


def plot_sfem(sfem: pd.DataFrame, personas: Sequence[str], threshold: float = 0.2) -> Figure:
    """SFEM scores vs alpha, one row per persona. Strategies that never reach ``threshold`` are grey."""
    models = list(sfem["model"].unique())
    alphas = sorted(sfem["alpha"].unique())
    top = sfem.groupby("strategy")["score"].max()
    shown = [s for s in STRATEGY_STYLE if top.get(s, 0) >= threshold]
    fig, axes = plt.subplots(len(personas), len(models), sharex=True, sharey=True, squeeze=False,
                             figsize=(4.4 * len(models), 2.2 * len(personas) + 0.5))
    for i, persona in enumerate(personas):
        for j, model in enumerate(models):
            ax = axes[i, j]
            d = sfem[(sfem["persona"] == persona) & (sfem["model"] == model)].sort_values("alpha")
            others = [s for s in d["strategy"].unique() if s not in shown]
            for k, s in enumerate(others):
                e = d[d["strategy"] == s]
                ax.plot(e["alpha"], e["score"], color=GREY, linewidth=1.3, label="Others" if k == 0 else None)
            for s in shown:
                e = d[d["strategy"] == s]
                color, marker = STRATEGY_STYLE[s]
                ax.plot(e["alpha"], e["score"], color=color, marker=marker, markersize=7, linewidth=2,
                        markeredgecolor="white", label=s, zorder=3)
            _grid(ax)
            ax.set_xticks(alphas)
            ax.set_xlim(alphas[0] - 0.05, alphas[-1] + 0.05)
            if i == 0:
                ax.set_title(model)
            if j == 0:
                ax.set_ylabel(f"{persona}\nSFEM score")
    for ax in axes[-1]:
        ax.set_xlabel(ALPHA_LABEL)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def plot_delta_heatmap(diffs: pd.DataFrame, personas: Sequence[str]) -> Figure:
    """Persona minus baseline for each alpha (from ``compare_to_baseline``); * = t-test p < 0.05."""
    metric = diffs["metric"].iloc[0]
    models = list(diffs["model"].unique())
    alphas = sorted(diffs["alpha"].unique())
    personas = [p for p in personas if p in set(diffs["persona"])]
    vmax = max(1e-9, diffs["delta"].abs().max())
    fig, axes = plt.subplots(1, len(models), squeeze=False, sharey=True, layout="constrained",
                             figsize=(0.5 * len(alphas) * len(models) + 2.2, 0.42 * len(personas) + 1.3))
    for ax, model in zip(axes[0], models):
        d = diffs[diffs["model"] == model]
        delta = d.pivot(index="persona", columns="alpha", values="delta").loc[personas, alphas]
        significant = d.pivot(index="persona", columns="alpha", values="significant").loc[personas, alphas]
        im = ax.imshow(delta.to_numpy(float), cmap=RED_BLUE, vmin=-vmax, vmax=vmax, aspect="auto")
        for (y, x), v in np.ndenumerate(delta.to_numpy(float)):
            if np.isnan(v):  # metric undefined at this alpha
                continue
            text = f"{v:+.2f}".replace("0.", ".") + ("*" if significant.iloc[y, x] else "")
            ax.text(x, y, text, ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 * vmax else "black")
        ax.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas])
        ax.set_yticks(range(len(personas)), personas)
        ax.set_title(model)
        ax.spines[:].set_visible(False)
    fig.supxlabel(ALPHA_LABEL)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.9, pad=0.01).set_label(f"Δ {LABELS[metric]} vs baseline")
    return fig


def plot_memory_one(memory_one: pd.DataFrame, personas: Sequence[str],
                    reference: dict[str, tuple[int, int, int, int]], min_n: int = 5) -> Figure:
    """P(cooperate | previous round) per persona, with classic strategies below the line for comparison.
    Cells based on fewer than ``min_n`` rounds are hatched (no reliable value)."""
    models = list(memory_one["model"].unique())
    rows = list(personas) + [f"{name} (ref.)" for name in reference]
    cmap = BLUES.copy()
    cmap.set_bad("white")
    fig, axes = plt.subplots(1, len(models), squeeze=False, sharey=True, layout="constrained",
                             figsize=(3.4 * len(models) + 2.4, 0.52 * len(rows) + 1.4))
    for ax, model in zip(axes[0], models):
        d = memory_one[memory_one["model"] == model]
        p = d.pivot(index="persona", columns="state", values="p_coop").loc[personas, MEMORY_ONE_STATES]
        n = d.pivot(index="persona", columns="state", values="n").loc[personas, MEMORY_ONE_STATES]
        values = np.where(n.to_numpy() < min_n, np.nan, p.to_numpy(float))
        values = np.vstack([values, np.array(list(reference.values()), dtype=float)])
        im = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for (y, x), v in np.ndenumerate(values):
            color = "white" if v > 0.6 else "black"
            if y >= len(personas):  # reference strategy
                ax.text(x, y, f"{v:.0f}", ha="center", va="center", fontsize=8, color=color)
            elif np.isnan(v):
                ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, hatch="///", edgecolor=LIGHT, linewidth=0))
                ax.text(x, y, f"n={n.iloc[y, x]}" if n.iloc[y, x] else "never", ha="center", va="center", fontsize=7,
                        color=DARK, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
            else:
                ax.text(x, y - 0.12, f"{v:.2f}", ha="center", va="center", fontsize=8, color=color)
                ax.text(x, y + 0.24, f"n={n.iloc[y, x]}", ha="center", va="center", fontsize=6, color=color)
        ax.axhline(len(personas) - 0.5, color="black", linewidth=1.5)
        ax.set_xticks(range(4), ["C, C", "C, D", "D, C", "D, D"])
        ax.set_yticks(range(len(rows)), rows)
        ax.tick_params(length=0)
        ax.set_title(model)
        ax.spines[:].set_visible(False)
    fig.supxlabel("Previous round (LLM move, opponent move)")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.9, pad=0.01).set_label("P(LLM cooperates)")
    return fig


def plot_coop_by_round(by_round: pd.DataFrame, personas: Sequence[str]) -> Figure:
    """Cooperation probability in each round (filter ``by_round`` to one alpha first); CI as a band."""
    models = list(by_round["model"].unique())
    fig, axes = plt.subplots(1, len(models), sharey=True, squeeze=False, figsize=(5 * len(models), 3))
    for ax, model in zip(axes[0], models):
        for k, persona in enumerate(personas):
            d = by_round[(by_round["model"] == model) & (by_round["persona"] == persona)].sort_values("round")
            ax.plot(d["round"], d["mean"], color=COLORS[k], linewidth=1.8, label=persona)
            ax.fill_between(d["round"], d["ci_lb"], d["ci_ub"], color=COLORS[k], alpha=0.12, linewidth=0)
        _grid(ax)
        ax.set_title(model)
        ax.set_xlabel("Round")
    axes[0, 0].set_ylabel(LABELS["p_coop"])
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    return fig


def plot_comprehension(summary: pd.DataFrame) -> Figure:
    """Accuracy per comprehension question (paper label) and model, with 95% CI."""
    labels = list(summary["label"].unique())
    models = list(summary["model"].unique())
    h = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(labels) * max(1, len(models) / 2) + 1))
    for k, model in enumerate(models):
        d = summary[summary["model"] == model].set_index("label").loc[labels]
        y = np.arange(len(labels)) + (k - (len(models) - 1) / 2) * h
        ax.barh(y, d["accuracy"], height=h * 0.9, color=COLORS[k], label=model)
        ax.errorbar(d["accuracy"], y, xerr=[d["accuracy"] - d["ci_lb"], d["ci_ub"] - d["accuracy"]],
                    fmt="none", ecolor=DARK, elinewidth=1, capsize=2)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.grid(True, linestyle=":", color=LIGHT)
    ax.set_axisbelow(True)
    ax.set_xlabel("Accuracy")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    return fig
