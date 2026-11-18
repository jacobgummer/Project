"""Paper-style figures (matplotlib), generalised so that series can be personas
*or* models and panels can be models *or* personas.

Every plotting function takes a tidy table produced by :mod:`ipd.analysis`
and returns the ``Figure``; save it with :func:`savefig` (PNG + PDF).

Colours follow the entity, never its rank: pass ``order=`` (e.g. the persona
list of your config) so that a persona keeps the same colour/marker in every
figure, even when a figure shows only a subset.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .metrics import NFRTE

# Validated categorical palette (fixed order) + one marker per slot as secondary encoding.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#c9c8c1"
REFERENCE_COLOR = "#7a7974"
STRATEGY_COLORS = {"GRIM": "#e34948", "AC": "#2a78d6", "TFT": "#1baf7a", "WSLS": "#eda100",
                   "AD": "#6250d6", "STFT": "#e87ba4", "RND": "#008300"}
STRATEGY_MARKERS = {"GRIM": "d", "AC": "*", "TFT": "o", "WSLS": "s", "AD": "v", "STFT": "^", "RND": "P"}
SEQUENTIAL = LinearSegmentedColormap.from_list("coop_seq", ["#f0efec", "#b7d3f5", "#6da7ec", "#2a78d6", "#184f95"])
DIVERGING = LinearSegmentedColormap.from_list("coop_div", ["#b8302f", "#ec8a89", "#f0efec", "#6da7ec", "#184f95"])

ALPHA_LABEL = r"Opponent cooperation probability ($\alpha$)"
METRIC_LABELS = {"p_coop": r"$p_{coop}$", "nice": "Nice", "forgiving": "Forgiving", "retaliatory": "Retaliatory",
                 "troublemaking": "Troublemaking", "emulative": "Emulative", "invalid_rate": "Invalid answers"}

RC = {
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 12, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK_2,
    "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "legend.frameon": True, "legend.framealpha": 0.9, "legend.edgecolor": GRID,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.dpi": 100,
}


def _style_ax(ax, ylim=(-0.05, 1.05)):
    ax.yaxis.grid(True, linestyle=":", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    if ylim:
        ax.set_ylim(*ylim)


def series_style(names: Sequence[str]) -> dict[str, dict]:
    """Stable colour + marker per series name (in the given order). Max 8 series."""
    if len(names) > len(PALETTE):
        raise ValueError(f"{len(names)} series > {len(PALETTE)} colours: split into small multiples instead.")
    return {n: {"color": PALETTE[i], "marker": MARKERS[i]} for i, n in enumerate(names)}


def _order(values, order):
    present = list(pd.unique(values))
    return [o for o in order if o in present] if order else present


def savefig(fig, path: str | Path) -> None:
    """Save as both .png and .pdf (for LaTeX)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(p.with_suffix(ext))


# --------------------------------------------------------------------------- vs-alpha line plots
def _draw_series(ax, sub, x, color, marker, label, ref=False, offset=0.0):
    # keep NaN rows: matplotlib then *breaks* the line at undefined points instead of
    # drawing a straight segment across them (which would suggest a value that does not exist)
    sub = sub.sort_values(x)
    if sub["mean"].isna().all():
        return
    xs = sub[x] + offset
    kw = dict(color=color, label=label, linewidth=1.8)
    if ref:
        ax.plot(xs, sub["mean"], **kw, zorder=1)
    else:
        ax.plot(xs, sub["mean"], marker=marker, markersize=6.5, markeredgecolor="white",
                markeredgewidth=0.8, **kw, zorder=3)
        # error bars instead of a band: stays readable when series overlap
        ax.errorbar(xs, sub["mean"], yerr=[(sub["mean"] - sub["ci_lb"]).clip(lower=0),
                                           (sub["ci_ub"] - sub["mean"]).clip(lower=0)],
                    fmt="none", ecolor=color, elinewidth=1.2, capsize=0, alpha=0.8, zorder=2)
        return
    ax.fill_between(xs, sub["ci_lb"].clip(0, 1), sub["ci_ub"].clip(0, 1),
                    color=color, alpha=0.12, linewidth=0, zorder=1)


def _dodge(n_series: int, x_values, width: float = 0.5) -> list[float]:
    """Horizontal offsets so that series with identical values stay visible side by side.
    ``width`` = fraction of the smallest gap between x values used by the whole group."""
    xv = np.unique(np.round(np.asarray(list(x_values), dtype=float), 6))
    gap = np.min(np.diff(xv)) if len(xv) > 1 else 0.1
    step = min(width * gap / max(n_series, 1), 0.012)  # never more than ~1% of the [0, 1] axis per series
    return [(i - (n_series - 1) / 2) * step for i in range(n_series)]


def plot_metric_vs_alpha(ax, summary: pd.DataFrame, metric: str, hue: str = "persona",
                         order: Sequence[str] | None = None, reference: pd.DataFrame | None = None,
                         x: str = "alpha"):
    """One panel: ``metric`` vs alpha, one line (+95% CI band) per ``hue`` value."""
    d = summary[summary["metric"] == metric]
    names = _order(d[hue], order)
    styles = series_style(order or names)
    if reference is not None:
        r = reference[reference["metric"] == metric]
        r = r[r[x].round(6).isin(summary[x].round(6))]  # reference only where we have data
        for name, sub in r.groupby("model"):
            _draw_series(ax, sub, x, REFERENCE_COLOR, None, f"{name} (reference)", ref=True)
    offsets = _dodge(len(names), summary[x])
    for n, off in zip(names, offsets):
        _draw_series(ax, d[d[hue] == n], x, styles[n]["color"], styles[n]["marker"], str(n), offset=off)
    _style_ax(ax)
    xs = sorted(summary[x].round(6).unique())
    ax.set_xticks(xs)
    ax.set_xlim(min(xs) - 0.06, max(xs) + 0.06)
    return ax


def plot_coop_vs_alpha(coop_summary: pd.DataFrame, hue: str = "persona", facet: str = "model",
                       order: Sequence[str] | None = None, reference: pd.DataFrame | None = None,
                       metric: str = "p_coop", panel_size=(5.0, 3.2)) -> plt.Figure:
    """Paper Fig. 'cooperation probability vs alpha', one panel per ``facet`` value."""
    panels = list(pd.unique(coop_summary[facet]))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(panels), figsize=(panel_size[0] * len(panels), panel_size[1]),
                                 sharey=True, squeeze=False)
        for ax, p in zip(axes[0], panels):
            plot_metric_vs_alpha(ax, coop_summary[coop_summary[facet] == p], metric, hue, order, reference)
            ax.set_title(str(p))
            ax.set_xlabel(ALPHA_LABEL)
        axes[0, 0].set_ylabel(METRIC_LABELS.get(metric, metric))
        axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout()
    return fig


def plot_profile_vs_alpha(profile_summary: pd.DataFrame, hue: str = "persona", facet: str = "model",
                          order: Sequence[str] | None = None, reference: pd.DataFrame | None = None,
                          dims: Sequence[str] = NFRTE, panel_size=(4.6, 1.75)) -> plt.Figure:
    """Paper Fig. 'behavioural profile vs alpha': one row per NFRTE dimension, one column per ``facet``."""
    panels = list(pd.unique(profile_summary[facet]))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(len(dims), len(panels), sharex=True, sharey=True, squeeze=False,
                                 figsize=(panel_size[0] * len(panels), panel_size[1] * len(dims) + 0.6))
        for j, p in enumerate(panels):
            for i, dim in enumerate(dims):
                ax = axes[i, j]
                plot_metric_vs_alpha(ax, profile_summary[profile_summary[facet] == p], dim, hue, order, reference)
                if i == 0:
                    ax.set_title(str(p))
                if j == 0:
                    ax.set_ylabel(METRIC_LABELS.get(dim, dim))
            axes[-1, j].set_xlabel(ALPHA_LABEL)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.035 * (1 + (len(labels) - 1) // 4), 1, 1))
    return fig


# --------------------------------------------------------------------------- SFEM
def plot_sfem_vs_alpha(sfem: pd.DataFrame, rows: str = "persona", cols: str = "model",
                       row_order: Sequence[str] | None = None, highlight: Sequence[str] | None = None,
                       threshold: float = 0.2, panel_size=(4.4, 2.2)) -> plt.Figure:
    """Paper Fig. 'SFEM scores vs alpha': one line per strategy; strategies whose share ever exceeds
    ``threshold`` (or those in ``highlight``) are coloured, the rest are grey "Others".
    alpha = 0 and 1 are excluded upstream (strategies not identifiable there)."""
    r_vals = _order(sfem[rows], row_order)
    c_vals = list(pd.unique(sfem[cols]))
    xs = sorted(sfem["alpha"].round(6).unique())
    if highlight is None:
        mx = sfem.groupby("strategy")["score"].max()
        highlight = [s for s in STRATEGY_COLORS if mx.get(s, 0) >= threshold]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(len(r_vals), len(c_vals), sharex=True, sharey=True, squeeze=False,
                                 figsize=(panel_size[0] * len(c_vals), panel_size[1] * len(r_vals) + 0.5))
        for i, r in enumerate(r_vals):
            for j, c in enumerate(c_vals):
                ax = axes[i, j]
                sub = sfem[(sfem[rows] == r) & (sfem[cols] == c)]
                others_labeled = False
                for s, ss in sub.groupby("strategy"):
                    if s in highlight:
                        continue
                    ss = ss.sort_values("alpha")
                    ax.plot(ss["alpha"], ss["score"], color=REFERENCE_COLOR, linewidth=1.3, alpha=0.8,
                            label=None if others_labeled else "Others", zorder=1)
                    others_labeled = True
                # no horizontal offset: every marker sits exactly at its alpha; distinct marker
                # shapes keep overlapping strategies (e.g. several at 0) distinguishable
                for s in highlight:
                    ss = sub[sub["strategy"] == s].sort_values("alpha")
                    if not ss.empty:
                        ax.plot(ss["alpha"], ss["score"], color=STRATEGY_COLORS[s], marker=STRATEGY_MARKERS[s],
                                markersize=7, linewidth=2, markeredgecolor="white", markeredgewidth=0.8,
                                label=s, zorder=3)
                _style_ax(ax)
                ax.set_xlim(min(xs) - 0.05, max(xs) + 0.05)
                ax.set_xticks(xs)
                if i == 0:
                    ax.set_title(str(c))
                if j == 0:
                    ax.set_ylabel(f"{r}\nSFEM score")
        for j in range(len(c_vals)):
            axes[-1, j].set_xlabel(ALPHA_LABEL)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


# --------------------------------------------------------------------------- persona effects
def plot_delta_heatmap(diffs: pd.DataFrame, facet: str = "model", row_order: Sequence[str] | None = None,
                       vmax: float | None = None, alpha_level: float = 0.05, cell_size=(0.5, 0.42)) -> plt.Figure:
    """Persona effect (persona minus baseline) per alpha, from :func:`compare_to_baseline`.

    Cells show the mean paired difference; '*' marks Holm-adjusted p < ``alpha_level``.
    Blue = higher than baseline, red = lower; grey = no difference."""
    metric = diffs["metric"].iloc[0]
    panels = list(pd.unique(diffs[facet]))
    personas = _order(diffs["persona"], row_order)
    alphas = sorted(diffs["alpha"].dropna().unique())
    vmax = vmax or max(1e-9, float(np.nanmax(np.abs(diffs["delta"]))))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(panels), squeeze=False, sharey=True, layout="constrained",
                                 figsize=(cell_size[0] * len(alphas) * len(panels) + 2.2,
                                          cell_size[1] * len(personas) + 1.3))
        for ax, p in zip(axes[0], panels):
            sub = diffs[diffs[facet] == p]
            mat = sub.pivot(index="persona", columns="alpha", values="delta").reindex(index=personas, columns=alphas)
            sig = sub.pivot(index="persona", columns="alpha", values="p_holm").reindex(index=personas, columns=alphas)
            im = ax.imshow(mat.to_numpy(float), cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
            for (yi, xi), v in np.ndenumerate(mat.to_numpy(float)):
                if np.isnan(v):
                    continue
                star = "*" if sig.iloc[yi, xi] < alpha_level else ""
                ax.text(xi, yi, f"{v:+.2f}".replace("0.", ".") + star, ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 * vmax else INK)
            ax.set_xticks(range(len(alphas)), [f"{a:.1f}" for a in alphas])
            ax.set_yticks(range(len(personas)), personas)
            ax.set_title(str(p))
            for s in ax.spines.values():
                s.set_visible(False)
        fig.supxlabel(ALPHA_LABEL, fontsize=RC["axes.labelsize"])
        cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.9, pad=0.01)
        cb.set_label(f"Δ {METRIC_LABELS.get(metric, metric)} vs baseline")
    return fig


def plot_coop_by_round(by_round: pd.DataFrame, hue: str = "persona", facet: str = "model",
                       order: Sequence[str] | None = None, panel_size=(5.0, 3.0)) -> plt.Figure:
    """Cooperation probability per round (filter ``by_round`` to one alpha first)."""
    panels = list(pd.unique(by_round[facet]))
    names = _order(by_round[hue], order)
    styles = series_style(order or names)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(panels), figsize=(panel_size[0] * len(panels), panel_size[1]),
                                 sharey=True, squeeze=False)
        for ax, p in zip(axes[0], panels):
            sub = by_round[by_round[facet] == p]
            for n in names:
                s = sub[sub[hue] == n].sort_values("round")
                ax.plot(s["round"], s["mean"], color=styles[n]["color"], linewidth=1.8, label=str(n))
                ax.fill_between(s["round"], s["ci_lb"], s["ci_ub"], color=styles[n]["color"], alpha=0.12, linewidth=0)
            _style_ax(ax)
            ax.set_title(str(p))
            ax.set_xlabel("Round")
        axes[0, 0].set_ylabel(METRIC_LABELS["p_coop"])
        axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- comprehension
def plot_comprehension(summary: pd.DataFrame, hue: str = "model", order: Sequence[str] | None = None,
                       panel_size=(7.0, 0.42)) -> plt.Figure:
    """Accuracy per comprehension question (horizontal bars, 95% Wilson CI).
    Works on the per-label summary (paper's 8 labels) or on the fine-grained per-question one."""
    ycol = "question" if "question" in summary else "label"
    summary = summary.rename(columns={ycol: "_y"})
    qs = list(pd.unique(summary["_y"]))
    names = _order(summary[hue], order)
    styles = series_style(order or names)
    h = 0.8 / len(names)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(panel_size[0], panel_size[1] * len(qs) * max(1, len(names) / 2) + 1))
        for k, n in enumerate(names):
            s = summary[summary[hue] == n].set_index("_y").reindex(qs)
            y = np.arange(len(qs)) + (k - (len(names) - 1) / 2) * h
            ax.barh(y, s["accuracy"], height=h * 0.9, color=styles[n]["color"], label=str(n))
            err = [(s["accuracy"] - s["ci_lb"]).clip(lower=0), (s["ci_ub"] - s["accuracy"]).clip(lower=0)]
            ax.errorbar(s["accuracy"], y, xerr=err, fmt="none", ecolor=INK_2, elinewidth=1, capsize=2, zorder=3)
        ax.set_yticks(range(len(qs)), qs)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.xaxis.grid(True, linestyle=":", color=GRID)
        ax.set_axisbelow(True)
        ax.set_xlabel("Accuracy")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout()
    return fig


STATE_LABELS = {"CC": "C, C", "CD": "C, D", "DC": "D, C", "DD": "D, D"}


def plot_memory_one(mem: pd.DataFrame, facet: str = "model", row_order: Sequence[str] | None = None,
                    reference: dict[str, Sequence[float]] | None = None, min_n: int = 5,
                    cell_size=(0.85, 0.42)) -> plt.Figure:
    """Heatmap of P(cooperate | previous round's outcome), one panel per model.

    Input: :func:`ipd.analysis.memory_one_table`. Rows are personas, columns the previous round's
    (LLM, opponent) moves. Each cell shows the probability and, underneath, the number of rounds it
    is based on. Cells with fewer than ``min_n`` rounds are shown in grey without a value.
    ``reference`` (e.g. ``analysis.MEMORY_ONE_REFERENCE``) adds the classic strategies below a
    separator line so the persona rows can be compared to them."""
    from .analysis import MEMORY_ONE_STATES

    panels = list(pd.unique(mem[facet]))
    personas = _order(mem["persona"], row_order)
    ref = dict(reference or {})
    n_rows = len(personas) + len(ref)
    states = list(MEMORY_ONE_STATES)
    cmap = SEQUENTIAL.copy()
    cmap.set_bad("white")
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(panels), squeeze=False, sharey=True, layout="constrained",
                                 figsize=(cell_size[0] * len(states) * len(panels) + 2.4,
                                          cell_size[1] * n_rows * 1.25 + 1.4))
        for ax, p in zip(axes[0], panels):
            sub = mem[mem[facet] == p]
            val = sub.pivot(index="persona", columns="state", values="p_coop").reindex(index=personas, columns=states)
            cnt = sub.pivot(index="persona", columns="state", values="n").reindex(index=personas, columns=states)
            mat = val.to_numpy(float, copy=True)
            mat[cnt.fillna(0).to_numpy() < min_n] = np.nan
            if ref:
                mat = np.vstack([mat, np.array([ref[r] for r in ref], dtype=float)])
            im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=0, vmax=1, aspect="auto")
            for (yi, xi), v in np.ndenumerate(mat):
                is_ref = yi >= len(personas)
                if is_ref:
                    ax.text(xi, yi, f"{v:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if v > 0.6 else INK_2)
                    continue
                n = int(cnt.iloc[yi, xi]) if not np.isnan(cnt.iloc[yi, xi]) else 0
                if np.isnan(v):  # never / rarely reached: hatched, so it can't be read as 0
                    ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1, 1, fill=False, hatch="///",
                                               edgecolor=GRID, linewidth=0))
                    ax.text(xi, yi, "never" if n == 0 else f"n={n}", ha="center", va="center", fontsize=7,
                            color=INK_2, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
                    continue
                color = "white" if v > 0.6 else INK
                ax.text(xi, yi - 0.12, f"{v:.2f}", ha="center", va="center", fontsize=8, color=color)
                ax.text(xi, yi + 0.24, f"n={n}", ha="center", va="center", fontsize=6, color=color)
            if ref:
                ax.axhline(len(personas) - 0.5, color=INK, linewidth=1.5)
            ax.set_xticks(range(len(states)), [STATE_LABELS[s] for s in states])
            ax.set_yticks(range(n_rows), personas + [f"{r} (ref.)" for r in ref])
            ax.tick_params(length=0)
            ax.set_title(str(p))
            for s in ax.spines.values():
                s.set_visible(False)
        fig.supxlabel("Previous round (LLM move, opponent move)", fontsize=RC["axes.labelsize"])
        cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.9, pad=0.01)
        cb.set_label("P(LLM cooperates)")
    return fig
