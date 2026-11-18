"""From raw game logs to tidy tables.

Typical use (see ``notebooks/2_persona_analysis.ipynb``)::

    games = load_games("results/main")          # one row per game
    games = add_game_metrics(games)             # p_coop + NFRTE per game
    coop  = summarize(games, ["p_coop"])        # mean + 95% CI per model/persona/alpha
    prof  = summarize(games, NFRTE)
    sfem  = sfem_table(games)
    diffs = compare_to_baseline(games, "p_coop")  # paired tests vs. the no-persona baseline
    mem1  = memory_one_table(games)             # P(C | previous round's outcome)

All tables are "long" DataFrames, easy to save to CSV and to plot.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .experiment import game_seed, play_game
from .game import DEFAULT_PAYOFFS, GameHistory, Move
from .llm import Decision
from .metrics import behavioral_profile, bootstrap_ci, holm, mean_ci, sfem_game, sfem_pooled
from .strategies import SFEM_STRATEGIES, Strategy, make_strategy

DEFAULT_BY = ("model", "persona", "alpha")


# --------------------------------------------------------------------------- loading
def load_games(*run_dirs: str | Path, drop_raw: bool = True) -> pd.DataFrame:
    """Read every ``*.jsonl`` under the given run directories."""
    rows = []
    for rd in run_dirs:
        for path in sorted(Path(rd).rglob("*.jsonl")):
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if drop_raw:
                    r.pop("raw", None)
                r["run"] = Path(rd).name
                rows.append(r)
    if not rows:
        raise FileNotFoundError(f"No game logs found in {run_dirs}")
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["run", "model", "persona", "opponent", "game_idx"], keep="first")
    lengths = df.groupby("run")["llm_moves"].apply(lambda s: sorted(s.str.len().unique()))
    for run, ls in lengths.items():
        if len(ls) > 1:
            import warnings
            warnings.warn(f"Run {run!r} mixes games of different lengths {ls}: metrics are not comparable. "
                          f"Filter with games[games.llm_moves.str.len() == N] or re-run in a fresh directory.")
    return df.reset_index(drop=True)


def add_game_metrics(games: pd.DataFrame) -> pd.DataFrame:
    """Add per-game cooperation rate, opponent's realised cooperation rate, invalid rate and NFRTE."""
    g = games.copy()
    g["n_rounds"] = g["llm_moves"].str.len()
    g["p_coop"] = g["llm_moves"].str.count("C") / g["n_rounds"]
    g["opp_coop"] = g["opp_moves"].str.count("C") / g["n_rounds"]
    if "n_invalid" in g:
        g["invalid_rate"] = g["n_invalid"] / g["n_rounds"]
    prof = pd.DataFrame([behavioral_profile(a, b) for a, b in zip(g["llm_moves"], g["opp_moves"])], index=g.index)
    return pd.concat([g, prof], axis=1)


# --------------------------------------------------------------------------- summaries
def summarize(games: pd.DataFrame, metrics: Iterable[str], by: Sequence[str] = DEFAULT_BY) -> pd.DataFrame:
    """Mean and 95% CI (normal approx., as in the paper) of per-game metrics."""
    rows = []
    for keys, sub in games.groupby(list(by), dropna=False, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for m in metrics:
            mean, lo, hi, n = mean_ci(sub[m])
            rows.append({**dict(zip(by, keys)), "metric": m, "mean": mean, "ci_lb": lo, "ci_ub": hi, "n": n})
    return pd.DataFrame(rows)


def validity_table(games: pd.DataFrame, by: Sequence[str] = ("model", "persona")) -> pd.DataFrame:
    """How often the model's answer could not be parsed (and was replaced by a random move)."""
    g = games.assign(rounds=games["llm_moves"].str.len())
    t = g.groupby(list(by)).agg(games=("game_idx", "size"), invalid=("n_invalid", "sum"),
                                rounds=("rounds", "sum"), attempts=("n_attempts", "sum"))
    t["invalid_rate"] = t["invalid"] / t["rounds"]
    t["retries_per_round"] = t["attempts"] / t["rounds"] - 1
    return t.reset_index()


def coop_by_round(games: pd.DataFrame, by: Sequence[str] = DEFAULT_BY) -> pd.DataFrame:
    """Cooperation probability as a function of the round number (temporal dynamics)."""
    rows = []
    for keys, sub in games.groupby(list(by), dropna=False, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        mat = np.array([[c == "C" for c in s] for s in sub["llm_moves"]], dtype=float)
        for t in range(mat.shape[1]):
            mean, lo, hi, n = mean_ci(mat[:, t])
            rows.append({**dict(zip(by, keys)), "round": t + 1, "mean": mean, "ci_lb": lo, "ci_ub": hi, "n": n})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- SFEM
def sfem_table(games: pd.DataFrame, by: Sequence[str] = DEFAULT_BY, method: str = "exact",
               strategies: Sequence[str] = tuple(SFEM_STRATEGIES), exclude_alphas=(0.0, 1.0),
               seed: int = 0) -> pd.DataFrame:
    """Average SFEM shares per condition (long format: ..., strategy, score).

    ``method``: "exact" -> per-game SFEM averaged over games (the paper's quantity);
    "pooled" -> one fit per condition, as in Romero & Rosokha (adds a ``beta`` column).
    By default alpha = 0 and 1 are excluded (as in the paper): there, several strategies
    prescribe identical play and are not identifiable.
    """
    if method not in ("exact", "pooled"):
        raise ValueError(f"Unknown SFEM method {method!r}")
    rng = np.random.default_rng(seed)
    g = games
    if exclude_alphas and "alpha" in g:
        g = g[~g["alpha"].round(6).isin([round(a, 6) for a in exclude_alphas])]
    rows = []
    for keys, sub in g.groupby(list(by), dropna=False, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        strats = {s: SFEM_STRATEGIES[s]() for s in strategies}
        pairs = list(zip(sub["llm_moves"], sub["opp_moves"]))
        if method == "pooled":
            shares, beta = sfem_pooled(pairs, strats, rng=rng)
            extra = {"beta": beta}
        else:
            per_game = [sfem_game(a, b, strats, rng=rng) for a, b in pairs]
            shares = {s: float(np.mean([d[s] for d in per_game])) for s in strats}
            extra = {}
        for s, v in shares.items():
            rows.append({**dict(zip(by, keys)), "strategy": s, "score": v, "n": len(pairs), **extra})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- persona effects
MEMORY_ONE_STATES = ("CC", "CD", "DC", "DD")
"""Previous-round outcomes as (LLM move, opponent move)."""

# P(C | previous outcome) of classic strategies, for reading the memory-one table.
MEMORY_ONE_REFERENCE = {
    "AC":   (1, 1, 1, 1),
    "TFT":  (1, 0, 1, 0),
    "GRIM": (1, 0, 0, 0),
    "WSLS": (1, 0, 0, 1),
    "AD":   (0, 0, 0, 0),
}


def memory_one_table(games: pd.DataFrame, by: Sequence[str] = ("model", "persona")) -> pd.DataFrame:
    """Probability that the LLM cooperates given the previous round's outcome.

    Pools every round t >= 2 of every game in each group. ``state`` is (LLM move, opponent move)
    in round t-1, e.g. "DC" = the LLM defected while the opponent cooperated. This is the
    memory-one "fingerprint" of the behaviour: TFT = (1, 0, 1, 0), GRIM = (1, 0, 0, 0), etc.
    (see MEMORY_ONE_REFERENCE). Columns: ``p_coop``, ``n`` (number of rounds in that state) and a
    95% Wilson CI. ``p_coop`` is NaN when the state never occurred. Note that GRIM has a
    state-dependent rule (never cooperates again after a defection), so it only looks like
    (1, 0, 0, 0) once it has been triggered.
    """
    from .comprehension import wilson

    rows = []
    for key, sub in games.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        k = dict.fromkeys(MEMORY_ONE_STATES, 0)
        n = dict.fromkeys(MEMORY_ONE_STATES, 0)
        for own, opp in zip(sub["llm_moves"], sub["opp_moves"]):
            for t in range(1, len(own)):
                state = own[t - 1] + opp[t - 1]
                n[state] += 1
                k[state] += own[t] == "C"
        for state in MEMORY_ONE_STATES:
            lo, hi = wilson(k[state], n[state])
            rows.append({**dict(zip(by, key)), "state": state,
                         "p_coop": k[state] / n[state] if n[state] else np.nan,
                         "n": n[state], "ci_lb": lo, "ci_ub": hi})
    return pd.DataFrame(rows)


def compare_to_baseline(games: pd.DataFrame, metric: str, baseline: str = "baseline",
                        pair_on: Sequence[str] = ("model", "opponent", "game_idx"),
                        by: Sequence[str] = ("model", "alpha")) -> pd.DataFrame:
    """Paired comparison persona vs. baseline for one per-game metric.

    Games are matched on ``pair_on`` (same model, same opponent, same game seed, hence
    the same URND move sequence). For each (model, persona, alpha) returns the mean
    difference, a bootstrap 95% CI, the Wilcoxon signed-rank p-value and the
    Holm-adjusted p-value (family = all persona x alpha tests of the same model).
    """
    from scipy.stats import wilcoxon

    base = games[games["persona"] == baseline].set_index(list(pair_on))[metric]
    rows = []
    for persona in [p for p in games["persona"].unique() if p != baseline]:
        other = games[games["persona"] == persona].set_index(list(pair_on))
        joined = other.join(base.rename("_base"), how="inner")
        joined["_diff"] = joined[metric] - joined["_base"]
        joined = joined.reset_index()
        for keys, sub in joined.groupby(list(by), dropna=False, sort=True):
            keys = keys if isinstance(keys, tuple) else (keys,)
            d = sub["_diff"].dropna().to_numpy()
            lo, hi = bootstrap_ci(d)
            if len(d) >= 2 and np.any(d != 0):
                p = float(wilcoxon(d, zero_method="zsplit").pvalue)
            else:
                p = 1.0 if len(d) >= 2 else np.nan
            rows.append({**dict(zip(by, keys)), "persona": persona, "metric": metric,
                         "delta": d.mean() if len(d) else np.nan, "ci_lb": lo, "ci_ub": hi,
                         "p": p, "n_pairs": len(d)})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = out.groupby("model")["p"].transform(lambda s: holm(s.to_numpy()))
    return out


# --------------------------------------------------------------------------- reference players
class ScriptedPlayer:
    """Adapter so a scripted :class:`Strategy` can be passed to :func:`play_game`."""

    payoffs = DEFAULT_PAYOFFS

    def __init__(self, strategy: Strategy, seed: int = 0):
        self.strategy = strategy
        self.rng = np.random.default_rng(seed)

    def choose(self, history: GameHistory, n_rounds: int, seed: int, fallback_rng) -> Decision:
        m: Move = self.strategy.next_move(history.own, history.opp, self.rng)
        return Decision(m, True, 1, m)


def reference_games(strategies: Sequence[str] = ("RND",), alphas: Sequence[float] = tuple(np.round(np.arange(0, 1.01, 0.1), 1)),
                    n_games: int = 100, n_rounds: int = 100, base_seed: int = 2026) -> pd.DataFrame:
    """Games of scripted players against URND(alpha), in the same format as LLM games.

    Used for the grey "Random" reference line of the behavioural-profile figure,
    and in the tests (e.g. SFEM must recover TFT from TFT's games)."""
    rows = []
    for label in strategies:
        for a in alphas:
            spec = f"URND:{a:.2f}"
            for g in range(n_games):
                seed = game_seed(base_seed, spec, g)
                rec = play_game(ScriptedPlayer(make_strategy(label), seed + 17), make_strategy(spec), n_rounds, seed,
                                save_raw=False)
                rows.append({"model": label, "persona": "-", "opponent": spec, "alpha": float(a), "game_idx": g, **rec})
    return pd.DataFrame(rows)
