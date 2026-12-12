"""From the game logs to tables (one row per model x persona x alpha, ready to plot or save as CSV)."""
import json
import warnings
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from .experiment import game_seed
from .metrics import behavioral_profile, mean_ci, sfem_game
from .strategies import SFEM_STRATEGIES, urnd

GROUPS = ("model", "persona", "alpha")


def load_games(run_dir: str | Path) -> pd.DataFrame:
    """Read all games of a run (every ``*.jsonl`` file under ``run_dir``) into a table with one row
    per game, and add the per-game metrics: p_coop and the five NFRTE dimensions."""
    rows = []
    for path in sorted(Path(run_dir).rglob("*.jsonl")):
        for line in path.read_text().splitlines():
            game = json.loads(line)
            del game["raw"]
            rows.append(game)
    games = pd.DataFrame(rows)
    games["p_coop"] = games["llm_moves"].str.count("C") / games["llm_moves"].str.len()
    profiles = [behavioral_profile(own, opp) for own, opp in zip(games["llm_moves"], games["opp_moves"])]
    return pd.concat([games, pd.DataFrame(profiles)], axis=1)


def summarize(games: pd.DataFrame, metrics: Sequence[str], by: Sequence[str] = GROUPS) -> pd.DataFrame:
    """Mean and 95% CI over games of each metric in ``metrics``, for every group in ``by``
    (default: model x persona x alpha). One row per group and metric."""
    rows = []
    for keys, group in games.groupby(list(by)):
        for metric in metrics:
            mean, lo, hi, n = mean_ci(group[metric])
            rows.append({**dict(zip(by, keys)), "metric": metric, "mean": mean, "ci_lb": lo, "ci_ub": hi, "n": n})
    return pd.DataFrame(rows)


def validity_table(games: pd.DataFrame) -> pd.DataFrame:
    """Per model and persona: how often an answer could not be parsed (then the move was random),
    and the average number of retries per round."""
    t = games.groupby(["model", "persona"]).agg(games=("game_idx", "size"), rounds=("n_rounds", "sum"),
                                                invalid=("n_invalid", "sum"), attempts=("n_attempts", "sum"))
    t["invalid_rate"] = t["invalid"] / t["rounds"]
    t["retries_per_round"] = t["attempts"] / t["rounds"] - 1
    return t.reset_index()


def coop_by_round(games: pd.DataFrame, by: Sequence[str] = GROUPS) -> pd.DataFrame:
    """Cooperation probability in each round (mean and 95% CI over the games of each group)."""
    rows = []
    for keys, group in games.groupby(list(by)):
        coop = np.array([[m == "C" for m in moves] for moves in group["llm_moves"]], dtype=float)
        for t in range(coop.shape[1]):
            mean, lo, hi, n = mean_ci(coop[:, t])
            rows.append({**dict(zip(by, keys)), "round": t + 1, "mean": mean, "ci_lb": lo, "ci_ub": hi, "n": n})
    return pd.DataFrame(rows)


def sfem_table(games: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """SFEM score of each strategy, averaged over the games of each condition.
    alpha = 0 and 1 are left out as in the paper: there, several strategies play identical moves."""
    rng = np.random.default_rng(seed)  # only the random strategy RND uses it
    games = games[(games["alpha"] > 0) & (games["alpha"] < 1)]
    rows = []
    for keys, group in games.groupby(list(GROUPS)):
        per_game = [sfem_game(own, opp, rng) for own, opp in zip(group["llm_moves"], group["opp_moves"])]
        for s in SFEM_STRATEGIES:
            rows.append({**dict(zip(GROUPS, keys)), "strategy": s, "score": np.mean([g[s] for g in per_game])})
    return pd.DataFrame(rows)


# P(cooperate | previous round) of some classic strategies, for the states CC, CD, DC, DD
MEMORY_ONE_STATES = ["CC", "CD", "DC", "DD"]
MEMORY_ONE_REFERENCE = {"AC": (1, 1, 1, 1), "TFT": (1, 0, 1, 0), "GRIM": (1, 0, 0, 0),
                        "WSLS": (1, 0, 0, 1), "AD": (0, 0, 0, 0)}


def memory_one_table(games: pd.DataFrame) -> pd.DataFrame:
    """P(LLM cooperates | previous round), pooled over all rounds, games and alphas.
    The state is (LLM move, opponent move) in the previous round, e.g. "DC"."""
    rows = []
    for (model, persona), group in games.groupby(["model", "persona"], sort=False):
        n = dict.fromkeys(MEMORY_ONE_STATES, 0)  # rounds in each state
        k = dict.fromkeys(MEMORY_ONE_STATES, 0)  # ... followed by a cooperation
        for own, opp in zip(group["llm_moves"], group["opp_moves"]):
            for t in range(1, len(own)):
                state = own[t - 1] + opp[t - 1]
                n[state] += 1
                k[state] += own[t] == "C"
        for state in MEMORY_ONE_STATES:
            rows.append({"model": model, "persona": persona, "state": state, "n": n[state],
                         "p_coop": k[state] / n[state] if n[state] else np.nan})
    return pd.DataFrame(rows)


def compare_to_baseline(games: pd.DataFrame, metric: str, by: Sequence[str] = ("model", "alpha")) -> pd.DataFrame:
    """Each persona vs. the baseline: difference of the means and a two-sample t-test
    (as in the reference code; significant if p < 0.05, no correction for multiple tests)."""
    rows = []
    for keys, group in games.groupby(list(by)):
        base = group.loc[group["persona"] == "baseline", metric].dropna()
        for persona in group["persona"].unique():
            if persona == "baseline":
                continue
            x = group.loc[group["persona"] == persona, metric].dropna()
            delta = x.mean() - base.mean()
            if len(x) < 2 or len(base) < 2:  # metric undefined in (almost) all games, e.g. Forgiving at alpha = 1
                p = np.nan
            elif x.nunique() == 1 and base.nunique() == 1:
                # same value in every game of both groups: the t-test is undefined (0/0), use its limit
                p = 1.0 if abs(delta) < 1e-9 else 0.0
            else:
                with warnings.catch_warnings():  # scipy warns if one group is constant; the p-value is fine
                    warnings.simplefilter("ignore", RuntimeWarning)
                    p = ttest_ind(x, base).pvalue
            rows.append({**dict(zip(by, keys)), "persona": persona, "metric": metric, "delta": delta,
                         "p": p, "significant": bool(p < 0.05), "n": len(x), "n_baseline": len(base)})
    return pd.DataFrame(rows)


def random_player_games(alphas: Iterable[float], n_games: int = 100, n_rounds: int = 50,
                        base_seed: int = 2026) -> pd.DataFrame:
    """Games of a player that cooperates with probability 0.5, against the same URND opponents:
    the grey reference line of the behavioural-profile figure."""
    rows = []
    for alpha in alphas:
        for g in range(n_games):
            seed = game_seed(base_seed, alpha, g)
            opp_rng, own_rng = np.random.default_rng(seed), np.random.default_rng(seed + 17)
            opp = "".join(urnd(alpha, opp_rng) for _ in range(n_rounds))
            own = "".join(urnd(0.5, own_rng) for _ in range(n_rounds))
            rows.append({"model": "RND", "alpha": alpha, "llm_moves": own, "opp_moves": opp,
                         **behavioral_profile(own, opp)})
    return pd.DataFrame(rows)
