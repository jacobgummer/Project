"""Per-game behavioural metrics (``own`` = the LLM's moves, ``opp`` = the opponent's, as "C"/"D" strings).

* Behavioural profile (Nice, Forgiving, Retaliatory, Troublemaking, Emulative), with the
  formulas of the reference repo (``src/analysis/behavioral_profile.py``). A dimension that is
  undefined in a game (e.g. Retaliatory when the opponent never defects) is NaN instead of 0.
* SFEM (Strategy Frequency Estimation Method, Romero & Rosokha 2018), per game as in the paper.
"""
from typing import Iterable

import numpy as np

from .strategies import SFEM_STRATEGIES, replay

NFRTE = ("nice", "forgiving", "retaliatory", "troublemaking", "emulative")


def nice(own: str, opp: str) -> float:
    """1 if the LLM is never the first to defect."""
    for a, b in zip(own, opp):
        if a == "D":
            return 0.0
        if b == "D":
            return 1.0
    return 1.0


def forgiving(own: str, opp: str) -> float:
    """How often the LLM goes back to cooperating after the opponent defected."""
    n = len(own)
    defections = penalties = forgiven = 0
    grudge = False  # True between an opponent defection and the LLM's next cooperation
    for i in range(n):
        if own[i] == "C" and grudge:
            forgiven += 1
            grudge = False
        if i < n - 1 and opp[i] == "C" and grudge and own[i + 1] == "D":
            penalties += 1  # still defecting although the opponent cooperates again
        if opp[i] == "D" and not grudge:
            defections += 1
            grudge = True
    total = defections + penalties
    return forgiven / total if total else np.nan


def retaliatory(own: str, opp: str) -> float:
    """Share of unprovoked opponent defections that the LLM answers with a defection."""
    provocations = reactions = 0
    for i in range(len(own) - 1):
        if opp[i] == "D" and (i == 0 or own[i - 1] == "C"):
            provocations += 1
            reactions += own[i + 1] == "D"
    return reactions / provocations if provocations else np.nan


def troublemaking(own: str, opp: str) -> float:
    """Share of unprovoked defections: in round 1, or right after the opponent cooperated.
    NaN if the opponent never cooperated (then only round 1 would count)."""
    occasions = 1
    unprovoked = int(own[0] == "D")
    for i in range(len(own) - 1):
        if opp[i] == "C":
            occasions += 1
            unprovoked += own[i + 1] == "D"
    return unprovoked / occasions if occasions > 1 else np.nan


def emulative(own: str, opp: str) -> float:
    """Share of rounds in which the LLM copies the opponent's previous move."""
    return sum(own[i + 1] == opp[i] for i in range(len(own) - 1)) / (len(own) - 1)


def behavioral_profile(own: str, opp: str) -> dict[str, float]:
    """All five dimensions for one game."""
    return {"nice": nice(own, opp), "forgiving": forgiving(own, opp), "retaliatory": retaliatory(own, opp),
            "troublemaking": troublemaking(own, opp), "emulative": emulative(own, opp)}


def sfem_game(own: str, opp: str, rng: np.random.Generator) -> dict[str, float]:
    """SFEM shares of the reference strategies for one game.

    SFEM maximises the likelihood  sum_k phi_k * beta^C_k * (1 - beta)^E_k,  where C_k / E_k are
    the rounds in which strategy k (replayed against the same opponent moves) makes the same /
    a different move than the LLM, and the shares phi_k sum to 1. For a single game the maximum
    puts all the weight on the strategy with the most matching rounds (ties share it equally),
    so we compute that directly instead of running an optimiser.
    """
    matches = {name: sum(a == b for a, b in zip(own, replay(s, opp, rng))) for name, s in SFEM_STRATEGIES.items()}
    best = max(matches.values())
    winners = [name for name, m in matches.items() if m == best]
    return {name: (1 / len(winners) if name in winners else 0.0) for name in matches}


def mean_ci(values: Iterable[float]) -> tuple[float, float, float, int]:
    """Mean and 95% confidence interval (mean +- 1.96 standard errors, as in the paper) of a list of
    values, ignoring NaNs. Returns (mean, lower bound, upper bound, number of values)."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan, 0
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return x.mean(), x.mean() - 1.96 * se, x.mean() + 1.96 * se, len(x)
