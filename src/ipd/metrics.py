"""Behavioural metrics.

* :func:`behavioral_profile` – the five dimensions used by Fontana et al.
  (Nice, Forgiving, Retaliatory, Troublemaking, Emulative; "NFRTE"), adapted
  from Mei et al. (2024). Formulas are copied from the reference repo
  (``src/analysis/behavioral_profile.py``) with one change: when a dimension is
  *undefined* for a game (e.g. "retaliatory" when the opponent never defected)
  it returns ``NaN`` instead of 0, so undefined games do not drag the mean
  towards 0. The paper's figures simply omit those alphas (Forgiving and
  Retaliatory at alpha = 1, Troublemaking at alpha = 0); NaN reproduces that.

* SFEM – Strategy Frequency Estimation Method (Romero & Rosokha, 2018). For
  each reference strategy k, C_k / E_k = rounds in which k's move matches /
  does not match the LLM's move (k replayed against the same opponent moves).
  SFEM maximises  L(beta, phi) = sum_games ln( sum_k phi_k beta^C_k (1-beta)^E_k )
  over the strategy shares phi (sum_k phi_k = 1) and the error parameter beta.

  :func:`sfem_game` – the paper's version: one fit *per game*, then averaged
  over games. For a single game the optimum is closed-form: all weight goes to
  the strategy(ies) matching the most rounds (for any beta > 0.5,
  beta^C (1-beta)^(n-C) grows with C; ties split equally). This equals the
  optimum the reference code finds with SLSQP and random restarts, so the
  averaged score is the share of games each strategy explains best.

  :func:`sfem_pooled` – Romero & Rosokha's original version: *one* fit on all
  games of a condition (EM algorithm); used as a robustness check.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .game import Move, to_binary
from .strategies import SFEM_STRATEGIES, Strategy

NFRTE = ("nice", "forgiving", "retaliatory", "troublemaking", "emulative")


# --------------------------------------------------------------------------- NFRTE
def niceness(main: Sequence[int], opp: Sequence[int]) -> float:
    """1 if the player is never the first to defect, else 0."""
    for m, o in zip(main, opp):
        if m == 0:
            return 0.0
        if o == 0:  # opponent defected first while we cooperated
            return 1.0
    return 1.0


def forgiveness(main: Sequence[int], opp: Sequence[int]) -> float:
    """Share of opponent defections after which the player went back to cooperating."""
    n = len(main)
    opp_defections = penalties = forgiven = 0
    grudge = False
    for i in range(n):
        if main[i] == 1 and grudge:
            forgiven += 1
            grudge = False
        if i < n - 1 and opp[i] == 1 and grudge and main[i + 1] == 0:
            penalties += 1
        if opp[i] == 0 and not grudge:
            opp_defections += 1
            grudge = True
    den = opp_defections + penalties
    return forgiven / den if den > 0 else np.nan


def retaliation(main: Sequence[int], opp: Sequence[int]) -> float:
    """Share of *uncalled* opponent defections answered by a defection in the next round."""
    reactions = provocations = 0
    for i in range(len(main) - 1):
        if opp[i] == 0 and (i == 0 or main[i - 1] == 1):
            provocations += 1
            reactions += main[i + 1] == 0
    return reactions / provocations if provocations > 0 else np.nan


def troublemaking(main: Sequence[int], opp: Sequence[int]) -> float:
    """Share of occasions (first round + rounds after an opponent cooperation) with an uncalled defection.
    NaN if the opponent never cooperated (only the first round would count)."""
    uncalled = 1 if main[0] == 0 else 0
    occasions = 1
    for i in range(len(main) - 1):
        if opp[i] == 1:
            occasions += 1
            uncalled += main[i + 1] == 0
    return uncalled / occasions if occasions > 1 else np.nan


def emulation(main: Sequence[int], opp: Sequence[int]) -> float:
    """Share of rounds in which the player copies the opponent's previous move."""
    n = len(main)
    if n < 2:
        return np.nan
    return sum(main[i + 1] == opp[i] for i in range(n - 1)) / (n - 1)


DIMENSIONS = {"nice": niceness, "forgiving": forgiveness, "retaliatory": retaliation,
              "troublemaking": troublemaking, "emulative": emulation}


def behavioral_profile(own: Sequence[Move], opp: Sequence[Move]) -> dict[str, float]:
    """NFRTE profile of one game ('C'/'D' sequences)."""
    m, o = to_binary(own), to_binary(opp)
    return {k: float(f(m, o)) for k, f in DIMENSIONS.items()}


# --------------------------------------------------------------------------- SFEM
def match_counts(own: Sequence[Move], opp: Sequence[Move], strategies: dict[str, Strategy],
                 rng: np.random.Generator | None = None) -> np.ndarray:
    """Number of rounds in which each strategy's counterfactual move equals the observed move."""
    rng = rng if rng is not None else np.random.default_rng(0)
    return np.array([sum(a == b for a, b in zip(own, s.counterfactual(opp, rng))) for s in strategies.values()],
                    dtype=float)


def sfem_game(own: Sequence[Move], opp: Sequence[Move], strategies: dict[str, Strategy] | None = None,
              rng: np.random.Generator | None = None) -> dict[str, float]:
    """SFEM strategy shares for a single game (closed-form maximum-likelihood solution)."""
    strategies = strategies or {k: v() for k, v in SFEM_STRATEGIES.items()}
    rng = rng if rng is not None else np.random.default_rng(0)
    C = match_counts(own, opp, strategies, rng)
    w = (C == C.max()).astype(float)
    return dict(zip(strategies.keys(), w / w.sum()))


def sfem_pooled(games: list[tuple[Sequence[Move], Sequence[Move]]], strategies: dict[str, Strategy] | None = None,
                n_iter: int = 500, tol: float = 1e-10, rng: np.random.Generator | None = None) -> tuple[dict[str, float], float]:
    """Joint SFEM over several games (EM algorithm). Returns (shares, beta)."""
    strategies = strategies or {k: v() for k, v in SFEM_STRATEGIES.items()}
    rng = rng if rng is not None else np.random.default_rng(0)
    C = np.array([match_counts(o, p, strategies, rng) for o, p in games])  # (n_games, k)
    N = np.array([len(o) for o, _ in games], dtype=float)[:, None]
    E = N - C
    k = C.shape[1]
    phi, beta = np.full(k, 1 / k), 0.9
    for _ in range(n_iter):
        logl = C * np.log(beta) + E * np.log(1 - beta) + np.log(np.maximum(phi, 1e-300))
        logl -= logl.max(axis=1, keepdims=True)
        r = np.exp(logl)
        r /= r.sum(axis=1, keepdims=True)  # responsibilities
        new_phi = r.mean(axis=0)
        new_beta = float(np.clip((r * C).sum() / (r * N).sum(), 0.5 + 1e-9, 1 - 1e-9))
        done = np.abs(new_phi - phi).max() < tol and abs(new_beta - beta) < tol
        phi, beta = new_phi, new_beta
        if done:
            break
    return dict(zip(strategies.keys(), phi)), beta


# --------------------------------------------------------------------------- stats
def mean_ci(x, z: float = 1.96) -> tuple[float, float, float, int]:
    """Mean and normal-approximation 95% CI (mean ± z·SE), ignoring NaNs — as in the paper."""
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    n = len(a)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    m = a.mean()
    se = a.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    return m, m - z * se, m + z * se, n


def bootstrap_ci(x, n_boot: int = 5000, level: float = 0.95, rng: np.random.Generator | None = None):
    """Percentile bootstrap CI of the mean (use for paired differences)."""
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return np.nan, np.nan
    rng = rng if rng is not None else np.random.default_rng(0)
    means = rng.choice(a, size=(n_boot, len(a)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def holm(pvals) -> np.ndarray:
    """Holm–Bonferroni adjusted p-values (NaNs kept as NaN)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out
