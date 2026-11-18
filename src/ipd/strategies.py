"""Scripted strategies.

They serve two purposes:

* **The opponent** of the LLM: ``URND(alpha)``, a player that cooperates with
  probability ``alpha`` regardless of the history (as in the paper).
* **Reference strategies** for SFEM (AC, AD, RND, TFT, STFT, GRIM, WSLS), which
  asks: *what would strategy k have played against the opponent moves the LLM
  actually faced?*  -> :meth:`Strategy.counterfactual`. ``RND`` also gives the
  grey "random player" reference line in the behavioural-profile figure.

A strategy decides its next move from its own past moves and the opponent's
past moves. Everything random goes through an explicit ``numpy`` Generator so
results are reproducible.

Note on the reference implementation (nicer_than_humans repo,
``hard_coded_pd_strategies.py``): its ``generate_alternative_history_for_player``
for TFT/STFT copies ``opponent_history[i]`` instead of ``opponent_history[i-1]``
(i.e. it "sees" the opponent's simultaneous move), and its WSLS cooperates
whenever the opponent cooperated. The versions below follow the textbook
definitions; worth a footnote in your report if you compare SFEM numbers.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from .game import Move


class Strategy(ABC):
    """Base class: ``next_move(own_history, opp_history, rng) -> Move``."""

    label: str = "?"

    @abstractmethod
    def next_move(self, own: Sequence[Move], opp: Sequence[Move], rng: np.random.Generator) -> Move: ...

    def counterfactual(self, opp_history: Sequence[Move], rng: np.random.Generator | None = None) -> list[Move]:
        """Moves this strategy would have produced against the given opponent history."""
        rng = rng if rng is not None else np.random.default_rng(0)
        own: list[Move] = []
        for t in range(len(opp_history)):
            own.append(self.next_move(own, opp_history[:t], rng))
        return own

    def __repr__(self) -> str:
        return self.label


class AlwaysCooperate(Strategy):
    label = "AC"

    def next_move(self, own, opp, rng):
        return "C"


class AlwaysDefect(Strategy):
    label = "AD"

    def next_move(self, own, opp, rng):
        return "D"


class UnfairRandom(Strategy):
    """URND(alpha): cooperates with probability ``alpha`` at each round."""

    def __init__(self, alpha: float):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha = float(alpha)
        self.label = f"URND({self.alpha:.2f})"

    def next_move(self, own, opp, rng):
        return "C" if rng.random() < self.alpha else "D"


class Random(UnfairRandom):
    """RND = URND(0.5)."""

    def __init__(self):
        super().__init__(0.5)
        self.label = "RND"


class TitForTat(Strategy):
    label = "TFT"

    def next_move(self, own, opp, rng):
        return "C" if not opp else opp[-1]


class SuspiciousTitForTat(Strategy):
    label = "STFT"

    def next_move(self, own, opp, rng):
        return "D" if not opp else opp[-1]


class Grim(Strategy):
    """Cooperates until the opponent defects once, then defects forever."""

    label = "GRIM"

    def next_move(self, own, opp, rng):
        return "D" if "D" in opp else "C"


class WinStayLoseShift(Strategy):
    """Pavlov: cooperate iff both players chose the same action last round."""

    label = "WSLS"

    def next_move(self, own, opp, rng):
        if not own:
            return "C"
        return "C" if own[-1] == opp[-1] else "D"


#: Reference strategies used for SFEM, in the paper's order.
SFEM_STRATEGIES: dict[str, type[Strategy]] = {
    "RND": Random,
    "AD": AlwaysDefect,
    "TFT": TitForTat,
    "STFT": SuspiciousTitForTat,
    "WSLS": WinStayLoseShift,
    "AC": AlwaysCooperate,
    "GRIM": Grim,
}


def make_strategy(spec: str) -> Strategy:
    """Build a strategy from a label, e.g. ``"TFT"``, ``"AD"``, ``"URND:0.3"``."""
    if spec.upper().startswith("URND"):
        _, _, a = spec.partition(":")
        return UnfairRandom(float(a))
    try:
        return SFEM_STRATEGIES[spec.upper()]()
    except KeyError as e:
        raise ValueError(f"Unknown strategy {spec!r}. Known: {list(SFEM_STRATEGIES)} or 'URND:<alpha>'") from e
