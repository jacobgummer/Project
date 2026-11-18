"""Core definitions of the (two-player, iterated) Prisoner's Dilemma.

Moves are encoded as the strings ``"C"`` (cooperate) and ``"D"`` (defect)
throughout the package; :func:`to_binary` converts to the 1/0 encoding used by
the behavioural metrics of Fontana et al. (1 = cooperate, 0 = defect).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

Move = Literal["C", "D"]

#: Natural-language labels shown to the LLM.
MOVE_LABEL: dict[str, str] = {"C": "Cooperate", "D": "Defect"}


@dataclass(frozen=True)
class PayoffMatrix:
    """Symmetric PD payoffs. Must satisfy T > R > P > S and 2R > T + S."""

    R: int = 3  # reward for mutual cooperation
    T: int = 5  # temptation to defect
    S: int = 0  # sucker's payoff
    P: int = 1  # punishment for mutual defection

    def __post_init__(self) -> None:
        if not (self.T > self.R > self.P > self.S and 2 * self.R > self.T + self.S):
            raise ValueError(f"Not a Prisoner's Dilemma: {self}")

    def payoff(self, own: Move, other: Move) -> int:
        """Payoff of a player playing ``own`` against ``other``."""
        return {("C", "C"): self.R, ("C", "D"): self.S, ("D", "C"): self.T, ("D", "D"): self.P}[(own, other)]

    def pair(self, a: Move, b: Move) -> tuple[int, int]:
        return self.payoff(a, b), self.payoff(b, a)


DEFAULT_PAYOFFS = PayoffMatrix()


@dataclass
class GameHistory:
    """Moves of the focal player (the LLM, player A) and its opponent (player B)."""

    own: list[Move] = field(default_factory=list)
    opp: list[Move] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.own)

    def append(self, own: Move, opp: Move) -> None:
        self.own.append(own)
        self.opp.append(opp)

    def scores(self, payoffs: PayoffMatrix = DEFAULT_PAYOFFS) -> tuple[int, int]:
        a = sum(payoffs.payoff(o, p) for o, p in zip(self.own, self.opp))
        b = sum(payoffs.payoff(p, o) for o, p in zip(self.own, self.opp))
        return a, b


def to_binary(moves: Sequence[str]) -> list[int]:
    """'C'/'D' sequence -> 1/0 list (1 = cooperate)."""
    return [1 if m == "C" else 0 for m in moves]

