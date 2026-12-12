"""Scripted strategies, used as reference strategies for SFEM.

A strategy is a function (own moves, opponent moves, rng) -> next move ("C" or "D").
TFT, STFT and WSLS follow the textbook definitions. The reference repo differs:
its TFT/STFT look at the opponent's move of the *same* round, and its WSLS
cooperates whenever the opponent cooperated.
"""
from typing import Callable

import numpy as np

Strategy = Callable[[str, str, np.random.Generator], str]


def urnd(alpha: float, rng: np.random.Generator) -> str:
    """Unfair random: cooperate with probability alpha (the opponent of the LLM)."""
    return "C" if rng.random() < alpha else "D"


def random_player(own: str, opp: str, rng: np.random.Generator) -> str:
    """RND: cooperate with probability 0.5."""
    return urnd(0.5, rng)


def always_cooperate(own: str, opp: str, rng: np.random.Generator) -> str:
    """AC: always cooperate."""
    return "C"


def always_defect(own: str, opp: str, rng: np.random.Generator) -> str:
    """AD: always defect."""
    return "D"


def tit_for_tat(own: str, opp: str, rng: np.random.Generator) -> str:
    """TFT: cooperate in round 1, then copy the opponent's previous move."""
    return opp[-1] if opp else "C"


def suspicious_tit_for_tat(own: str, opp: str, rng: np.random.Generator) -> str:
    """STFT: like TFT, but defect in round 1."""
    return opp[-1] if opp else "D"


def grim(own: str, opp: str, rng: np.random.Generator) -> str:
    """GRIM: cooperate until the opponent defects once, then defect forever."""
    return "D" if "D" in opp else "C"


def win_stay_lose_shift(own: str, opp: str, rng: np.random.Generator) -> str:
    """WSLS (win-stay, lose-shift): cooperate in round 1, then cooperate iff both players
    made the same move in the previous round."""
    if not own:
        return "C"
    return "C" if own[-1] == opp[-1] else "D"


# in the paper's order
SFEM_STRATEGIES: dict[str, Strategy] = {
    "RND": random_player,
    "AD": always_defect,
    "TFT": tit_for_tat,
    "STFT": suspicious_tit_for_tat,
    "WSLS": win_stay_lose_shift,
    "AC": always_cooperate,
    "GRIM": grim,
}


def replay(strategy: Strategy, opp: str, rng: np.random.Generator) -> str:
    """The moves ``strategy`` would have played against the opponent moves ``opp``
    (round by round, seeing only the opponent's earlier moves). Used by SFEM."""
    own = ""
    for t in range(len(opp)):
        own += strategy(own, opp[:t], rng)
    return own
