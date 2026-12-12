"""The Prisoner's Dilemma. Moves are "C" (cooperate) and "D" (defect); a game history
is two strings of moves, e.g. own = "CCD", opp = "CDD"."""

# (move of A, move of B) -> (points of A, points of B): R = 3, T = 5, S = 0, P = 1, as in the paper
PAYOFFS = {
    ("C", "C"): (3, 3),
    ("C", "D"): (0, 5),
    ("D", "C"): (5, 0),
    ("D", "D"): (1, 1),
}

LABEL = {"C": "Cooperate", "D": "Defect"}


def scores(a_moves: str, b_moves: str) -> tuple[int, int]:
    """Total points of player A and player B."""
    points = [PAYOFFS[pair] for pair in zip(a_moves, b_moves)]
    return sum(a for a, _ in points), sum(b for _, b in points)
