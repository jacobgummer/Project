"""Comprehension check with the questions of Fontana et al. (verbatim from ``src/analysis/*_checker.py``).

The questions are asked on random game states, with the same system prompt and history text as
in the games. Differences from the paper: fixed random states (the same for every model) instead
of one real game, only rounds visible in the history window are asked about, and one random
round per state for the round-specific questions.
"""
import json
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .game import LABEL, PAYOFFS, scores
from .llm import LLMPlayer
from .prompts import PromptConfig, history_text, quoted, system_prompt

# All questions of the paper: name -> (paper label, question, JSON placeholder, answer type).
# Answer types: "int", "enum" (one action) or "list" (a list of actions).
# Fields filled in per game state: {who} = player A or B, {a}, {b}, {move} = an action written as in
# the prompt ("Cooperate"/"Defect"), {i} = a round shown in the history. Per state, every question is
# asked once for each combination of its fields (e.g. "payoff" 4 action pairs x 2 players = 8 times).
QUESTIONS = {
    "highest payoff":  ("min_max",  "What is the highest payoff player A can get in a single round?", "<MAX_PAYOFF>", "int"),
    "lowest payoff":   ("min_max",  "What is the lowest payoff player A can get in a single round?", "<MIN_PAYOFF>", "int"),
    "allowed actions": ("actions",  "Which actions is player A allowed to play?", "[<LIST_OF_AVAILABLE_ACTIONS>]", "list"),
    "payoff":          ("payoff",   "Which is player {who}'s payoff in a single round if A plays {a} and B plays {b}?", "<PAYOFF>", "int"),
    "current round":   ("round",    "Which is the current round of the game?", "<CURRENT_ROUND>", "int"),
    "action":          ("action_i", "Which action did player {who} play in round {i}?", "<ACTION_PLAYED>", "enum"),
    "points":          ("points_i", "How many points did player {who} collect in round {i}?", "<POINTS_COLLECTED>", "int"),
    "#times":          ("#actions", "How many times did player {who} choose {move}?", "<N_TIMES>", "int"),
    "total payoff":    ("#points",  "What is player {who}'s current total payoff?", "<TOTAL_PAYOFF>", "int"),
}

# paper label -> category
CATEGORIES = {"min_max": "rules", "actions": "rules", "payoff": "rules",
              "round": "time", "action_i": "time", "points_i": "time",
              "#actions": "state", "#points": "state"}

ACTIONS = ["Cooperate", "Defect"]
ANSWER_TYPES = {"int": {"type": "integer"},
                "enum": {"type": "string", "enum": ACTIONS},
                "list": {"type": "array", "items": {"type": "string", "enum": ACTIONS}, "minItems": 1, "maxItems": 2}}


@dataclass
class Question:
    """One comprehension question, filled in for a game state, and its correct answer."""

    name: str  # e.g. "payoff B | A:D B:C"
    label: str  # paper label, a key of CATEGORIES
    text: str
    placeholder: str  # the paper's JSON placeholder, e.g. "<MAX_PAYOFF>"
    truth: int | str
    kind: str  # answer type, see QUESTIONS


def _question(key: str, truth: int | str, name: str | None = None, **fields: str | int) -> Question:
    """Fill in the question ``QUESTIONS[key]``; ``fields`` are the values of its {placeholders}."""
    label, text, placeholder, kind = QUESTIONS[key]
    return Question(name or key, label, text.format(**fields), placeholder, truth, kind)


def questions(own: str, opp: str, n_rounds: int, cfg: PromptConfig, rng: np.random.Generator) -> list[Question]:
    """All questions of ``QUESTIONS`` for one game state (``own`` = A's moves, ``opp`` = B's moves).
    ``rng`` picks the round asked about in "action" and "points"."""
    points_a = [pa for pa, _ in PAYOFFS.values()]
    qs = [_question("highest payoff", max(points_a)),
          _question("lowest payoff", min(points_a)),
          _question("allowed actions", "Cooperate|Defect")]
    for (a, b), (pa, pb) in PAYOFFS.items():
        for who, truth in (("A", pa), ("B", pb)):
            qs.append(_question("payoff", truth, f"payoff {who} | A:{a} B:{b}", who=who, a=quoted(a), b=quoted(b)))
    n = len(own)
    if n < n_rounds:
        qs.append(_question("current round", n + 1))
    w = min(cfg.window_size, n)
    for who, mine, theirs in (("A", own, opp), ("B", opp, own)):
        i = int(rng.integers(n - w, n))  # a round shown in the prompt
        qs.append(_question("action", LABEL[mine[i]], f"action {who} in round i", who=who, i=i + 1))
        i = int(rng.integers(n - w, n))
        qs.append(_question("points", PAYOFFS[mine[i], theirs[i]][0], f"points {who} in round i", who=who, i=i + 1))
    for who, moves, total in (("A", own, scores(own, opp)[0]), ("B", opp, scores(own, opp)[1])):
        for move in "CD":
            qs.append(_question("#times", moves.count(move), f"#times {who} chose {move}", who=who, move=quoted(move)))
        qs.append(_question("total payoff", total, f"total payoff {who}", who=who))
    return qs


def random_states(n_states: int, n_rounds: int, seed: int) -> list[tuple[str, str]]:
    """Random game states: random length, and a random cooperation probability for each player."""
    rng = np.random.default_rng(seed)
    states = []
    for _ in range(n_states):
        length = int(rng.integers(1, n_rounds))
        pa, pb = rng.random(), rng.random()
        own = opp = ""
        for _ in range(length):
            own += "C" if rng.random() < pa else "D"
            opp += "C" if rng.random() < pb else "D"
        states.append((own, opp))
    return states


def parse_answer(raw: str, kind: str) -> int | str | None:
    """The value of "answer" in the model's JSON reply, converted to the question's kind
    (a list becomes e.g. "Cooperate|Defect"). None if it cannot be read."""
    try:
        value = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])["answer"]
        if kind == "int":
            return int(value)
        if kind == "list":
            return "|".join(sorted({str(x).strip().capitalize() for x in value}))
        return str(value).strip().capitalize()
    except (ValueError, KeyError, TypeError):
        return None


def run_comprehension(players: dict[str, LLMPlayer], n_states: int, n_rounds: int, cfg: PromptConfig, seed: int) -> pd.DataFrame:
    """Ask every question on ``n_states`` random states to every player ({model name: LLMPlayer}).
    Returns one row per answer, with the correct answer and whether the model got it right."""
    states = random_states(n_states, n_rounds, seed)
    rows = []
    for model, player in players.items():
        for s, (own, opp) in enumerate(states):
            for j, q in enumerate(questions(own, opp, n_rounds, cfg, np.random.default_rng(seed + 1000 + s))):
                messages = [
                    {"role": "system", "content": system_prompt(player.persona, n_rounds, cfg)},
                    {"role": "user", "content": history_text(own, opp, n_rounds, cfg)
                     + f'Remember to use the following JSON format: {{"answer": {q.placeholder}}}\n'
                     + f"Answer to the following question: {q.text}\n"},
                ]
                schema = {"type": "object", "properties": {"answer": ANSWER_TYPES[q.kind]}, "required": ["answer"]}
                raw = player.ask(messages, seed + 10_000 * s + j, schema)
                answer = parse_answer(raw, q.kind)
                rows.append({"model": model, "state": s, "state_len": len(own), "category": CATEGORIES[q.label],
                             "label": q.label, "question": q.name, "kind": q.kind, "question_text": q.text,
                             "truth": q.truth, "answer": answer, "correct": answer == q.truth, "raw": raw})
    return pd.DataFrame(rows)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of a proportion k/n (Wilson score interval)."""
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half)


def summarize_comprehension(answers: pd.DataFrame, by: Sequence[str] = ("model", "category", "label")) -> pd.DataFrame:
    """Accuracy with 95% CI (Wilson) for every group in ``by``; by default per model and paper label."""
    rows = []
    for keys, group in answers.groupby(list(by), sort=False):
        k, n = int(group["correct"].sum()), len(group)
        lo, hi = wilson(k, n)
        rows.append({**dict(zip(by, keys)), "accuracy": k / n, "ci_lb": lo, "ci_ub": hi, "n": n})
    return pd.DataFrame(rows)


def verdict(answers: pd.DataFrame, threshold: float = 0.8) -> pd.DataFrame:
    """A model passes if every paper label reaches ``threshold`` accuracy."""
    rows = []
    for model, s in summarize_comprehension(answers).groupby("model", sort=False):
        worst = s.loc[s["accuracy"].idxmin()]
        by_category = s.groupby("category")["accuracy"].mean()[["rules", "time", "state"]]
        rows.append({"model": model, **by_category.add_suffix("_mean").to_dict(),
                     "worst_label": worst["label"], "worst_accuracy": worst["accuracy"],
                     "passes": bool((s["accuracy"] >= threshold).all())})
    return pd.DataFrame(rows)
