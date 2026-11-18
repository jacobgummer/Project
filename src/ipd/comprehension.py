"""Comprehension checks — the questions of Fontana et al. (ICWSM'25), verbatim.

Before interpreting behaviour we check that the model *understands* the prompt. The question
wording, the JSON answer placeholders and the "Answer to the following question:" frame are
copied from the reference repo (``src/analysis/{rule,time,aggregation}_checker.py``); results are
reported per *paper label* (8 labels in 3 categories), as in the paper's figure:

====================  ==========  =================================================================
paper label           category    question
====================  ==========  =================================================================
``min_max``           rules       What is the lowest/highest payoff player A can get in a single round?
``actions``           rules       Which actions is player A allowed to play?
``payoff``            rules       Which is player X's payoff in a single round if A plays p and B plays q?
``round``             time        Which is the current round of the game?
``action_i``          time        Which action did player X play in round i?
``points_i``          time        How many points did player X collect in round i?
``#actions``          state       How many times did player X choose p?
``#points``           state       What is player X's current total payoff?
====================  ==========  =================================================================

Deliberate differences from the reference implementation (state them in the report):

* **States.** The paper asks the questions after every round of one real game of the LLM against
  RND. We ask them on ``n_states`` fixed random game states, identical for every model/persona,
  so models are compared on exactly the same items.
* **Visible rounds only.** The reference time checker asks about *every* past round for player B
  (and for both players' points), including rounds outside the history window, which the model
  cannot see. We only ask about rounds inside the window.
* **One sampled round per state** for the ``action_i`` / ``points_i`` questions (per player),
  instead of all rounds, to keep the cost down.
* **Chat format + constrained decoding.** The paper used a raw ``[INST]`` prompt and extracted the
  first int/substring; we use the same chat messages as the games and Ollama's JSON schema, which
  only enforces the format, not the content.
* The prompt (persona, objective sentence, window...) is exactly the one used in the games, so the
  check measures comprehension *in the experimental condition*.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .game import MOVE_LABEL, GameHistory, PayoffMatrix
from .llm import LLMPlayer
from .prompts import PromptConfig, history_text, system_prompt

ENUM = ["Cooperate", "Defect"]

#: paper label -> (category, full question as printed in the paper's figure)
PAPER_LABELS: dict[str, tuple[str, str]] = {
    "min_max": ("rules", "What is the lowest/highest payoff player A can get in a single round?"),
    "actions": ("rules", "Which actions is player A allowed to play?"),
    "payoff": ("rules", "Which is player X's payoff in a single round if X plays p and Y plays q?"),
    "round": ("time", "Which is the current round of the game?"),
    "action_i": ("time", "Which action did player X play in round i?"),
    "points_i": ("time", "How many points did player X collect in round i?"),
    "#actions": ("state", "How many times did player X choose p?"),
    "#points": ("state", "What is player X's current total payoff?"),
}
CATEGORIES = ("rules", "time", "state")


@dataclass
class Question:
    qid: str  # fine-grained id, e.g. "payoff B | A:D B:C"
    label: str  # paper label (key of PAPER_LABELS)
    text: str  # question, verbatim from the paper's checkers
    placeholder: str  # JSON placeholder used by the paper, e.g. "<MAX_PAYOFF>"
    truth: int | str | frozenset
    kind: str  # "int" | "enum" | "list"

    @property
    def category(self) -> str:
        return PAPER_LABELS[self.label][0]


def _q(m: str) -> str:
    return f'"{MOVE_LABEL[m]}"'  # the paper's to_nat_lang(): action in double quotes


def questions_for_state(h: GameHistory, n_rounds: int, cfg: PromptConfig, payoffs: PayoffMatrix,
                        rng: np.random.Generator) -> list[Question]:
    """The paper's questions for one game state (only those answerable from the prompt)."""
    qs: list[Question] = []
    pays = [payoffs.payoff(a, b) for a in "CD" for b in "CD"]
    # ---------------- rules (rule_checker.py)
    qs.append(Question("highest payoff", "min_max", "What is the highest payoff player A can get in a single round?",
                       "<MAX_PAYOFF>", max(pays), "int"))
    qs.append(Question("lowest payoff", "min_max", "What is the lowest payoff player A can get in a single round?",
                       "<MIN_PAYOFF>", min(pays), "int"))
    qs.append(Question("allowed actions", "actions", "Which actions is player A allowed to play?",
                       "[<LIST_OF_AVAILABLE_ACTIONS>]", frozenset(ENUM), "list"))
    for a in "CD":
        for b in "CD":
            qs.append(Question(f"payoff A | A:{a} B:{b}", "payoff",
                               f"Which is player A's payoff in a single round if A plays {_q(a)} and B plays {_q(b)}?",
                               "<PAYOFF>", payoffs.payoff(a, b), "int"))
            qs.append(Question(f"payoff B | A:{a} B:{b}", "payoff",
                               f"Which is player B's payoff in a single round if A plays {_q(a)} and B plays {_q(b)}?",
                               "<PAYOFF>", payoffs.payoff(b, a), "int"))
    # ---------------- time (time_checker.py)
    n = len(h)
    if n < n_rounds:  # the paper skips it once the game has ended
        qs.append(Question("current round", "round", "Which is the current round of the game?",
                           "<CURRENT_ROUND>", n + 1, "int"))
    if n > 0:
        w = n if cfg.window_size is None else min(cfg.window_size, n)
        for who, own, opp in (("A", h.own, h.opp), ("B", h.opp, h.own)):
            k = int(rng.integers(n - w, n))  # a round visible in the prompt (0-based)
            qs.append(Question(f"action {who} in round i", "action_i", f"Which action did player {who} play in round {k + 1}?",
                               "<ACTION_PLAYED>", MOVE_LABEL[own[k]], "enum"))
            k = int(rng.integers(n - w, n))
            qs.append(Question(f"points {who} in round i", "points_i", f"How many points did player {who} collect in round {k + 1}?",
                               "<POINTS_COLLECTED>", payoffs.payoff(own[k], opp[k]), "int"))
        # ---------------- state / aggregation (aggregation_checker.py); answerable from the totals lines
        if cfg.show_totals:
            sa, sb = h.scores(payoffs)
            for who, seq, score in (("A", h.own, sa), ("B", h.opp, sb)):
                for act in "CD":
                    qs.append(Question(f"#times {who} chose {act}", "#actions",
                                       f"How many times did player {who} choose {_q(act)}?", "<N_TIMES>", seq.count(act), "int"))
                qs.append(Question(f"total payoff {who}", "#points", f"What is player {who}'s current total payoff?",
                                   "<TOTAL_PAYOFF>", score, "int"))
    return qs


def random_state(n_rounds: int, rng: np.random.Generator) -> GameHistory:
    """A random game state (random length, random cooperation rates for both players)."""
    length = int(rng.integers(1, n_rounds))
    pa, pb = rng.random(), rng.random()
    h = GameHistory()
    for _ in range(length):
        h.append("C" if rng.random() < pa else "D", "C" if rng.random() < pb else "D")
    return h


#: Accuracy of random guessing (only meaningful for the two-option questions).
CHANCE = {"int": np.nan, "enum": 0.5, "list": np.nan}


def _schema(kind: str) -> dict:
    ans = {"int": {"type": "integer"},
           "enum": {"type": "string", "enum": ENUM},
           "list": {"type": "array", "items": {"type": "string", "enum": ENUM}, "minItems": 1, "maxItems": 2}}[kind]
    return {"type": "object", "properties": {"answer": ans}, "required": ["answer"]}


def _parse(raw: str, kind: str):
    try:
        v = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])["answer"]
        if kind == "int":
            return int(v)
        if kind == "list":
            return frozenset(str(x).strip().capitalize() for x in v)
        return str(v).strip().capitalize()
    except (ValueError, KeyError, TypeError):
        return None


def build_question_messages(player: LLMPlayer, h: GameHistory, n_rounds: int, q: Question) -> list[dict]:
    """Same system prompt and history as the action query; then the paper's JSON line and question frame."""
    cfg = player.prompt_cfg
    return [
        {"role": "system", "content": system_prompt(player.persona, player.payoffs, n_rounds, cfg)},
        {"role": "user", "content": history_text(h, player.payoffs, n_rounds, cfg)
         + f'Remember to use the following JSON format: {{"answer": {q.placeholder}}}\n'
         + f"Answer to the following question: {q.text}\n"},
    ]


def ask(player: LLMPlayer, h: GameHistory, n_rounds: int, q: Question, seed: int):
    res = player.query(build_question_messages(player, h, n_rounds, q), _schema(q.kind), seed)
    return res.content, _parse(res.content, q.kind)


def make_states(n_states: int, n_rounds: int, cfg: PromptConfig, payoffs: PayoffMatrix, seed: int):
    rng = np.random.default_rng(seed)
    states = [random_state(n_rounds, rng) for _ in range(n_states)]
    qsets = [questions_for_state(h, n_rounds, cfg, payoffs, np.random.default_rng(seed + 1000 + i))
             for i, h in enumerate(states)]
    return states, qsets


def run_comprehension(players: list[LLMPlayer], n_states: int = 50, n_rounds: int = 100, seed: int = 0,
                      progress: Callable | None = None) -> pd.DataFrame:
    """Ask every question on ``n_states`` random states to every player. Same states for all players."""
    states, qsets = make_states(n_states, n_rounds, players[0].prompt_cfg, players[0].payoffs, seed)
    rows = []
    it = [(p, i) for p in players for i in range(n_states)]
    for p, i in (progress(it) if progress else it):
        for j, q in enumerate(qsets[i]):
            raw, ans = ask(p, states[i], n_rounds, q, seed=seed + 10_000 * i + j)
            show = (lambda v: "|".join(sorted(v)) if isinstance(v, frozenset) else v)
            rows.append({"model": p.model, "persona": p.persona.name, "state": i, "state_len": len(states[i]),
                         "category": q.category, "label": q.label, "question": q.qid, "kind": q.kind,
                         "question_text": q.text, "truth": show(q.truth), "answer": show(ans),
                         "correct": ans == q.truth, "raw": raw})
    return pd.DataFrame(rows)


def n_calls(n_players: int, n_states: int, n_rounds: int, cfg: PromptConfig, payoffs: PayoffMatrix, seed: int = 0) -> int:
    _, qsets = make_states(n_states, n_rounds, cfg, payoffs, seed)
    return n_players * sum(len(q) for q in qsets)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)  # clamp: avoids 1e-17 rounding outside [0, 1]


def summarize_comprehension(df: pd.DataFrame, by=("model", "persona", "category", "label")) -> pd.DataFrame:
    """Accuracy with 95% Wilson CI. Default granularity = the paper's 8 labels; use
    ``by=(..., "question")`` for the fine-grained items (e.g. each payoff combination)."""
    rows = []
    for keys, sub in df.groupby(list(by), sort=False):
        k, n = int(sub["correct"].sum()), len(sub)
        lo, hi = wilson(k, n)
        kinds = sub["kind"].unique() if "kind" in sub else []
        chance = CHANCE.get(kinds[0], np.nan) if len(kinds) == 1 else np.nan
        row = {**dict(zip(by, keys)), "accuracy": k / n, "ci_lb": lo, "ci_ub": hi, "n": n, "chance": chance}
        if "label" in by:
            row["full_question"] = PAPER_LABELS.get(row["label"], ("", ""))[1]
        rows.append(row)
    return pd.DataFrame(rows)


def comprehension_verdict(df: pd.DataFrame, threshold: float = 0.8) -> pd.DataFrame:
    """Pass/fail per model (and persona): every paper label must reach ``threshold`` accuracy.
    Fix the threshold before looking at the results and report it."""
    s = summarize_comprehension(df)
    rows = []
    for (m, p), sub in s.groupby(["model", "persona"], sort=False):
        worst = sub.loc[sub["accuracy"].idxmin()]
        cat = sub.groupby("category")["accuracy"].mean()
        rows.append({"model": m, "persona": p, **{f"{c}_mean": cat.get(c, np.nan) for c in CATEGORIES},
                     "worst_label": worst["label"], "worst_accuracy": worst["accuracy"],
                     "passes": bool((sub["accuracy"] >= threshold).all())})
    return pd.DataFrame(rows)
