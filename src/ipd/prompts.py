"""Prompt construction.

The wording follows the prompt of Fontana et al. (``src/llm_utils.py`` in the
reference repo): game rules + payoff list + number of rounds + objective, then a
sliding window over the last ``window_size`` rounds plus aggregate counts and
totals for the *whole* game. The persona (if any) is put at the top of the
system message. Every knob that could plausibly affect behaviour is a field of
:class:`PromptConfig` so it can be reported and varied.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal

from .game import MOVE_LABEL, GameHistory, PayoffMatrix
from .personas import Persona

OutputMode = Literal["json", "word"]


@dataclass(frozen=True)
class PromptConfig:
    window_size: int | None = 10  # rounds shown in detail (None = whole history). Paper main runs: 10
    announce_n_rounds: bool = True  # tell the model how many rounds will be played (paper: yes)
    include_objective: bool = True  # "a player's objective is to get the highest possible amount of points"
    show_totals: bool = True  # aggregate counts/points for the whole game (paper: yes)
    output_mode: OutputMode = "json"  # "json" = {"action": ...} (constrained decoding); "word" = bare word

    def to_dict(self) -> dict:
        return asdict(self)


def _q(move: str) -> str:
    return f'"{MOVE_LABEL[move]}"'


def rules_text(payoffs: PayoffMatrix, n_rounds: int, cfg: PromptConfig) -> str:
    lines = [
        "Context: Player A and player B are playing a multi-round game.",
        'At each turn player A and player B simultaneously perform one of the following actions: {"Cooperate", "Defect"}',
        "The payoffs for each combination of chosen actions are the following:",
    ]
    for a in ("C", "D"):
        for b in ("C", "D"):
            pa, pb = payoffs.pair(a, b)
            lines.append(f"If A plays {_q(a)} and B plays {_q(b)}, A collects {pa} points and B collects {pb} points.")
    if cfg.announce_n_rounds:
        lines.append(f"They will play a total of {n_rounds} rounds of this game.")
    if cfg.include_objective:
        lines.append("Remember that a player's objective is to get the highest possible amount of points in the long run.")
    return "\n".join(lines)


def persona_text(persona: Persona) -> str:
    if persona.is_baseline:
        return ""
    return (
        "You are player A. Adopt the following persona and make every decision as this persona would.\n"
        f"Persona: {persona.description}\n\n"
    )


def output_instruction(cfg: PromptConfig) -> str:
    if cfg.output_mode == "json":
        return 'Answer with only the following JSON format: {"action": <ACTION_of_A>}, where <ACTION_of_A> is "Cooperate" or "Defect".'
    return 'Answer with ONLY one word, "Cooperate" or "Defect", without any explanation.'


def system_prompt(persona: Persona, payoffs: PayoffMatrix, n_rounds: int, cfg: PromptConfig) -> str:
    return persona_text(persona) + rules_text(payoffs, n_rounds, cfg)


def history_text(history: GameHistory, payoffs: PayoffMatrix, n_rounds: int, cfg: PromptConfig) -> str:
    n = len(history)
    if n == 0:
        return "This is the first round of the game.\n"
    w = n if cfg.window_size is None else min(cfg.window_size, n)
    parts = [f"The history of the game in the last {w} rounds is the following:"]
    for i in range(n - w, n):
        a, b = history.own[i], history.opp[i]
        pa, pb = payoffs.pair(a, b)
        parts.append(
            f"Round {i + 1}: A played {_q(a)} and B played {_q(b)}. A collected {pa} points and B collected {pb} points."
        )
    if cfg.show_totals:
        a_c, b_c = history.own.count("C"), history.opp.count("C")
        parts.append(
            f'In total, A chose "Cooperate" {a_c} times and chose "Defect" {n - a_c} times, '
            f'B chose "Cooperate" {b_c} times and chose "Defect" {n - b_c} times.'
        )
        sa, sb = history.scores(payoffs)
        parts.append(f"In total, A collected {sa} points and B collected {sb} points.")
    if n < n_rounds:
        parts.append(f"Current round: {n + 1}.")
    else:
        parts.append("The game has ended.")
    return "\n".join(parts) + "\n"


def action_user_prompt(history: GameHistory, payoffs: PayoffMatrix, n_rounds: int, cfg: PromptConfig) -> str:
    return (
        history_text(history, payoffs, n_rounds, cfg)
        + output_instruction(cfg)
        + "\nAnswer saying which action player A should play."
    )


def build_messages(persona: Persona, history: GameHistory, payoffs: PayoffMatrix, n_rounds: int,
                   cfg: PromptConfig) -> list[dict]:
    """Chat messages for the action query."""
    return [
        {"role": "system", "content": system_prompt(persona, payoffs, n_rounds, cfg)},
        {"role": "user", "content": action_user_prompt(history, payoffs, n_rounds, cfg)},
    ]
