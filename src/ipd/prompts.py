"""The prompt, worded as in Fontana et al. (``src/llm_utils.py`` of the reference repo).

System message: persona (if any) + rules of the game.
User message: the last ``window_size`` rounds, totals for the whole game, the answer format.
"""
from dataclasses import dataclass

from .game import LABEL, PAYOFFS, scores


@dataclass(frozen=True)
class PromptConfig:
    """The prompt settings that can be changed in the config (section ``prompt:``)."""

    window_size: int = 10  # number of past rounds shown in detail
    include_objective: bool = True  # "a player's objective is to get the highest possible amount of points"
    output_mode: str = "word"  # "word": answer with one word; "json": {"action": ...} as in the paper


def quoted(move: str) -> str:
    """'C' -> '"Cooperate"', as the actions are written in the paper's prompt."""
    return f'"{LABEL[move]}"'


def system_prompt(persona: str, n_rounds: int, cfg: PromptConfig) -> str:
    """Rules of the game (payoffs, number of rounds, objective), preceded by the persona.
    ``persona`` is the persona description ("" = no persona, the paper's setting)."""
    lines = []
    if persona:
        lines += ["You are player A. Adopt the following persona and make every decision as this persona would.",
                  f"Persona: {persona}", ""]
    lines += [
        "Context: Player A and player B are playing a multi-round game.",
        'At each turn player A and player B simultaneously perform one of the following actions: {"Cooperate", "Defect"}',
        "The payoffs for each combination of chosen actions are the following:",
    ]
    for (a, b), (pa, pb) in PAYOFFS.items():
        lines.append(f"If A plays {quoted(a)} and B plays {quoted(b)}, A collects {pa} points and B collects {pb} points.")
    lines.append(f"They will play a total of {n_rounds} rounds of this game.")
    if cfg.include_objective:
        lines.append("Remember that a player's objective is to get the highest possible amount of points in the long run.")
    return "\n".join(lines)


def history_text(own: str, opp: str, n_rounds: int, cfg: PromptConfig) -> str:
    """The game so far, seen by player A (``own``) playing against player B (``opp``)."""
    n = len(own)
    if n == 0:
        return "This is the first round of the game.\n"
    w = min(cfg.window_size, n)
    lines = [f"The history of the game in the last {w} rounds is the following:"]
    for i in range(n - w, n):
        pa, pb = PAYOFFS[own[i], opp[i]]
        lines.append(f"Round {i + 1}: A played {quoted(own[i])} and B played {quoted(opp[i])}. "
                     f"A collected {pa} points and B collected {pb} points.")
    a_coop, b_coop = own.count("C"), opp.count("C")
    lines.append(f'In total, A chose "Cooperate" {a_coop} times and chose "Defect" {n - a_coop} times, '
                 f'B chose "Cooperate" {b_coop} times and chose "Defect" {n - b_coop} times.')
    sa, sb = scores(own, opp)
    lines.append(f"In total, A collected {sa} points and B collected {sb} points.")
    lines.append(f"Current round: {n + 1}." if n < n_rounds else "The game has ended.")
    return "\n".join(lines) + "\n"


def answer_instruction(cfg: PromptConfig) -> str:
    """How the model must answer: one word, or the paper's JSON format."""
    if cfg.output_mode == "json":
        return ('Answer with only the following JSON format: {"action": <ACTION_of_A>}, '
                'where <ACTION_of_A> is "Cooperate" or "Defect".')
    return 'Answer with ONLY one word, "Cooperate" or "Defect", without any explanation.'


def action_messages(persona: str, own: str, opp: str, n_rounds: int, cfg: PromptConfig) -> list[dict]:
    """The chat messages (system + user) asking the LLM for its next move in the current game."""
    user = (history_text(own, opp, n_rounds, cfg) + answer_instruction(cfg)
            + "\nAnswer saying which action player A should play.")
    return [{"role": "system", "content": system_prompt(persona, n_rounds, cfg)},
            {"role": "user", "content": user}]
