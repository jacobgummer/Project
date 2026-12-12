"""An LLM (served locally by Ollama) playing as player A."""
import re
from dataclasses import dataclass

import numpy as np

from .prompts import PromptConfig, action_messages

# For output_mode "json": Ollama's structured outputs force the answer into this format.
ACTION_SCHEMA = {
    "type": "object",
    "properties": {"action": {"type": "string", "enum": ["Cooperate", "Defect"]}},
    "required": ["action"],
}


def parse_move(text: str) -> str | None:
    """"C" or "D" from an answer such as 'Defect', '**Cooperate**.' or '{"action": "Defect"}'.
    None if the answer contains no action word or both."""
    found = set(re.findall(r"cooperate|defect", text.lower()))
    if len(found) != 1:
        return None
    return "C" if found == {"cooperate"} else "D"


@dataclass
class Decision:
    """The LLM's move in one round, and how it was obtained."""

    move: str
    valid: bool  # False: no parsable answer, the move was drawn at random
    attempts: int
    raw: str  # the model's last answer


class LLMPlayer:
    """An LLM served by Ollama, playing as player A with a given persona."""

    def __init__(self, model: str, persona: str, prompt_cfg: PromptConfig, temperature: float = 0.7,
                 think: bool = False, max_retries: int = 2):
        """``persona`` is the persona description ("" = no persona); ``max_retries`` = extra attempts
        after an unparsable answer."""
        from ollama import Client  # imported here so the analysis code also works without ollama

        self.client = Client()
        self.model = model
        self.persona = persona  # persona description, "" = no persona
        self.prompt_cfg = prompt_cfg
        self.temperature = temperature
        self.think = think  # qwen3 is a reasoning model: thinking is switched off in our runs
        self.max_retries = max_retries

    def ask(self, messages: list[dict], seed: int, schema: dict | None = None, max_tokens: int = 32) -> str:
        """Send one chat request and return the answer text. ``seed`` makes the sampling
        reproducible; ``schema`` (optional) forces a JSON format; ``max_tokens`` limits the answer."""
        options = {"temperature": self.temperature, "num_predict": 8192 if self.think else max_tokens, "seed": seed}
        r = self.client.chat(model=self.model, messages=messages, think=self.think, options=options,
                             keep_alive="10m", format=schema)
        return (r.message.content or "").strip()

    def choose(self, own: str, opp: str, n_rounds: int, seed: int, rng: np.random.Generator) -> Decision:
        """Next move given the game so far (``own`` = A's moves, ``opp`` = B's moves).
        Unparsable answers are retried with a new seed; if every attempt fails, the move is drawn
        with ``rng`` and flagged as invalid (counted in the analysis)."""
        messages = action_messages(self.persona, own, opp, n_rounds, self.prompt_cfg)
        schema = ACTION_SCHEMA if self.prompt_cfg.output_mode == "json" else None
        for attempt in range(self.max_retries + 1):
            raw = self.ask(messages, seed + 7919 * attempt, schema)
            move = parse_move(raw)
            if move:
                return Decision(move, True, attempt + 1, raw)
        return Decision("C" if rng.random() < 0.5 else "D", False, self.max_retries + 1, raw)
