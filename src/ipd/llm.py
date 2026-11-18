"""LLM interface: :class:`OllamaBackend` (a local Ollama server) and
:class:`LLMPlayer`, which turns a game state into a move.

Answer format (``PromptConfig.output_mode``)
--------------------------------------------
* ``"word"`` (main run): the model answers with one word, "Cooperate" or "Defect".
* ``"json"`` (pilot): the paper's ``{"action": ...}`` format, enforced by Ollama's
  *structured outputs* (``format=<JSON schema>``). gemma2:2b defects almost always
  in this format, which is why the main run uses ``"word"``
  (see ``scripts/diagnose_choice.py``).

Unparsable answers are retried with a new seed; if all retries fail the move is
drawn at random **and flagged** (``valid=False``), never silently mapped to
"Defect" as in the reference code.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .game import DEFAULT_PAYOFFS, GameHistory, Move, PayoffMatrix
from .personas import Persona
from .prompts import PromptConfig, build_messages

ACTION_SCHEMA: dict = {
    "type": "object",
    "properties": {"action": {"type": "string", "enum": ["Cooperate", "Defect"]}},
    "required": ["action"],
}


# --------------------------------------------------------------------------- backends
@dataclass
class ChatResult:
    content: str
    thinking: str = ""


class OllamaBackend:
    """Calls a local Ollama server (``ollama serve``)."""

    def __init__(self, keep_alive: str = "10m"):
        from ollama import Client  # imported lazily so the analysis code works without ollama

        self.client = Client()
        self.keep_alive = keep_alive

    def chat(self, model: str, messages: list[dict], *, schema: dict | None, think: bool,
             options: dict[str, Any]) -> ChatResult:
        kwargs: dict[str, Any] = dict(model=model, messages=messages, think=think, options=options,
                                      keep_alive=self.keep_alive)
        if schema is not None:
            kwargs["format"] = schema
        r = self.client.chat(**kwargs)
        return ChatResult((r.message.content or "").strip(), (getattr(r.message, "thinking", None) or "").strip())


# --------------------------------------------------------------------------- parsing
_STRICT = re.compile(
    r"(?:action|move|choice)?\s*[:\-]?\s*[\*\"'\(\[\{]*(COOPERATE|DEFECT|C|D)[\*\"'\)\]\}\.\!\s]*",
    flags=re.IGNORECASE,
)


def parse_move(text: str) -> Move | None:
    """Extract the move from a model answer (JSON or bare word). ``None`` if ambiguous."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not cleaned:
        return None
    # 1. JSON object anywhere in the text
    for m in re.finditer(r"\{[^{}]*\}", cleaned):
        try:
            val = str(json.loads(m.group(0)).get("action", "")).strip().upper()
        except (json.JSONDecodeError, AttributeError):
            continue
        if val in ("COOPERATE", "C"):
            return "C"
        if val in ("DEFECT", "D"):
            return "D"
    # 2. bare (lightly decorated) word
    m = _STRICT.fullmatch(cleaned)
    if m:
        return "C" if m.group(1).upper() in ("C", "COOPERATE") else "D"
    # 3. short answer whose first/last word is the action, and only one action word present
    words = re.findall(r"[A-Za-z]+", cleaned.upper())
    if 0 < len(words) <= 4:
        found = {w for w in words if w in ("COOPERATE", "DEFECT")}
        if len(found) == 1:
            return "C" if found.pop() == "COOPERATE" else "D"
    return None


# --------------------------------------------------------------------------- player
@dataclass
class Decision:
    move: Move
    valid: bool  # False -> fallback random move
    attempts: int
    raw: str
    thinking: str = ""


@dataclass
class LLMPlayer:
    """An LLM (``model``) playing as player A with a given persona."""

    model: str
    persona: Persona
    backend: OllamaBackend
    prompt_cfg: PromptConfig = field(default_factory=PromptConfig)
    payoffs: PayoffMatrix = DEFAULT_PAYOFFS
    temperature: float = 0.7  # paper: 0.7
    think: bool = False
    max_retries: int = 2
    num_predict: int | None = None  # max new tokens; None -> 32 (8192 with thinking)

    def query(self, messages: list[dict], schema: dict | None, seed: int) -> ChatResult:
        num_predict = self.num_predict or (8192 if self.think else 32)
        options = {"temperature": self.temperature, "num_predict": num_predict, "seed": int(seed)}
        return self.backend.chat(self.model, messages, schema=schema, think=self.think, options=options)

    def choose(self, history: GameHistory, n_rounds: int, seed: int, fallback_rng: np.random.Generator) -> Decision:
        messages = build_messages(self.persona, history, self.payoffs, n_rounds, self.prompt_cfg)
        schema = ACTION_SCHEMA if self.prompt_cfg.output_mode == "json" else None
        raw, thinking = "", ""
        for attempt in range(1, self.max_retries + 2):
            res = self.query(messages, schema, seed + 7919 * (attempt - 1))
            raw, thinking = res.content, res.thinking
            move = parse_move(raw)
            if move is not None:
                return Decision(move, True, attempt, raw, thinking)
        move: Move = "C" if fallback_rng.random() < 0.5 else "D"
        return Decision(move, False, self.max_retries + 1, raw, thinking)
