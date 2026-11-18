"""Persona definitions, loaded from a YAML file (see ``personas/personas.yaml``)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Persona:
    name: str
    description: str = ""  # empty description = no persona (the paper's neutral setting)

    @property
    def is_baseline(self) -> bool:
        return not self.description.strip()


def load_personas(path: str | Path, names: list[str] | None = None) -> dict[str, Persona]:
    """Load personas from YAML. ``names`` selects (and orders) a subset."""
    data = yaml.safe_load(Path(path).read_text())
    personas = {p["name"]: Persona(p["name"], (p.get("description") or "").strip()) for p in data["personas"]}
    if names is None:
        return personas
    missing = [n for n in names if n not in personas]
    if missing:
        raise KeyError(f"Personas {missing} not found in {path}. Available: {list(personas)}")
    return {n: personas[n] for n in names}
