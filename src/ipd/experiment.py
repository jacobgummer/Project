"""Running the games: configuration, one game, and the whole (resumable) experiment.

Results are written to ``<out_dir>/<name>/<model>/<persona>/URND_<alpha>.jsonl``,
one line per game. Re-running skips the games already on disk.
"""
import json
import re
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from .game import scores
from .llm import LLMPlayer
from .prompts import PromptConfig
from .strategies import urnd


@dataclass
class Config:
    """Settings of one experiment, read from a YAML file in ``configs/``."""

    name: str
    models: list[str]
    personas: list[str]
    personas_file: str = "personas/personas.yaml"
    alphas: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    n_games: int = 10
    n_rounds: int = 50
    base_seed: int = 2026
    temperature: float = 0.7
    think: bool = False
    max_retries: int = 2
    prompt: PromptConfig = field(default_factory=PromptConfig)
    n_workers: int = 1  # games played in parallel (needs OLLAMA_NUM_PARALLEL >= n_workers)
    out_dir: str = "results"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Read a config file; keys that are missing get the defaults above."""
        data = yaml.safe_load(Path(path).read_text())
        data["prompt"] = PromptConfig(**data.get("prompt", {}))
        return cls(**data)

    @property
    def run_dir(self) -> Path:
        """Folder of this experiment's results, e.g. results/main."""
        return Path(self.out_dir) / self.name

    def n_llm_calls(self) -> int:
        """Number of LLM calls of the whole experiment (without retries)."""
        return len(self.models) * len(self.personas) * len(self.alphas) * self.n_games * self.n_rounds


def load_personas(path: str | Path, names: list[str]) -> dict[str, str]:
    """{persona name: description} for the given names, in that order."""
    data = yaml.safe_load(Path(path).read_text())
    descriptions = {p["name"]: (p.get("description") or "").strip() for p in data["personas"]}
    return {n: descriptions[n] for n in names}


def game_seed(base_seed: int, alpha: float, game_idx: int) -> int:
    """Seed of game ``game_idx`` against URND(alpha). It does not depend on the model or the persona,
    so every model x persona faces exactly the same opponent moves."""
    opponent = f"URND:{alpha:.2f}"
    ss = np.random.SeedSequence([base_seed, zlib.crc32(opponent.encode()), game_idx])
    return int(ss.generate_state(1)[0] % (2**31 - 1))


def play_game(player: LLMPlayer, alpha: float, n_rounds: int, seed: int) -> dict:
    """One game of the LLM (player A) against URND(alpha) (player B). ``seed`` fixes the opponent's
    moves and the LLM's sampling. Returns the record saved as one line of the JSONL file."""
    opp_rng = np.random.default_rng(seed)  # the opponent's moves
    fallback_rng = np.random.default_rng(seed + 1)  # random moves for unparsable answers
    own = opp = ""
    raws, n_invalid, n_attempts = [], 0, 0
    start = time.time()
    for t in range(n_rounds):
        opp_move = urnd(alpha, opp_rng)
        d = player.choose(own, opp, n_rounds, seed=(seed + 1_000_003 * (t + 1)) % (2**31 - 1), rng=fallback_rng)
        own += d.move
        opp += opp_move
        raws.append(d.raw)
        n_invalid += not d.valid
        n_attempts += d.attempts
    score_llm, score_opp = scores(own, opp)
    return {"n_rounds": n_rounds, "seed": seed, "llm_moves": own, "opp_moves": opp,
            "score_llm": score_llm, "score_opp": score_opp, "n_invalid": n_invalid,
            "n_attempts": n_attempts, "seconds": round(time.time() - start, 2), "raw": raws}


def slug(s: str) -> str:
    """A string usable as a folder name, e.g. "qwen3:1.7b" -> "qwen3_1.7b"."""
    return re.sub(r"[^A-Za-z0-9.\-]+", "_", s)


def games_on_disk(path: Path) -> set[int]:
    """Indices of the games already saved in a results file (to resume a run)."""
    if not path.exists():
        return set()
    return {json.loads(line)["game_idx"] for line in path.read_text().splitlines() if line.strip()}


def make_player(cfg: Config, model: str, persona: str) -> LLMPlayer:
    """An LLM player with the settings of ``cfg``; ``persona`` is the persona description."""
    return LLMPlayer(model, persona, cfg.prompt, cfg.temperature, cfg.think, cfg.max_retries)


def run_experiment(cfg: Config) -> None:
    """Play every game of the config that is not on disk yet, ``cfg.n_workers`` games at a time,
    and append each finished game to its JSONL file."""
    personas = load_personas(cfg.personas_file, cfg.personas)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    (cfg.run_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))
    (cfg.run_dir / "personas.yaml").write_text(yaml.safe_dump(
        {"personas": [{"name": n, "description": d} for n, d in personas.items()]}, sort_keys=False))

    jobs = []  # (model, persona, alpha, game index, output file)
    for model in cfg.models:
        for persona in personas:
            for alpha in cfg.alphas:
                path = cfg.run_dir / slug(model) / persona / f"URND_{alpha:.2f}.jsonl"
                done = games_on_disk(path)
                jobs += [(model, persona, alpha, g, path) for g in range(cfg.n_games) if g not in done]
    print(f"[{cfg.name}] {len(jobs)} games to play; results in {cfg.run_dir}")
    if not jobs:
        return

    lock = threading.Lock()

    def play(job: tuple[str, str, float, int, Path]) -> None:
        """Play one game and save it (the lock stops two threads writing to a file at once)."""
        model, persona, alpha, g, path = job
        record = play_game(make_player(cfg, model, personas[persona]), alpha, cfg.n_rounds,
                           game_seed(cfg.base_seed, alpha, g))
        line = json.dumps({"model": model, "persona": persona, "opponent": f"URND:{alpha:.2f}",
                           "alpha": alpha, "game_idx": g, **record})
        with lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as f:
                f.write(line + "\n")

    with ThreadPoolExecutor(cfg.n_workers) as pool:
        list(tqdm(pool.map(play, jobs), total=len(jobs), unit="game"))
