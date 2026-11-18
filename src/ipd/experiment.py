"""Experiment configuration and runner.

Design choices worth knowing about
----------------------------------
* **Paired design.** The seed of game ``g`` against opponent ``o`` depends only
  on ``(base_seed, o, g)``, *not* on the model or persona. URND(alpha) ignores
  the history, so it plays exactly the same move sequence against every
  model x persona. Persona effects can be tested with paired tests
  (game-by-game differences), which is much more powerful than comparing
  independent samples. See :func:`ipd.analysis.compare_to_baseline`.
* **Resumable.** Each condition (model, persona, opponent) is a JSONL file with
  one line per game. Re-running skips games already on disk, so you can stop
  the run at any time.
* **Everything is logged**: per-round raw answers (optional), number of
  attempts, invalid answers, the full config.
"""
from __future__ import annotations

import json
import re
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .game import DEFAULT_PAYOFFS, GameHistory
from .llm import LLMPlayer, OllamaBackend
from .personas import Persona, load_personas
from .prompts import PromptConfig
from .strategies import Strategy, UnfairRandom


# --------------------------------------------------------------------------- config
@dataclass
class ExperimentConfig:
    name: str
    models: list[str]
    personas: list[str]
    personas_file: str = "personas/personas.yaml"
    alphas: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    n_games: int = 10
    n_rounds: int = 100
    base_seed: int = 2026
    temperature: float = 0.7
    think: bool = False
    max_retries: int = 2
    prompt: PromptConfig = field(default_factory=PromptConfig)
    n_workers: int = 1  # parallel games; >1 needs OLLAMA_NUM_PARALLEL>1 on the server to help
    save_raw: bool = True
    out_dir: str = "results"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        data = yaml.safe_load(Path(path).read_text())
        data["prompt"] = PromptConfig(**data.get("prompt", {}))
        return cls(**data)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["prompt"] = self.prompt.to_dict()
        return d

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.name

    def opponent_specs(self) -> list[str]:
        """One URND(alpha) opponent per alpha, e.g. ``"URND:0.25"`` (also the file name of the condition)."""
        return [f"URND:{a:.2f}" for a in self.alphas]

    def n_llm_calls(self) -> int:
        """Lower bound on the number of LLM calls of the full run (no retries)."""
        return len(self.models) * len(self.personas) * len(self.opponent_specs()) * self.n_games * self.n_rounds


# --------------------------------------------------------------------------- helpers
def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.\-]+", "_", s)


def game_seed(base_seed: int, opponent_spec: str, game_idx: int) -> int:
    """Seed shared by all models/personas for a given (opponent, game) -> paired design."""
    ss = np.random.SeedSequence([base_seed, zlib.crc32(opponent_spec.encode()), game_idx])
    return int(ss.generate_state(1)[0] % (2**31 - 1))


def play_game(player, opponent: Strategy, n_rounds: int, seed: int, save_raw: bool = True) -> dict:
    """Play one game between ``player`` (an :class:`LLMPlayer` or any object with
    the same ``choose`` signature) and a scripted ``opponent``."""
    opp_rng = np.random.default_rng(seed)
    fallback_rng = np.random.default_rng(seed + 1)
    hist = GameHistory()
    raws, invalid, attempts = [], 0, 0
    t0 = time.time()
    for t in range(n_rounds):
        opp_move = opponent.next_move(hist.opp, hist.own, opp_rng)  # opponent's view: own=B, opp=A
        d = player.choose(hist, n_rounds, seed=(seed + 1_000_003 * (t + 1)) % (2**31 - 1),
                          fallback_rng=fallback_rng)
        hist.append(d.move, opp_move)
        invalid += not d.valid
        attempts += d.attempts
        if save_raw:
            raws.append(d.raw if not d.thinking else {"raw": d.raw, "thinking": d.thinking})
    score_a, score_b = hist.scores(getattr(player, "payoffs", DEFAULT_PAYOFFS))
    rec = {
        "n_rounds": n_rounds,
        "seed": seed,
        "llm_moves": "".join(hist.own),
        "opp_moves": "".join(hist.opp),
        "score_llm": score_a,
        "score_opp": score_b,
        "n_invalid": invalid,
        "n_attempts": attempts,
        "seconds": round(time.time() - t0, 2),
    }
    if save_raw:
        rec["raw"] = raws
    return rec


def _done_games(path: Path) -> set[int]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                done.add(json.loads(line)["game_idx"])
            except (json.JSONDecodeError, KeyError):
                pass  # half-written line from an interrupted run
    return done


# --------------------------------------------------------------------------- runner
class ExperimentRunner:
    def __init__(self, cfg: ExperimentConfig, personas: dict[str, Persona] | None = None):
        self.cfg = cfg
        self.personas = personas or load_personas(cfg.personas_file, cfg.personas)
        self.backend = OllamaBackend()
        self._lock = threading.Lock()

    #: settings that change how a game is played: a run directory must use one value for each.
    #: (models, personas, alphas and n_games may differ between configs writing to the same run.)
    FIXED_KEYS = ("n_rounds", "base_seed", "temperature", "think", "max_retries", "prompt")

    def check_consistent_with_existing_run(self) -> None:
        """Refuse to resume/extend a run with different game settings (would silently mix games)."""
        new = self.cfg.to_dict()
        for old_path in sorted(self.cfg.run_dir.glob("config*.yaml")):
            old = yaml.safe_load(old_path.read_text()) or {}
            diff = {k: (old.get(k), new[k]) for k in self.FIXED_KEYS if k in old and old.get(k) != new[k]}
            if diff:
                lines = "\n".join(f"  {k}: {a!r} (on disk)  vs  {b!r} (now)" for k, (a, b) in diff.items())
                raise ValueError(
                    f"{self.cfg.run_dir} already contains games played with different settings ({old_path.name}):\n"
                    f"{lines}\nUse a new `name:` in the config, or delete/rename the old run directory.")

    def condition_path(self, model: str, persona: str, opponent: str) -> Path:
        return self.cfg.run_dir / slug(model) / slug(persona) / f"{slug(opponent)}.jsonl"

    def make_player(self, model: str, persona: Persona) -> LLMPlayer:
        c = self.cfg
        return LLMPlayer(model=model, persona=persona, backend=self.backend, prompt_cfg=c.prompt,
                         temperature=c.temperature, think=c.think, max_retries=c.max_retries)

    def run(self, progress: bool = True) -> None:
        c = self.cfg
        c.run_dir.mkdir(parents=True, exist_ok=True)
        self.check_consistent_with_existing_run()
        # Save the config of every (re)start (config.yaml, config_1.yaml, ...) and the persona texts.
        k = 0
        while (c.run_dir / f"config{'' if k == 0 else f'_{k}'}.yaml").exists():
            k += 1
        (c.run_dir / f"config{'' if k == 0 else f'_{k}'}.yaml").write_text(yaml.safe_dump(c.to_dict(), sort_keys=False))
        (c.run_dir / "personas.yaml").write_text(
            yaml.safe_dump({"personas": [asdict(p) for p in self.personas.values()]}, sort_keys=False))

        jobs = []
        for model in c.models:
            for pname, persona in self.personas.items():
                for spec in c.opponent_specs():
                    path = self.condition_path(model, pname, spec)
                    done = _done_games(path)
                    jobs += [(model, persona, spec, g, path) for g in range(c.n_games) if g not in done]
        print(f"[{c.name}] {len(jobs)} games to play "
              f"(~{len(jobs) * c.n_rounds:,} LLM calls); results in {c.run_dir}")
        if not jobs:
            return

        bar = None
        if progress:
            try:
                from tqdm.auto import tqdm
                bar = tqdm(total=len(jobs), unit="game")
            except ImportError:
                pass

        def work(job):
            model, persona, spec, g, path = job
            opponent = UnfairRandom(float(spec.partition(":")[2]))
            rec = play_game(self.make_player(model, persona), opponent, c.n_rounds,
                            game_seed(c.base_seed, spec, g), save_raw=c.save_raw)
            meta = {"model": model, "persona": persona.name, "opponent": spec,
                    "alpha": opponent.alpha, "game_idx": g}
            line = json.dumps({**meta, **rec})
            with self._lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a") as f:
                    f.write(line + "\n")
            return meta

        if c.n_workers <= 1:
            for job in jobs:
                work(job)
                bar and bar.update(1)
        else:
            with ThreadPoolExecutor(c.n_workers) as ex:
                for fut in as_completed([ex.submit(work, j) for j in jobs]):
                    fut.result()
                    bar and bar.update(1)
        bar and bar.close()
