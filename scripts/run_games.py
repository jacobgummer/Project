"""Play all the games of an experiment (resumable: re-run the same command after an interruption).

    python scripts/run_games.py configs/main.yaml
    python scripts/run_games.py configs/main.yaml --dry-run    # only print the number of LLM calls
"""
import argparse

# pyrefly: ignore[missing-import]
import _path  # noqa: F401
from ipd.experiment import Config, run_experiment

parser = argparse.ArgumentParser()
parser.add_argument("config")
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

cfg = Config.from_yaml(args.config)
if args.dry_run:
    print(f"{len(cfg.models)} models x {len(cfg.personas)} personas x {len(cfg.alphas)} alphas x {cfg.n_games} games "
          f"x {cfg.n_rounds} rounds = {cfg.n_llm_calls():,} LLM calls")
else:
    run_experiment(cfg)
