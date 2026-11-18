"""Run (or resume) an IPD experiment.

    python scripts/run_games.py configs/pilot.yaml
    python scripts/run_games.py configs/main.yaml --dry-run
"""
import argparse

# pyrefly: ignore[missing-import]
import _path  # noqa: F401
from ipd.experiment import ExperimentConfig, ExperimentRunner

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--dry-run", action="store_true", help="print the size of the run and a time estimate, then exit")
ap.add_argument("--sec-per-call", type=float, default=1.1,
                help="seconds per LLM call for the estimate (pilot: ~0.7 qwen3:1.7b, ~1.6 gemma2:2b)")
args = ap.parse_args()

cfg = ExperimentConfig.from_yaml(args.config)
if args.dry_run:
    n = cfg.n_llm_calls()
    print(f"{cfg.name}: {len(cfg.models)} models x {len(cfg.personas)} personas x {len(cfg.opponent_specs())} opponents "
          f"x {cfg.n_games} games x {cfg.n_rounds} rounds = {n:,} LLM calls in total")
    h = n * args.sec_per_call / 3600
    print(f"  at {args.sec_per_call:.2f} s/call: ~{h:.1f} h with 1 worker"
          + (f"; with {cfg.n_workers} workers somewhere between {h / cfg.n_workers:.1f} h and {h:.1f} h "
             f"(depends on how well your machine runs requests in parallel)" if cfg.n_workers > 1 else ""))
else:
    ExperimentRunner(cfg).run()
