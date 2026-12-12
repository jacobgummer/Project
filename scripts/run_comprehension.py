"""Comprehension check (the paper's questions) for the models of a config, without persona.

    python scripts/run_comprehension.py configs/main.yaml --out-name comprehension_paper
    python scripts/run_comprehension.py configs/main.yaml --out-name comprehension_paper --replot   # no LLM calls
"""
import argparse

# pyrefly: ignore[missing-import]
import _path  # noqa: F401
import pandas as pd
from ipd.comprehension import run_comprehension, summarize_comprehension, verdict
from ipd.experiment import Config, make_player
from ipd.plotting import plot_comprehension, savefig

parser = argparse.ArgumentParser()
parser.add_argument("config")
parser.add_argument("--n-states", type=int, default=50, help="number of random game states")
parser.add_argument("--models", nargs="+", help="instead of the models of the config")
parser.add_argument("--out-name", default="comprehension")
parser.add_argument("--replot", action="store_true", help="only redo tables and figure from answers.csv")
args = parser.parse_args()

cfg = Config.from_yaml(args.config)
out = cfg.run_dir / args.out_name
if args.replot:
    answers = pd.read_csv(out / "answers.csv")
else:
    players = {m: make_player(cfg, m, persona="") for m in (args.models or cfg.models)}
    answers = run_comprehension(players, args.n_states, cfg.n_rounds, cfg.prompt, cfg.base_seed)
    out.mkdir(parents=True, exist_ok=True)
    answers.to_csv(out / "answers.csv", index=False)

summary = summarize_comprehension(answers)
summary.to_csv(out / "summary.csv", index=False)
print(summary.round(3).to_string(index=False))
result = verdict(answers)
result.to_csv(out / "verdict.csv", index=False)
print("\nEvery label >= 80% accuracy?\n" + result.round(2).to_string(index=False))
savefig(plot_comprehension(summary), out / "comprehension")
