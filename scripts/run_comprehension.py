"""Comprehension checks (the reference paper's questions) for every model of a config.

    python scripts/run_comprehension.py configs/main.yaml --models qwen3:1.7b gemma2:2b --out-name comprehension_paper
    # redo tables/figures from a saved answers.csv without querying the models again:
    python scripts/run_comprehension.py configs/main.yaml --out-name comprehension_paper --replot
"""
import argparse
from pathlib import Path

# pyrefly: ignore[missing-import]
import _path  # noqa: F401
from ipd.comprehension import comprehension_verdict, n_calls, run_comprehension, summarize_comprehension
from ipd.experiment import ExperimentConfig, ExperimentRunner
from ipd.plotting import plot_comprehension, savefig

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--n-states", type=int, default=50, help="random game states; every question is asked once per state")
ap.add_argument("--models", nargs="+", default=None, help="override the config's model list")
ap.add_argument("--out-name", default="comprehension", help="output sub-folder of the run directory")
ap.add_argument("--threshold", type=float, default=0.8, help="accuracy required on every paper label to pass")
ap.add_argument("--replot", action="store_true", help="recompute tables/plots from the saved answers.csv only")
args = ap.parse_args()

cfg = ExperimentConfig.from_yaml(args.config)
if args.models:
    cfg.models = args.models
out = Path(cfg.out_dir) / cfg.name / args.out_name

if args.replot:
    import pandas as pd
    df = pd.read_csv(out / "answers.csv")
    df["correct"] = df["correct"].astype(str) == "True"
else:
    runner = ExperimentRunner(cfg)
    baseline = [p for p in runner.personas.values() if p.is_baseline]  # comprehension is checked without persona
    players = [runner.make_player(m, p) for m in cfg.models for p in baseline]
    total = n_calls(len(players), args.n_states, cfg.n_rounds, cfg.prompt, players[0].payoffs, cfg.base_seed)
    print(f"{len(players)} model(s) x {args.n_states} states -> {total:,} LLM calls (n_rounds = {cfg.n_rounds})")
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None
    df = run_comprehension(players, n_states=args.n_states, n_rounds=cfg.n_rounds, seed=cfg.base_seed, progress=tqdm)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "answers.csv", index=False)

summ = summarize_comprehension(df)  # per paper label (as in the paper's figure)
summ.to_csv(out / "summary.csv", index=False)
summarize_comprehension(df, by=("model", "persona", "category", "label", "question")).to_csv(
    out / "summary_by_question.csv", index=False)
print(summarize_comprehension(df, by=("model", "persona", "category")).round(3).to_string(index=False))
print()
print(summ[["model", "persona", "category", "label", "accuracy", "ci_lb", "ci_ub", "n"]].round(3).to_string(index=False))
verdict = comprehension_verdict(df, args.threshold)
verdict.to_csv(out / "verdict.csv", index=False)
print(f"\nVerdict (every paper label >= {100 * args.threshold:.0f}%):")
print(verdict.round(2).to_string(index=False))
for persona, sub in summ.groupby("persona"):
    savefig(plot_comprehension(sub, hue="model"), out / f"comprehension_{persona}")
print(f"Saved to {out}")
