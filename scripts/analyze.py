"""Compute all tables and paper-style figures of a run.

    python scripts/analyze.py results/main
    python scripts/analyze.py results/main --sfem-method pooled     # robustness check of the SFEM figure
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import _path  # noqa: F401
import pandas as pd
import yaml
from ipd import analysis as A
from ipd import plotting as P
from ipd.metrics import NFRTE

ap = argparse.ArgumentParser()
ap.add_argument("run", help="run directory, e.g. results/main")
ap.add_argument("--out", default=None, help="output dir (default: <run>/analysis)")
ap.add_argument("--sfem-method", default="exact", choices=["exact", "pooled"],
                help="exact = per-game SFEM averaged over games (paper); pooled = one fit per condition")
args = ap.parse_args()

run = Path(args.run)
out = Path(args.out or run / "analysis")
out.mkdir(parents=True, exist_ok=True)

# persona order (baseline first) = order in the run's personas.yaml -> same colour for a persona in every figure
order = [p["name"] for p in yaml.safe_load((run / "personas.yaml").read_text())["personas"]]

games = A.add_game_metrics(A.load_games(run))
validity = A.validity_table(games)
validity.to_csv(out / "validity.csv", index=False)
print(validity.to_string(index=False))

# tables
coop = A.summarize(games, ["p_coop"])
prof = A.summarize(games, NFRTE)
sfem = A.sfem_table(games, method=args.sfem_method)  # alpha = 0 and 1 excluded (not identifiable)
mem1 = A.memory_one_table(games)
coop.to_csv(out / "coop_probability_vs_alpha.csv", index=False)
prof.to_csv(out / "behavioral_profile_vs_alpha.csv", index=False)
sfem.to_csv(out / f"sfem_{args.sfem_method}_vs_alpha.csv", index=False)
mem1.to_csv(out / "memory_one.csv", index=False)

# grey reference line: a uniformly random player against the same opponents
ref = A.add_game_metrics(A.reference_games(["RND"], alphas=sorted(games["alpha"].unique()), n_games=100,
                                           n_rounds=int(games["n_rounds"].max())))
ref_prof = A.summarize(ref, NFRTE)

# figures
P.savefig(P.plot_coop_vs_alpha(coop, order=order), out / "coop_vs_alpha")
P.savefig(P.plot_profile_vs_alpha(prof, order=order, reference=ref_prof), out / "profile_vs_alpha")
P.savefig(P.plot_sfem_vs_alpha(sfem, row_order=order), out / f"sfem_{args.sfem_method}_vs_alpha")
P.savefig(P.plot_memory_one(mem1, row_order=order, reference=A.MEMORY_ONE_REFERENCE), out / "memory_one")

# paired persona - baseline differences (per alpha, and pooled over alpha)
for metric in ["p_coop", *NFRTE]:
    d = A.compare_to_baseline(games, metric)
    d.to_csv(out / f"delta_vs_baseline_{metric}.csv", index=False)
    P.savefig(P.plot_delta_heatmap(d, row_order=order), out / f"delta_heatmap_{metric}")
pooled = [A.compare_to_baseline(games, m, by=("model",)) for m in ["p_coop", "score_llm", *NFRTE]]
pd.concat(pooled).to_csv(out / "delta_vs_baseline_pooled.csv", index=False)
print(f"Tables and figures saved to {out}")
