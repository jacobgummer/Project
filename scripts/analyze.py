"""All tables and figures of a run, saved to <run>/analysis.

    python scripts/analyze.py results/main
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

# pyrefly: ignore[missing-import]
import _path  # noqa: F401
import pandas as pd
import yaml
from ipd import analysis as A
from ipd import plotting as P
from ipd.metrics import NFRTE

parser = argparse.ArgumentParser()
parser.add_argument("run", help="run directory, e.g. results/main")
args = parser.parse_args()

run = Path(args.run)
out = run / "analysis"
out.mkdir(exist_ok=True)
personas = [p["name"] for p in yaml.safe_load((run / "personas.yaml").read_text())["personas"]]

games = A.load_games(run)
validity = A.validity_table(games)
validity.to_csv(out / "validity.csv", index=False)
print(validity.to_string(index=False))

coop = A.summarize(games, ["p_coop"])
profile = A.summarize(games, NFRTE)
sfem = A.sfem_table(games)
memory_one = A.memory_one_table(games)
coop.to_csv(out / "coop_probability_vs_alpha.csv", index=False)
profile.to_csv(out / "behavioral_profile_vs_alpha.csv", index=False)
sfem.to_csv(out / "sfem_vs_alpha.csv", index=False)
memory_one.to_csv(out / "memory_one.csv", index=False)

random_player = A.random_player_games(sorted(games["alpha"].unique()), n_rounds=int(games["n_rounds"].max()))
reference = A.summarize(random_player, NFRTE, by=["model", "alpha"])

P.savefig(P.plot_vs_alpha(coop, ["p_coop"], personas), out / "coop_vs_alpha")
P.savefig(P.plot_vs_alpha(profile, NFRTE, personas, reference), out / "profile_vs_alpha")
P.savefig(P.plot_sfem(sfem, personas), out / "sfem_vs_alpha")
P.savefig(P.plot_memory_one(memory_one, personas, A.MEMORY_ONE_REFERENCE), out / "memory_one")

pooled = []
for metric in ["p_coop", *NFRTE]:
    diffs = A.compare_to_baseline(games, metric)
    diffs.to_csv(out / f"delta_vs_baseline_{metric}.csv", index=False)
    P.savefig(P.plot_delta_heatmap(diffs, personas), out / f"delta_heatmap_{metric}")
    pooled.append(A.compare_to_baseline(games, metric, by=["model"]))  # all alphas together
pd.concat(pooled).to_csv(out / "delta_vs_baseline_pooled.csv", index=False)
print(f"Saved to {out}")
