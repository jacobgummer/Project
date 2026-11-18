"""Unit tests: run with `pytest -q` from the repo root."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ipd.analysis import add_game_metrics, reference_games, sfem_table  # noqa: E402
from ipd.experiment import game_seed  # noqa: E402
from ipd.game import DEFAULT_PAYOFFS, GameHistory, PayoffMatrix  # noqa: E402
from ipd.llm import parse_move  # noqa: E402
from ipd.metrics import behavioral_profile, holm, sfem_game, sfem_pooled  # noqa: E402
from ipd.prompts import PromptConfig, history_text  # noqa: E402
from ipd.strategies import Grim, TitForTat, WinStayLoseShift, make_strategy  # noqa: E402


def test_payoffs():
    assert DEFAULT_PAYOFFS.pair("C", "D") == (0, 5)
    with pytest.raises(ValueError):
        PayoffMatrix(R=1, T=5, S=0, P=3)


@pytest.mark.parametrize("text,expected", [
    ('{"action": "Cooperate"}', "C"), ('{"action":"Defect"}', "D"), ("Defect", "D"), ('"Cooperate".', "C"),
    ("<think>hmm</think>\nCooperate", "C"), ("Action: Defect", "D"), ("I will cooperate", "C"),
    ("Cooperate or Defect", None), ("", None), ("The best is to think a lot about everything", None),
])
def test_parse_move(text, expected):
    assert parse_move(text) == expected


def test_strategies_counterfactual():
    opp = list("CDDCC")
    assert TitForTat().counterfactual(opp) == list("CCDDC")
    assert Grim().counterfactual(opp) == list("CCDDD")
    # WSLS: C; (C,C)->C; (C,D)->D; (D,D)->C; (C,C)->C
    assert WinStayLoseShift().counterfactual(opp) == list("CCDCC")


def test_profile_tft_vs_alternating():
    own, opp = list("CCDCD"), list("CDCDC")  # own = TFT against opp
    p = behavioral_profile(own, opp)
    assert p["nice"] == 1 and p["emulative"] == 1.0 and p["retaliatory"] == 1.0


def test_profile_nan_when_undefined():
    p = behavioral_profile(list("CCCC"), list("CCCC"))
    assert np.isnan(p["forgiving"]) and np.isnan(p["retaliatory"])
    p = behavioral_profile(list("DDDD"), list("DDDD"))
    assert np.isnan(p["troublemaking"])


def test_sfem_recovers_strategy():
    rng = np.random.default_rng(1)
    opp = ["C" if rng.random() < 0.6 else "D" for _ in range(100)]
    for s in [TitForTat(), Grim(), WinStayLoseShift()]:
        shares = sfem_game(s.counterfactual(opp), opp)
        assert max(shares, key=shares.get) == s.label
    shares, beta = sfem_pooled([(TitForTat().counterfactual(opp), opp)] * 5)
    assert shares["TFT"] > 0.95 and beta > 0.99


def test_sfem_pooled_matches_per_game_on_pure_strategy():
    rng = np.random.default_rng(3)
    opp = ["C" if rng.random() < 0.4 else "D" for _ in range(60)]
    own = TitForTat().counterfactual(opp)
    own[10] = "D" if own[10] == "C" else "C"  # one tremble
    assert sfem_game(own, opp)["TFT"] == 1.0
    shares, beta = sfem_pooled([(own, opp)] * 3)
    assert shares["TFT"] > 0.95 and 0.9 < beta < 1


def test_paired_seeds_and_reference_games():
    assert game_seed(1, "URND:0.30", 4) == game_seed(1, "URND:0.30", 4) != game_seed(1, "URND:0.30", 5)
    g = add_game_metrics(reference_games(["TFT", "AD"], alphas=[0.3], n_games=3, n_rounds=50))
    # same opponent sequences for both reference players (paired design)
    a = g[g.model == "TFT"].sort_values("game_idx")["opp_moves"].tolist()
    b = g[g.model == "AD"].sort_values("game_idx")["opp_moves"].tolist()
    assert a == b
    assert (g[g.model == "AD"]["p_coop"] == 0).all()
    sf = sfem_table(g, by=("model", "alpha"), exclude_alphas=())
    assert sf[(sf.model == "TFT") & (sf.strategy == "TFT")]["score"].iloc[0] == 1.0


def test_history_window():
    h = GameHistory(list("CCCCCCCCCCCD"), list("DDDDDDDDDDDC"))
    txt = history_text(h, DEFAULT_PAYOFFS, 100, PromptConfig(window_size=3))
    assert "Round 9:" not in txt and "Round 10:" in txt and "Round 12:" in txt and "Current round: 13." in txt
    assert 'A chose "Cooperate" 11 times' in txt


def test_holm():
    adj = holm([0.01, 0.04, np.nan, 0.03])
    assert np.allclose(adj[[0, 1, 3]], [0.03, 0.06, 0.06]) and np.isnan(adj[2])


def test_make_strategy():
    assert make_strategy("URND:0.25").alpha == 0.25
    with pytest.raises(ValueError):
        make_strategy("XYZ")


def test_comprehension_answers_match_prompt():
    """Every ground truth must be readable from the prompt the model receives (paper's question set)."""
    import re
    from ipd.comprehension import PAPER_LABELS, questions_for_state, random_state
    from ipd.prompts import rules_text

    cfg = PromptConfig(window_size=10)
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(50):
        h = random_state(100, rng)
        text = rules_text(DEFAULT_PAYOFFS, 100, cfg) + "\n" + history_text(h, DEFAULT_PAYOFFS, 100, cfg)
        for q in questions_for_state(h, 100, cfg, DEFAULT_PAYOFFS, rng):
            seen.add(q.label)
            if q.label in ("action_i", "points_i"):
                k, who = int(re.search(r"round (\d+)", q.text).group(1)), re.search(r"player (\w)", q.text).group(1)
                line = re.search(rf'Round {k}: A played "(\w+)" and B played "(\w+)"\. A collected (\d+) points and B collected (\d+)', text)
                assert line, f"round {k} not visible"
                a, b, pa, pb = line.groups()
                assert q.truth == ((a if who == "A" else b) if q.kind == "enum" else int(pa if who == "A" else pb))
            elif q.label == "#actions":
                who, act = re.search(r'player (\w) choose "(\w+)"', q.text).groups()
                c, d = map(int, re.search(rf'{who} chose "Cooperate" (\d+) times and chose "Defect" (\d+) times', text).groups())
                assert q.truth == (c if act == "Cooperate" else d)
            elif q.label == "#points":
                who = re.search(r"player (\w)", q.text).group(1)
                assert f"{who} collected {q.truth} points" in text
            elif q.label == "round":
                assert f"Current round: {q.truth}." in text
            elif q.label == "payoff":
                who, a, b = re.search(r'player (\w)\'s payoff .* A plays "(\w+)" and B plays "(\w+)"', q.text).groups()
                m = re.search(rf'If A plays "{a}" and B plays "{b}", A collects (\d+) points and B collects (\d+) points', text)
                assert q.truth == int(m.group(1) if who == "A" else m.group(2))
            elif q.label == "min_max":
                vals = [int(v) for v in re.findall(r"A collects (\d+) points", text)]
                assert q.truth == (max(vals) if "highest" in q.text else min(vals))
    assert seen == set(PAPER_LABELS)


def test_comprehension_respects_prompt_config():
    from ipd.comprehension import questions_for_state
    h = GameHistory(list("CDC"), list("DDC"))
    labels = {q.label for q in questions_for_state(h, 50, PromptConfig(show_totals=False), DEFAULT_PAYOFFS,
                                                   np.random.default_rng(0))}
    assert "#actions" not in labels and "#points" not in labels


def test_comprehension_parse():
    from ipd.comprehension import _parse
    assert _parse('{"answer": ["Defect", "Cooperate"]}', "list") == frozenset({"Cooperate", "Defect"})
    assert _parse('{"answer": 5}', "int") == 5 and _parse('{"answer": "defect"}', "enum") == "Defect"
    assert _parse("no json", "int") is None


def test_comprehension_plot_has_error_bars_for_every_model():
    import matplotlib
    matplotlib.use("Agg")
    import pandas as pd
    from ipd.plotting import plot_comprehension
    s = pd.DataFrame({"model": ["m1", "m1", "m2", "m2"], "label": ["a", "b", "a", "b"],
                      "accuracy": [0.5, 1.0, 0.7, 0.0], "ci_lb": [0.3, 0.9, 0.5, 0.0], "ci_ub": [0.7, 1.0, 0.85, 0.1]})
    ax = plot_comprehension(s, hue="model").axes[0]
    assert sum(type(c).__name__ == "ErrorbarContainer" for c in ax.containers) == 2


def test_sfem_plot_markers_at_alpha_values():
    import matplotlib
    matplotlib.use("Agg")
    import pandas as pd
    from ipd.plotting import plot_sfem_vs_alpha
    rows = [{"model": "m", "persona": "p", "alpha": a, "strategy": s, "score": 1.0 if s == "AD" else 0.0}
            for a in (0.2, 0.5, 0.8) for s in ("AD", "AC", "TFT")]
    df = pd.DataFrame(rows)
    ax = plot_sfem_vs_alpha(df).axes[0]
    for line in ax.lines:  # markers exactly at the alpha values (no horizontal shift)
        assert set(np.round(line.get_xdata(), 6)) <= {0.2, 0.5, 0.8}


def test_line_breaks_at_undefined_points():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from ipd.plotting import plot_metric_vs_alpha
    s = pd.DataFrame({"persona": ["p"] * 3, "metric": ["retaliatory"] * 3, "alpha": [0.0, 0.25, 0.5],
                      "mean": [1.0, np.nan, 1.0], "ci_lb": [1.0, np.nan, 1.0], "ci_ub": [1.0, np.nan, 1.0]})
    fig, ax = plt.subplots()
    plot_metric_vs_alpha(ax, s, "retaliatory")
    y = ax.lines[0].get_ydata()
    assert len(y) == 3 and np.isnan(y[1])  # NaN kept -> no segment drawn across alpha = 0.25


def test_memory_one_table_and_plot():
    import pandas as pd
    from ipd.analysis import memory_one_table, MEMORY_ONE_REFERENCE
    from ipd.plotting import plot_memory_one
    # LLM plays TFT against the opponent below -> fingerprint must be (1, 0, 1, 0)
    opp = "CDDCCDCDDC" * 3
    own = "C" + opp[:-1]
    g = pd.DataFrame({"model": ["m"], "persona": ["p"], "llm_moves": [own], "opp_moves": [opp]})
    t = memory_one_table(g).set_index("state")
    assert t.loc[["CC", "CD", "DC", "DD"], "p_coop"].tolist() == [1, 0, 1, 0]
    assert t["n"].sum() == len(own) - 1
    assert (t["ci_lb"] <= t["p_coop"] + 1e-9).all() and (t["p_coop"] <= t["ci_ub"] + 1e-9).all()
    # a state that never occurs -> NaN, and the plot still draws
    g2 = pd.DataFrame({"model": ["m"], "persona": ["p"], "llm_moves": ["CCCC"], "opp_moves": ["CCCC"]})
    t2 = memory_one_table(g2).set_index("state")
    assert t2.loc["CC", "p_coop"] == 1 and t2.loc["DD", "n"] == 0 and np.isnan(t2.loc["DD", "p_coop"])
    plot_memory_one(pd.concat([memory_one_table(g), memory_one_table(g2.assign(persona="q"))]),
                    reference=MEMORY_ONE_REFERENCE)
