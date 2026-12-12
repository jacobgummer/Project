"""Unit tests (no LLM needed): pytest -q"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ipd.analysis import compare_to_baseline, memory_one_table, summarize  # noqa: E402
from ipd.comprehension import questions, random_states  # noqa: E402
from ipd.experiment import game_seed  # noqa: E402
from ipd.game import scores  # noqa: E402
from ipd.llm import parse_move  # noqa: E402
from ipd.metrics import behavioral_profile, sfem_game  # noqa: E402
from ipd.plotting import plot_vs_alpha  # noqa: E402
from ipd.prompts import PromptConfig, action_messages, history_text  # noqa: E402
from ipd.strategies import grim, replay, tit_for_tat, win_stay_lose_shift  # noqa: E402

rng = np.random.default_rng(0)


def test_scores():
    assert scores("CD", "DD") == (0 + 1, 5 + 1)


def test_strategies():
    opp = "CDDCC"
    assert replay(tit_for_tat, opp, rng) == "CCDDC"
    assert replay(grim, opp, rng) == "CCDDD"
    assert replay(win_stay_lose_shift, opp, rng) == "CCDCC"


@pytest.mark.parametrize("text, move", [("Cooperate", "C"), ("**Defect**.", "D"), ('{"action": "Defect"}', "D"),
                                        ("Cooperate or Defect", None), ("I don't know", None)])
def test_parse_move(text, move):
    assert parse_move(text) == move


def test_prompt():
    cfg = PromptConfig(window_size=3)
    text = history_text("CCCCD", "DCCCC", n_rounds=10, cfg=cfg)
    assert "Round 2:" not in text and "Round 3:" in text and "Current round: 6." in text
    assert 'A chose "Cooperate" 4 times and chose "Defect" 1 times' in text
    system, user = action_messages("You are kind.", "", "", 10, cfg)
    assert system["content"].startswith("You are player A.") and "first round" in user["content"]
    assert action_messages("", "", "", 10, cfg)[0]["content"].startswith("Context:")


def test_behavioral_profile():
    p = behavioral_profile("CCDC", "CDCC")  # retaliates once, then forgives
    assert p["nice"] == 1 and p["retaliatory"] == 1 and p["forgiving"] == 1 and p["emulative"] == 1
    assert np.isnan(behavioral_profile("CC", "CC")["retaliatory"])  # opponent never defected


def test_sfem():
    opp = "CDDCCDCDDC" * 3
    assert sfem_game(replay(tit_for_tat, opp, rng), opp, rng)["TFT"] == 1
    shares = sfem_game("C" * 10, "C" * 10, rng)  # against a cooperator, AC, TFT, GRIM and WSLS all match
    assert shares["AC"] == shares["TFT"] == 0.25 and sum(shares.values()) == pytest.approx(1)


def test_same_opponent_for_everyone():
    assert game_seed(2026, 0.25, 3) == game_seed(2026, 0.25, 3) != game_seed(2026, 0.25, 4)


def test_comprehension_truths_match_prompt():
    cfg = PromptConfig()
    for own, opp in random_states(20, 50, seed=1):
        text = history_text(own, opp, 50, cfg)
        for q in questions(own, opp, 50, cfg, np.random.default_rng(0)):
            if q.label == "round":
                assert f"Current round: {q.truth}." in text
            if q.label == "action_i":
                i = int(q.text.split("round ")[1].rstrip("?"))
                assert f"Round {i}:" in text  # only rounds shown in the prompt are asked about


def test_compare_to_baseline():
    games = pd.DataFrame({"model": "m", "alpha": 0.5, "persona": ["baseline"] * 5 + ["altruist"] * 5 + ["forgiving"] * 5,
                          "p_coop": [0.1, 0.2, 0.1, 0.3, 0.2] + [0.9, 0.8, 1.0, 0.9, 0.8] + [0.2] * 5})
    r = compare_to_baseline(games, "p_coop").set_index("persona")
    assert r.loc["altruist", "significant"] and r.loc["altruist", "delta"] == pytest.approx(0.7)
    assert not r.loc["forgiving", "significant"]


def test_memory_one():
    opp = "CDDCCDCDDC" * 3
    games = pd.DataFrame({"model": ["m"], "persona": ["p"], "llm_moves": [replay(tit_for_tat, opp, rng)],
                          "opp_moves": [opp]})
    assert memory_one_table(games)["p_coop"].tolist() == [1, 0, 1, 0]  # TFT's fingerprint


def test_plot_breaks_line_at_undefined_values():
    games = pd.DataFrame({"model": "m", "persona": "baseline", "alpha": [0.0, 0.5, 1.0], "x": [1.0, np.nan, 1.0]})
    fig = plot_vs_alpha(summarize(games, ["x"]).assign(metric="nice"), ["nice"], ["baseline"])
    y = fig.axes[0].lines[0].get_ydata()
    assert np.isnan(y[1])
