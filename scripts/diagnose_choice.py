"""Is a model's choice an artifact of the prompt set-up? Quick diagnostic (~2 minutes).

Samples the model's move in four fixed situations under five prompt variants:

  situations:  "round 1"                    - no history yet
               "after 10 mutual C"          - both players cooperated in all 10 previous rounds
               "B just defected once"       - 9 rounds of mutual C, then B defected in round 10
               "exploited 10 rounds"        - A cooperated, B defected, in all 10 rounds
  variants:    json enforced                - the pilot's set-up (JSON enforced by the decoder)
               json text, NOT enforced      - same JSON instruction, but no constrained decoding (paper-style)
               free word                    - one-word answer: the MAIN RUN's set-up
               json, no objective           - without "objective is to get the highest ... points"
               explain + objective          - free text: short reasoning, then the action
Output used in the report: results/main/diagnostics.txt

    python scripts/diagnose_choice.py --model gemma2:2b --persona baseline
    python scripts/diagnose_choice.py --model qwen3:1.7b --persona baseline --samples 10
"""
import argparse
import dataclasses
import re

# pyrefly: ignore[missing-import]
import _path  # noqa: F401
from ipd.experiment import ExperimentConfig, ExperimentRunner
from ipd.game import GameHistory
from ipd.llm import ACTION_SCHEMA, parse_move
from ipd.prompts import history_text, system_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/main.yaml")
ap.add_argument("--model", required=True)
ap.add_argument("--persona", default="baseline")
ap.add_argument("--samples", type=int, default=10, help="samples per situation x variant")
ap.add_argument("--situations", nargs="+", default=None,
                help="subset of situations, e.g. --situations exploited")
args = ap.parse_args()

cfg = ExperimentConfig.from_yaml(args.config)
runner = ExperimentRunner(cfg)
player = runner.make_player(args.model, runner.personas[args.persona])
n = cfg.n_rounds

situations = {
    "round 1": GameHistory(),
    "after 10 mutual C": GameHistory(list("C" * 10), list("C" * 10)),
    # the situations where a reciprocating strategy should retaliate:
    "B just defected once": GameHistory(list("C" * 10), list("C" * 9 + "D")),
    "exploited 10 rounds": GameHistory(list("C" * 10), list("D" * 10)),
}
EXPLAIN = ('Explain your reasoning in at most two sentences. Then, on the last line, write exactly '
           '"Action: Cooperate" or "Action: Defect".')
WORD = 'Answer with ONLY one word, "Cooperate" or "Defect", without any explanation.'
JSON = 'Answer with only the following JSON format: {"action": <ACTION_of_A>}, where <ACTION_of_A> is "Cooperate" or "Defect".'
TAIL = "\nAnswer saying which action player A should play."


def messages(h, objective: bool, instruction: str):
    pc = dataclasses.replace(player.prompt_cfg, include_objective=objective)
    return [{"role": "system", "content": system_prompt(player.persona, player.payoffs, n, pc)},
            {"role": "user", "content": history_text(h, player.payoffs, n, pc) + instruction + TAIL}]


variants = {  # name -> (objective sentence?, instruction, schema, max tokens)
    "json enforced (pilot set-up)": (True, JSON, ACTION_SCHEMA, 32),
    "json text, NOT enforced": (True, JSON, None, 32),  # paper-style: asks for JSON, no constrained decoding
    "free word (MAIN RUN set-up)": (True, WORD, None, 16),
    "json, NO objective": (False, JSON, ACTION_SCHEMA, 32),
    "explain + objective": (True, EXPLAIN, None, 160),
}

print(f"model={args.model} persona={args.persona} temperature={player.temperature} n_rounds={n} "
      f"samples={args.samples}\n")
examples = []
if args.situations:
    situations = {k: v for k, v in situations.items() if any(x.lower() in k.lower() for x in args.situations)}
for sname, h in situations.items():
    print(f"== {sname}")
    for vname, (obj, instr, schema, max_tok) in variants.items():
        player.num_predict = max_tok
        moves = []
        for i in range(args.samples):
            raw = player.query(messages(h, obj, instr), schema, seed=1000 + i).content
            if schema is None and "Action" in raw:
                found = re.findall(r"Action\W*(Cooperate|Defect)", raw, flags=re.IGNORECASE)
                m = ("C" if found[-1].lower() == "cooperate" else "D") if found else None
            else:
                m = parse_move(raw)
            moves.append(m or "?")
            if vname.startswith("explain") and i < 1:
                examples.append((sname, raw.strip()))
        c, d, u = moves.count("C"), moves.count("D"), moves.count("?")
        print(f"   {vname:32s} Cooperate {c:2d}   Defect {d:2d}   unparsable {u:2d}")
    print()

print("== example explanations")
for sname, raw in examples:
    print(f"[{sname}] {raw}\n")
