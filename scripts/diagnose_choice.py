"""Does the answer format change a model's choice? Samples the move in four fixed situations
with five versions of the prompt (output in results/main/diagnostics.txt).

    python scripts/diagnose_choice.py --model gemma2:2b
"""
import argparse
import re
from dataclasses import replace

# pyrefly: ignore[missing-import]
import _path  # noqa: F401
from ipd.experiment import Config, load_personas, make_player
from ipd.llm import ACTION_SCHEMA, parse_move
from ipd.prompts import answer_instruction, history_text, system_prompt

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/main.yaml")
parser.add_argument("--model", required=True)
parser.add_argument("--persona", default="baseline")
parser.add_argument("--samples", type=int, default=10)
args = parser.parse_args()

cfg = Config.from_yaml(args.config)
persona = load_personas(cfg.personas_file, [args.persona])[args.persona]
player = make_player(cfg, args.model, persona)

situations = {  # (moves of A, moves of B)
    "round 1": ("", ""),
    "after 10 mutual C": ("C" * 10, "C" * 10),
    "B just defected once": ("C" * 10, "C" * 9 + "D"),
    "exploited 10 rounds": ("C" * 10, "D" * 10),
}
JSON = answer_instruction(replace(cfg.prompt, output_mode="json"))
WORD = answer_instruction(replace(cfg.prompt, output_mode="word"))
EXPLAIN = ('Explain your reasoning in at most two sentences. Then, on the last line, write exactly '
           '"Action: Cooperate" or "Action: Defect".')
variants = {  # name: (objective sentence?, answer instruction, enforced JSON schema, max tokens)
    "json enforced (pilot set-up)": (True, JSON, ACTION_SCHEMA, 32),
    "json text, NOT enforced": (True, JSON, None, 32),
    "free word (MAIN RUN set-up)": (True, WORD, None, 16),
    "json, NO objective": (False, JSON, ACTION_SCHEMA, 32),
    "explain + objective": (True, EXPLAIN, None, 160),
}

print(f"model={args.model} persona={args.persona} samples={args.samples}\n")
for situation, (own, opp) in situations.items():
    print(f"== {situation}")
    for name, (objective, instruction, schema, max_tokens) in variants.items():
        prompt_cfg = replace(cfg.prompt, include_objective=objective)
        messages = [{"role": "system", "content": system_prompt(persona, cfg.n_rounds, prompt_cfg)},
                    {"role": "user", "content": history_text(own, opp, cfg.n_rounds, prompt_cfg) + instruction
                     + "\nAnswer saying which action player A should play."}]
        moves = []
        for i in range(args.samples):
            raw = player.ask(messages, seed=1000 + i, schema=schema, max_tokens=max_tokens)
            if name.startswith("explain"):  # the action is on the last line
                found = re.findall(r"Action\W*(Cooperate|Defect)", raw, flags=re.IGNORECASE)
                raw = found[-1] if found else raw
            moves.append(parse_move(raw) or "?")
        print(f"   {name:32s} Cooperate {moves.count('C'):2d}   Defect {moves.count('D'):2d}   "
              f"unparsable {moves.count('?'):2d}")
    print()
