# Personas in the Iterated Prisoner's Dilemma

How does prompting a small LLM with a **persona** change its behaviour in the Iterated Prisoner's Dilemma?
Reference paper: Fontana, Pierri & Aiello (2025), *Nicer Than Humans: How do Large Language Models Behave in the
Prisoner's Dilemma?* (ICWSM'25). We reuse their game, prompt, opponent (URND(α)) and metrics
(cooperation probability, behavioural profile, SFEM) and add personas, a paired design and statistical tests.

* **Models:** `qwen3:1.7b`, `gemma2:2b` (local, via Ollama)
* **Personas:** `baseline` (no persona, the paper's setting), `altruist`, `competitive`, `forgiving`, `vengeful`
  (`personas/personas.yaml`)
* **Opponent:** URND(α), cooperating with probability α ∈ {0, 0.25, 0.5, 0.75, 1}
* **Main run:** 10 games × 50 rounds per model × persona × α = 25,000 LLM calls (`configs/main.yaml`)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3:1.7b && ollama pull gemma2:2b
OLLAMA_NUM_PARALLEL=2 OLLAMA_MAX_LOADED_MODELS=2 ollama serve     # in another terminal
pytest -q                                                         # unit tests (no LLM needed)
```

## Workflow

| Step | Command | Output |
|---|---|---|
| 1. Comprehension check | `python scripts/run_comprehension.py configs/main.yaml --out-name comprehension_paper` | `results/main/comprehension_paper/` |
| 2. Pilot (timing, parse rate) | `python scripts/run_games.py configs/pilot.yaml` | `results/pilot/` |
| 3. Answer-format diagnostic | `python scripts/diagnose_choice.py --model gemma2:2b` | printed; saved in `results/main/diagnostics.txt` |
| 4. Size the main run | `python scripts/run_games.py configs/main.yaml --dry-run` | number of LLM calls / hours |
| 5. Main run (resumable) | `python scripts/run_games.py configs/main.yaml` | `results/main/<model>/<persona>/URND_0.50.jsonl` |
| 6. Analysis + figures | `python scripts/analyze.py results/main` | `results/main/analysis/` (CSV + PNG/PDF) |

The notebooks show the same pipeline step by step: `notebooks/1_comprehension_checks.ipynb`,
`notebooks/2_persona_analysis.ipynb`.

## Repository layout

```
configs/        experiment configs (YAML): models, personas, alphas, #games, #rounds, prompt options
personas/       persona definitions (YAML); `baseline` = no persona
src/ipd/
  game.py           payoffs, moves, game history
  strategies.py     URND(α) opponent + SFEM reference strategies (AC, AD, RND, TFT, STFT, GRIM, WSLS)
  prompts.py        paper prompt + persona; all prompt options in PromptConfig
  llm.py            Ollama backend, answer parsing, LLMPlayer
  experiment.py     config, paired seeding, resumable JSONL runner
  metrics.py        NFRTE profile, SFEM (per game / pooled), CIs, Holm correction
  analysis.py       logs -> tidy tables; memory-one table; paired persona-vs-baseline tests
  plotting.py       paper-style figures
  comprehension.py  the paper's comprehension questions
scripts/        command-line entry points (run_games, run_comprehension, diagnose_choice, analyze)
notebooks/      demonstration of the modules (import from src/ipd)
tests/          unit tests
results/        game logs and analysis outputs
```

## Metrics

* **p_coop** – share of rounds in which the LLM cooperates, per game; mean ± 95% CI over games, vs α.
* **Behavioural profile (NFRTE)** – Nice, Forgiving, Retaliatory, Troublemaking, Emulative; formulas from the
  reference repo, but *undefined* values (e.g. Retaliatory when the opponent never defects) are NaN, not 0.
* **SFEM** – per game, the reference strategy that best matches the LLM's moves (the closed-form optimum of the
  paper's per-game estimator), averaged over games: the share of games each strategy explains best (sums to 1).
  α = 0 and 1 are excluded, as in the paper (several strategies make identical moves there).
  `--sfem-method pooled` fits one mixture per condition (Romero & Rosokha, 2018) as a robustness check.
* **Memory-one table** – P(LLM cooperates | previous round's moves), next to the values of TFT, GRIM, WSLS, AC, AD.
* **Persona effect** – paired difference persona − baseline on the same opponent sequences, bootstrap CI,
  Wilcoxon signed-rank test, Holm correction per model.

## Design decisions to report

* **Paired seeds:** game *g* against URND(α) uses the same opponent sequence for every model and persona.
* **One-word answers** (`output_mode: word`): with the paper's JSON format gemma2:2b defects in almost every
  situation (pilot, `results/pilot`, and `scripts/diagnose_choice.py`); qwen3 behaves (almost) the same in every format.
  Unparsable answers are retried, then replaced by a random move and *counted* (`invalid_rate`); the main run
  had none.
* **History window** of 10 rounds + whole-game totals, temperature 0.7, 50 rounds per game.
* **Objective sentence** ("…highest possible amount of points…") is kept for comparability with the paper.
* **Reference-repo deviations:** TFT/STFT/WSLS counterfactuals follow the textbook definitions (see `strategies.py`).

## AI usage disclaimer
Parts of this code were written with the assistance of Claude (Anthropic) and Gemini (Google). <!-- complete per course rules -->
