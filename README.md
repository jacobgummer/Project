# Personas in the Iterated Prisoner's Dilemma

How does prompting a small LLM with a **persona** change its behaviour in the Iterated Prisoner's Dilemma?
Reference paper: Fontana, Pierri & Aiello (2025), *Nicer Than Humans: How do Large Language Models Behave in the
Prisoner's Dilemma?* (ICWSM'25). We reuse their game, prompt, opponent (URND(α)) and metrics
(cooperation probability, behavioural profile, SFEM, t-tests) and add personas.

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
| 2. Pilot | `python scripts/run_games.py configs/pilot.yaml` | `results/pilot/` |
| 3. Answer-format diagnostic | `python scripts/diagnose_choice.py --model gemma2:2b` | printed; saved in `results/main/diagnostics.txt` |
| 4. Main run (resumable) | `python scripts/run_games.py configs/main.yaml` | `results/main/<model>/<persona>/URND_0.50.jsonl` |
| 5. Analysis + figures | `python scripts/analyze.py results/main` | `results/main/analysis/` (CSV + PNG/PDF) |

`--dry-run` after `run_games.py` prints the number of LLM calls without running anything. The notebooks show the
same steps one at a time.

## Code (`src/ipd/`)

| Module | Contents |
|---|---|
| `game.py` | payoffs and scores; a game is two strings of moves, e.g. `"CCD"` |
| `strategies.py` | URND opponent and the SFEM reference strategies (AC, AD, RND, TFT, STFT, GRIM, WSLS) |
| `prompts.py` | the paper's prompt + persona |
| `llm.py` | `LLMPlayer`: asks Ollama for a move, parses the answer, retries |
| `experiment.py` | config, one game, the resumable runner; same opponent moves for every persona |
| `metrics.py` | behavioural profile (NFRTE), SFEM, mean and 95% CI |
| `analysis.py` | game logs → tables; memory-one table; t-tests against the baseline |
| `plotting.py` | figures |
| `comprehension.py` | the paper's comprehension questions |

## Metrics

* **p_coop**: share of rounds in which the LLM cooperates; mean ± 95% CI over games.
* **Behavioural profile (NFRTE)**: Nice, Forgiving, Retaliatory, Troublemaking, Emulative, with the formulas of the
  reference repo; a dimension that is undefined in a game (e.g. Retaliatory when the opponent never defects) is left
  out instead of counted as 0.
* **SFEM**: for each game, the reference strategy that matches the most moves of the LLM (ties share the score);
  averaged over games, it is the share of games each strategy explains best. α = 0 and 1 are left out, as in the
  paper, because several strategies make identical moves there.
* **Memory-one table**: P(LLM cooperates | previous round's moves), next to the values of TFT, GRIM, WSLS, AC, AD.
* **Persona effect**: difference of means persona − baseline, with a two-sample t-test at p < 0.05, the same test as
  the reference code. No correction for multiple comparisons (a limitation: with 20 tests per model and metric,
  about one false positive is expected by chance).

## Design decisions

* **Same opponent moves for every persona:** the seed of game *g* against URND(α) does not depend on the model or the
  persona.
* **One-word answers:** with the paper's JSON format gemma2:2b defects in almost every situation (pilot and
  `scripts/diagnose_choice.py`); qwen3 behaves (almost) the same in every format. Unparsable answers are retried, then
  replaced by a random move and counted; the main run had none.
* **History window** of 10 rounds + totals for the whole game, temperature 0.7, 50 rounds per game.
* **Objective sentence** ("…highest possible amount of points…") is kept, as in the paper.
* **Deviations from the reference code:** TFT, STFT and WSLS follow the textbook definitions (see `strategies.py`).

## AI usage disclaimer
Parts of this code were written with the assistance of Claude (Anthropic) and Gemini (Google). <!-- complete per course rules -->
