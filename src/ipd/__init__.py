"""ipd — LLM personas in the Iterated Prisoner's Dilemma.

Modules
-------
game          payoffs, moves, game history
strategies    URND(alpha) opponent and SFEM reference strategies
personas      persona definitions (YAML)
prompts       prompt construction (paper wording + persona)
llm           Ollama backend, answer parsing and the LLMPlayer
experiment    config + resumable, paired experiment runner
metrics       NFRTE behavioural profile, SFEM, statistics
analysis      raw logs -> tidy tables, memory-one table, paired persona-vs-baseline tests
plotting      paper-style figures
comprehension the paper's comprehension questions (rules / time / state)
"""
__version__ = "0.1.0"
