"""LLM personas in the Iterated Prisoner's Dilemma.

game           payoffs and scores
strategies     URND opponent and the reference strategies of SFEM
prompts        the prompt (paper wording + persona)
llm            the LLM player (Ollama) and answer parsing
experiment     configuration and the resumable game runner
metrics        behavioural profile (NFRTE), SFEM, confidence intervals
analysis       game logs -> tables, t-tests against the baseline
plotting       figures
comprehension  the paper's comprehension questions
"""
