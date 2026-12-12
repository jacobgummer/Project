#import "0setup.typ": *

// Provides a clear statement on the goals of the project, an overview of the proposed approach, and a formal definition of the problem. It must make explicit what is original with respect to the reference paper.

The reference paper #citep(<fontana2025nicer>) explores the probability of an LLM cooperating against an opponent who, at every turn, cooperates with some pre-specified probability $p$ (for different LLMs and values of $p$); the main goal was thus to "assess the models' inherent biases towards different behavioral patterns in game-theoretical scenarios" @fontana2025nicer. The main goal of this project, in contrast, is to explore how _persona prompting_ influences the decisions made by LLMs in a formal game setup (specifically, the Iterated Prisoner's Dilemma). 

Put briefly, this projects attempts to answer two (related) research questions:
1. Does the probability of a model cooperating change when prompted to act according to a given persona, compared to the no-persona baseline?
2. Does the induced persona change the overall strategy of the model?

== Overall approach
Overall, we use a similar approach to #citep(<fontana2025nicer>) where each model is matched up against a opponent who was a fixed probability $alpha$ of cooperating. The main difference is that, for each model used in our experiments, different persona descriptions are given as part of the prompt 

