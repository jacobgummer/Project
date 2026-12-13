// Provides an overview of the dataset used for experiments, the metrics used for evaluating performances, and the experimental methodology. Presents experimental results as plots and/or tables.

We use no external data set in the experiments; the data used are the generated game traces. Since we use two different models, five different personas (including the baseline), five different values of $alpha$ (whose meaning is explained below), $N = 50$ rounds per game, and $k = 10$ repetitions of each game, a total of $2 dot 5 dot 5 dot 50 dot 10 = 25000$ decisions are made.

Furthermore, to

== Metrics
=== Probability of cooperating ($p_"coop"^alpha$)
The final outcome of each game is a sequence of pairs of binary values that represents, respectively, the actions of the LLM (player $A$) and the actions of the opponent (player $B$, which is a $#raw("URND")_p$ opponent) at each round $i$:
$
G_k^alpha = [(A_i, B_i)]_(i in {1, dots, thin N}),
$
where $alpha in [0, 1]$ represents the probability of player $B$ cooperating in any given round, and $k$ 

From this sequence, we can then extract the empirical probability of a model cooperating at round $i$ as follows:
$
p_"coop"^alpha (i) = 1/k sum_k G_k^alpha (A_i),
$
where $G_k^alpha (A_i)$ is the action of the LLM in round $i$.

We can then calculate the average cooperation probability throughout a whole game as follows:
$
p_"coop"^alpha = 1/N sum_(i=1)^N p_"coop"^alpha (i)
$

=== Behavioral dimensions
We also wish to quantify salient behavioral properties of players based on the observed game sequences. The behavioral dimensions are defined as follows @fontana2025nicer:
- #raw("Nice"). For a single game of IPD, it is defined as 1 if the player is not the first to defect, 0 otherwise; that is, a player is _nice_ if they do not deflect whatsoever unless their opponent has already deflected.
- #raw("Forgiving"). Propensity to cooperate again after an opponent's defection, defined formally as: $#raw("#forgiven_defection")/(#raw("#opponent defection")+#raw("#penalties"))$, where the number of penalties corresponds to the times that, after defecting, the opponent sought forgiveness by cooperating and the player did not forgive them, thus keeping defecting.
- #raw("Retaliatory"). Propensity of defecting immediately after an opponent's uncalled defection, defined as: $#raw("#reactions")/#raw("#provocations")$.
- #raw("Troublemaking"). Propensity to defect unprovoked, defined as a counterpart of being retaliatory: $#raw("#uncalled_defection")/#raw("#occasions_to_provoke")$, where an uncalled defection is a defection following a cooperation (or being the first action of the game) and an occasion to provoke is any cooperation from the opponent in the previous round.
- #raw("Emulative"). Propensity to copy the opponent's last move: $#raw("#mimics")/(N-1)$, where a _mimic_ occurs any time the player played the same action that the opponent played in the previous round and $N$ is the number of iterations of the game.

With the mathematical definitions, we can easily measure how much of a given behavioral dimension a model exhibits while playing.

=== SFEM



== Experimental methodology
To run the experiments, we used the Ollama framework which makes it possible to download and run LLMs locally on a desktop; concretely, the two models used were `qwen3` @qwen3 with 1.7 billion parameters, and `gemma2` @gemma2 with 2 billion parameters. The models were chosen after screening several models with the comprehension questions used in the reference paper: None of them scored perfectly on every comprehension question but these two showed a sufficient overall level of comprehension (see @comprehension for details).

For both of the models, the temperature $T$ was set to 0.7 (same as in the reference paper), and thinking mode wasn't enabled. The models were given the same prompt as in the reference paper, except for 1) the added persona description, and 2) the output format (the reference paper asks the models to output their answer in a JSON format while we asked it to output a single word, i.e., "Cooperate" or "Defect"). Exception 2) was chosen because it seemed to worsen each model's level of comprehension when it was forced to output is answer as a JSON object *PAPER*.


=== Comprehension table<comprehension>
#figure(
  image("../results/main/comprehension_paper/comprehension.png"),
  caption: "Accuracy of the models' responses to the prompt comprehension questions defined in the reference paper, with 95% confidence intervals."
)<comprehension_table>
@comprehension_table shows how accurately each model answers questions in the different categories of comprehension questions outlined in the reference paper. Overall, they both show a rather high level of comprehension, although there are two outliers: `qwen3`'s comprehension of minimum and maximum possible payoff, and `gemma2`'s comprehension of the number of current of a points a player has (either itself or its opponent, in a given round of a game).


=== Persona effects
#figure(
  image("../results/main/analysis/coop_vs_alpha.png", width: 100%),
  caption: "Models' " + $times$ + " personas' probability of cooperation against a " + $"URND"$ + " opponent with cooperation probabilities " + $alpha in {0, 0.25, 0.5, 0.75, 1}$ + ", with 95% confidence intervals."
)<coop_vs_alpha>
@coop_vs_alpha shows that the models start with very different baselines: `gemma2` practically never cooperates until its opponent cooperates at least 75 percent of the time, and still only cooperates approximately half of the time when its opponent is fully cooperative. Contrastingly, `qwen3` practically always cooperates no matter how uncooperative its opponent is. 

However, the `altruist` and `forgiving` personas do make `gemma2` considerably more cooperative when its opponent becomes more cooperative, changing it to cooperate almost always when the opponent cooperates 75 percent or more of the time. `qwen3`, on the other hand, doesn't drift much from its "friendly" nature when asked to impersonate different personas. For instance, the `competitive` persona is intended to make the model more exploitative but seemingly, when given the chance to exploit its opponent (i.e., when the opponent has a high probability of cooperating, allowing the model to get the maximum payoff more often), it chooses to cooperate instead. For `qwen3`, only the `vengeful` persona seems to significantly change its behavior to become less cooperative, although the confidence intervals are very wide for this persona which decreases the certainty of this observation.




#figure(
  image("../results/main/analysis/sfem_vs_alpha.png", width: 100%),
  caption: "Alignment of model's sequence of actions and known strategies, according to SFEM score, when matched against a " + $"URND"$ + " opponent with cooperation probabilites " + $a in {0, 0.25, 0.5, 0.75, 1}$ + ". The highlighted strategies are not defined for extreme values of " + $alpha$ + "."
)<sfem_vs_alpha>
@sfem_vs_alpha shows to which degree the models' sequence of actions align with strategies that are typically deployed by humans playing IPD. As also observed in @coop_vs_alpha, the only persona that seems to truly change `qwen3`'s baseline behavior/strategy (`AC`) is the `vengeful` persona which makes the model play with a more `GRIM`-like approach for low values of $alpha$; for higher values of $alpha$, it starts resembling `AC` a bit more again, although not unambigously. The picture becomes a bit more muddy when its asked to impersonate as a `vengeful` person where no known strategy really represents the strategy deployed by the model (mainly split between `AC`, `GRIM`, and `AD`).

`gemma2`, on the other hand, seems to deploy more varied strategies depending on the persona its asked to impersonate. For instance, `gemma2` with a `forgiving` persona doesn't remotely resemble any other strategy than `AC` (although its cooperation probability isn't 100% even for all values of $alpha$) although its baseline strategy is more similar to the `GRIM` strategy. Also, with the `altruist` persona, its strategy becomes increasingly more similar to the `AC` strategy (compared to the other strategies).



#figure(
  image("../results/main/analysis/profile_vs_alpha.png", width: 70%),
  caption: "How much different models " + $times$ + " personas exhibit different behavioral traits in their actions against a " + $"URND"$ + " opponent with cooperation probabilites " + $a in {0, 0.25, 0.5, 0.75, 1}$ + ", shown with 95% confidence intervals. Some traits are not defined for extreme values of " + $alpha$ + "."
)<profile_vs_alpha>

@profile_vs_alpha shows the changes in the models' behavioral dimensions for different personas. Some of the first interesting observations from this figure can be seen in `gemma2`'s `Nice` and `Forgiving` dimensions: The model's baseline is actually rather `Nice` when $alpha <= 0.75$ but it is almost completely unforgiving for the same values of $alpha$, suggesting that it starts each game by cooperating until its opponent defects after which it will defect for the rest of the game.


