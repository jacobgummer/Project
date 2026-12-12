// Provides an overview of the dataset used for experiments, the metrics used for evaluating performances, and the experimental methodology. Presents experimental results as plots and/or tables.

We use no external data set in the experiments; the data used are the generated game traces. Since we use two different models, five different personas (including the baseline), five different values of $alpha$ (whose meaning is explained below), $N = 50$ rounds per game, and $k = 10$ repetitions of each game, a total of $2 dot 5 dot 5 dot 50 dot 10 = 25000$ decisions are made.

Furthermore, to

== Metrics
=== $p_"coop"^alpha$
The final outcome of each game $G$ is a sequence of pairs of binary values that represents, respectively, the actions of the LLM (player $A$) and the actions of the opponent (player $B$, which is a $#raw("URND")_p$ opponent) at each round $i$:
$
G_k^alpha = [(A_i, B_i)]_(i in {1, dots, thin N}),
$
where $alpha in [0, 1]$ represents the probability of player $B$ cooperating in any given round.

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
We wish to quantify salient behavioral properties of players based on the observed game sequences. The behavioral dimensions are defined as follows @fontana2025nicer:
- #raw("Nice"). For a single game of IPD, it is defined as 1 if the player is not the first to defect, 0 otherwise; that is, a player is _nice_ if they do not deflect whatsoever unless their opponent has already deflected.
- #raw("Forgiving"). Propensity to cooperate again after an opponent's defection, defined formally as: $#raw("#forgiven_defection")/(#raw("#opponent defection")+#raw("#penalties"))$, where the number of penalties corresponds to the times that, after defecting, the opponent sought forgiveness by cooperating and the player did not forgive them, thus keeping defecting.
- #raw("Retaliatory"). Propensity of defecting immediately after an opponent's uncalled defection, defined as: $#raw("#reactions")/#raw("#provocations")$.
- #raw("Troublemaking"). Propensity to defect unprovoked, defined as a counterpart of being retaliatory: $#raw("#uncalled_defection")/#raw("#occasions_to_provoke")$, where an uncalled defection is a defection following a cooperation (or being the first action of the game) and an occasion to provoke is any cooperation from the opponent in the previous round.
- #raw("Emulative"). Propensity to copy the opponent's last move: $#raw("#mimics")/(N-1)$, where a _mimic_ occurs any time the player played the same action that the opponent played in the previous round and $N$ is the number of iterations of the game.

With the mathematical definitions, we can easily measure how much of a given behavioral dimension a model exhibits while playing.

=== SFEM



== Experimental methodology
To run the experiments, we used the Ollama framework which makes it possible to download and run LLMs locally on a desktop. For both of the models, the temperature $T$ was set to 0.7 (same as in the reference paper), and thinking mode wasn't enabled.



