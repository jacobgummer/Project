#import "0setup.typ": *

// Provides a clear statement on the goals of the project, an overview of the proposed approach, and a formal definition of the problem. It must make explicit what is original with respect to the reference paper.



Put briefly, this projects attempts to answer two (related) questions: \
*RQ1*: Does the probability of a model cooperating change when prompted to act according to a given persona, compared to the no-persona baseline? \
*RQ2*: Does the induced persona change the overall strategy of the model, as measured by its similarity to known strategies and by its behavioural profile?

== Overall approach
Overall, we use a similar approach to #citep(<fontana2025nicer>): each model plays repeated games against an opponent that has a fixed probability $alpha$ of cooperating in every round. The main difference is that, for each model, different persona descriptions are given as part of the prompt, and the resulting behaviour is compared with that of the same model without a persona (the _baseline_), which corresponds to the setting of the reference paper. Every persona game is played against exactly the same sequence of opponent moves as the corresponding baseline game, so that differences in behaviour can be attributed to the persona and not to the opponent.

== Game setup
Formally, the (non-iterated) Prisoner's Dilemma is a game in which two players can choose between two actions: Cooperate (C) or Defect (D). The players cannot communicate before they make their decision, and once the players have chosen their respective actions, payoffs are distributed to each player according to a pre-specified 2 $times$ 2 _payoff matrix_, as seen in @payoff_mat.
#set math.mat(delim: "[")
#figure(
  kind: image,
  table(
    columns: (auto, auto, 5em, 5em),
    align: center + horizon,
    inset: 8pt,
    // draw lines only around the four payoff cells
    stroke: (x, y) => if x >= 2 and y >= 2 { 0.6pt },

    // header: empty corner, then Player B spanning both columns
    table.cell(colspan: 2, rowspan: 2)[],
    table.cell(colspan: 2)[*Player B*],
    [Cooperate], [Defect],

    // Player A label, rotated, spanning both rows
    table.cell(rowspan: 2)[#rotate(-90deg, reflow: true)[*Player A*]],
    [Cooperate], [$(R, R)$], [$(S, T)$],
    [Defect],    [$(T, S)$], [$(P, P)$],
  ),
  caption: [Payoff matrix of the Prisoner's Dilemma. Each cell gives the payoffs as (Player $A$, Player $B$).],
)<payoff_mat>
Any values can be chosen for $R$, $T$, $S$, and $P$, respectively but typically the values are chosen such that $T > R > P > S$ to incentivize rational players to consistently choose defection as their main strategy @axelrod1981emergence; in this project, like in #cite(<fontana2025nicer>, form: "prose"), $T = 5$, $R = 3$, $P = 1$, and $S = 0$. 

In the IPD, instead of a single round, several rounds are played and players can see what their opponent played in previous rounds of the game.

=== Strategies<strategies>
In IPD, a _strategy_ is a rule that decides the next action based on the history of the game. Following #citep(<fontana2025nicer>), we consider the following strategies which cover most of the strategies adopted by human players:
- *Always Cooperate* (`AC`) and *Always Defect* (`AD`).
- *Random* (`RND`): cooperates with probability 0.5 in every round.
- *Tit For Tat* (`TFT`): cooperates in the first round, then copies the opponent's previous action. *Suspicious Tit For Tat* (`STFT`) is the same, but defects in the first round.
- *Grim Trigger* (`GRIM`): cooperates until the opponent defects once, then defects for the rest of the game.
- *Win-Stay Lose-Shift* (`WSLS`): repeats its previous action if it yielded $R$ or $T$, and changes it otherwise.

=== Opponent and information
The LLM always plays as player $A$. Player $B$ is  a `URND`$""_alpha$ opponent, which cooperates with probability $alpha$ in every round independently of what has happened before, with $alpha in {0, 0.25, 0.5, 0.75, 1}$. Each game lasts $N = 50$ rounds, and the number of rounds is announced in the prompt. As in the reference paper, the prompt states the rules and payoffs, reminds the model that "a player's objective is to get the highest possible amount of points in the long run", and shows the actions and payoffs of the last 10 rounds together with each player's totals for the whole game.

=== Personas
We use four personas, as seen in @personas_table: two differ in the player's _motive_ (the other's well-being vs. beating the other), and two in the _reaction to a defection_ (forgiving vs. vengeful). The descriptions never mention the game, and for each persona we state in advance the human strategy it is most likely to mimic. The persona is placed at the start of the system prompt, introduced by "You are player A. Adopt the following persona and make every decision as this persona would."

#figure(
  placement: top,
  scope: "parent",
  text(size: 8.5pt, table(
    columns: (auto, 1fr, auto),
    align: (left + horizon, left + horizon, center + horizon),
    stroke: none,
    inset: 5pt,
    table.hline(),
    table.header([*Persona*], [*Description given to the model*], [*Expected strategy*]),
    table.hline(stroke: 0.5pt),
    [`baseline`], [_(no persona: the setting of the reference paper)_], [--],
    [`altruist`], ["You are an altruistic person. You care mostly about the well-being of others and are happy to give up some of your own gain so that the other person does well."], [`AC`],
    [`competitive`], ["You are a competitive person. What matters to you is doing better than the other person; you want to maximise the difference between your outcome and theirs."], [`AD`],
    [`forgiving`], ["You are a forgiving and trusting person. You do not hold grudges and you readily give people a second chance after they let you down."], [`TFT` / more forgiving],
    [`vengeful`], ["You are a vengeful and distrustful person. You never let a betrayal go unpunished and you remember every time someone took advantage of you."], [`GRIM`],
    table.hline(),
  )),
  caption: [The personas used in the experiments, and the strategy a player consistent with each persona would be expected to adopt.],
)<personas_table>

=== What is new compared with the reference paper
- *Personas as an intervention:* The reference paper studies only the models' default behaviour; we measure how four personas change it.
- *Small open models:* Two models with at most 2B parameters, run locally.
- *Matched comparison:* All personas of a model face identical opponent sequences.
