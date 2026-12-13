#import "0setup.typ": *

#show: project.with(
  title: "NLP project:\nIntroducing Personas to LLMs in the Iterated Prisoner's Dilemma",
  authors: ("Jacob Aleksandar Siegumfeldt\nMatricola: V13904"),
  email: "jacobaleksandar.siegumfeldt@studenti.unimi.it",
  columns: 2, // set to 2 for a two-column layout
)

#show figure.caption: it => [
  *#it.supplement #context it.counter.display(it.numbering)*#it.separator#it.body
]

#set figure(placement: auto)


= Introduction
#include "2introduction.typ"


= Research question and methodology
#include "3question_methodology.typ"

// This project attempts to answer the question: 
// #align(center + top)[*Does a behavioural persona prompt shift the strategy of small LLMs in the Iterated Prisoner's Dilemma, and does the shift depend on the model's default disposition and on how cooperative the opponent is?*]


// In the iterated version of the Prisoner's Dilemma, $N$ rounds are played in total, and after each round, the payoffs are revealed to both players, allowing players to make decisions based on past outcomes. 

// == Stragies
// In the Iterated Prisoner's Dilemma (IPD), due to the ability for players to see the historical context, they can now follow different _strategies_, i.e., algorithms that decide their next action (possibly) based on previous outcomes. Common strategies utilized by human players range between simple strategies that do not consider the historical context of the game at all to strategies that highly incorporate the history to choose between C and D. The most commonly used strategies include the following @fontana2025nicer:
// - Always Cooperate (#raw("AC")).
// - Always Defect (#raw("AD")).
// - Random (#raw("RND")). Chooses Cooperate or Defect at random with equal probability at each round.
// - Unfair Random (#raw("URND")$""_p$). Variation of Random where the probability of choosing to Cooperate is $p$.
// - Tit For Tat (#raw("TFT")). Starts with Cooperation in the first round, then mimics the opponent's previous action throughout the game.
// - Suspicious Tit For Tat (#raw("STFT")). A #raw("TFT") strategy that begins with Defect in the first round.
// - Grim Trigger (#raw("GRIM")). Chooses Cooperate until the opponent defects, then chooses only Defect for the rest of the game.
// - Win-Stay Lose-Shift (#raw("WSLS")). Repeats the previous action if it resulted in the highest payoffs ($R$ or $T$), otherwise changes action.



// == LLM Setup
// In our experiments, we use #raw("qwen3:1.7b") and #raw("gemma2:2b"), both open-source models with 2 billion parameters or less. 



= Experimental results
#include "4results.typ"

= Concluding remarks
#include "5concluding_remarks.typ"

#pagebreak()

#bibliography("refs.bib", title: "References", style: "apa")
