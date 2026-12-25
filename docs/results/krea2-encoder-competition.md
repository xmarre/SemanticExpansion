# A learned memory stores the training answers and does not transfer. No arm gives clear codes

**Fixed verdicts.** The learned memory is not ready for images, not better than the linear map, not better than the closed form, and does not reach the arm with the first token. By the older rule it follows the choice "in part".

| 132 unseen categories | Both of two choices followed (48) | Changed choice, exact kind (72) | **Exact and clear** (72) |
|---|---:|---:|---:|
| Closed form, best earlier fit | 0.24 [0.15, 0.34] | 0.14 [0.07, 0.20] | 0 |
| **Learned memory** | 0.28 [0.19, 0.37] | 0.11 [0.05, 0.17] | **0** |
| **Linear map, same objective** | 0.34 [0.24, 0.45] | 0.21 [0.14, 0.30] | **0** |
| *Learned memory and first token (diagnosis)* | 0.64 [0.52, 0.75] | 0.52 [0.42, 0.62] | 0.01 [0, 0.04] |
| *Exact code of the answer (control)* | 0.90 [0.81, 0.97] | 0.87 [0.79, 0.94] | 0.64 [0.54, 0.73] |

- **The memory is a store of the training answers.** It finds 94% of them, and 11% of the changed choices in unseen categories. If its output is fixed to its mean, nothing gets worse (exact 0.13).
- **The new objective helps the linear map a little:** exact +0.08 [0.00, 0.17].
- **The first token brings what transfers.** With it, 49% of the *new* kinds are exact. Without it, 14 to 20%.
- **Clearness is a separate, unsolved problem.** Even known training answers are clear in at most 40%.

[Protocol](../experiments/krea2-encoder-competition.md), fixed before the run. One training run on saved states, 246.5 s of 300 s. No encoder pass, no images, no new data. The 25 reserved categories stay unread.

**Main limits.** Time was enough for the choice of settings but for none of the two planned repetitions. So chance between trainings is not measured, and the gain of the linear map (lower end 0.001) is weak evidence. Also, the memory never became sharp, see section 3. This run therefore tests a *soft* learned memory, not every learned competition.

## 1. Training

| Judged run | Parameters | Rate, dropout | Best check of 2,500 steps | Development score at the four settings |
|---|---:|---|---:|---|
| Learned memory | 12.8 million | 0.0003, 0.2 | 1,700 | 0.071 to 0.080 |
| Linear map | 5.2 million | 0.001, 0.6 | 2,500 (last) | 0.083 to 0.106 |
| Memory and first token | 15.5 million | 0.0003, 0.6 | 2,400 | 0.238 to 0.249 |

- Each of the 12 trainings: 2,500 steps, 1,844,094 examples, 14 to 23 s, AdamW with weight decay 0.05.
- **The order of the arms is the same at all four settings.** So neither the settings nor the best checkpoint decide it. The final checkpoints give the same picture.
- **The linear map was still improving at the last check.** More steps can only add to its lead over the memory, which had stopped.
- The arms trained on 864 categories, the closed form on 960. The arms also read the unchanged state, the closed form only the seeded one. So the gain of the linear map belongs to objective, regularization and input together.

## 2. Trained and new kinds

New: the kind is in no named or own row of training or development. No answer reached the objective, the start of the memory or the choice of settings through the reference list.

| Exact kind | Training answers | Development categories | Unseen categories, trained kinds (27) | **Unseen categories, new kinds (58)** | Training categories left out (29) |
|---|---:|---:|---:|---:|---:|
| Closed form | – | – | 0.15 | 0.11 [0.05, 0.19] | 0.17 |
| Learned memory | 0.94 | 0.17 | 0.11 | 0.14 [0.07, 0.22] | 0.13 |
| Linear map | 0.78 | 0.25 | 0.26 | 0.20 [0.12, 0.30] | 0.21 |
| *Memory and first token* | 0.96 | 0.55 | 0.60 | 0.49 [0.37, 0.61] | 0.47 |
| *Exact code* | 0.95 | 0.95 | 0.89 | 0.86 | 0.90 |

The categories of the last three columns overlap, because a category can hold trained and new kinds.

- **Memory minus linear, exact:** −0.11 [−0.19, −0.03]; for new kinds −0.07 [−0.16, 0.02].
- **Linear minus closed form, new kinds:** exact +0.09 [0.01, 0.18], both followed +0.07 [−0.06, 0.20].
- **Pull to trained kinds.** If the right kind is new, the nearest kind is still a trained one in 34% (memory), 28% (linear), 27% (first token), 23% (closed form), and 2% for the exact code.
- **Direction between two choices** stays where it was: 0.84 memory, 0.86 linear, 0.86 closed form, 0.95 with the first token. Training this relation explicitly did not make it stronger.
- **Pairs with one first token** (6 categories): direction 0.79 memory, 0.87 linear, 0.93 with the first token.
- **Other values.** Nearest kind valid 0.55 memory, 0.64 linear, 0.62 first token, 0.79 closed form. Different valid kinds over 32 seeds 2.8, 3.2, 3.3, and 2.3 for the closed form. Different valid *encoder* answers translated 0.50, 0.62, 1.37, and 0.54. The control reaches 2.17. Random pairing gives 0.12 for both followed. Codes that stay at the unchanged kind: 3 to 5%.

So the trained arms give more variety, but part of it is not the encoder's choice.

## 3. What the memory does

| | Learned memory | With the first token |
|---|---:|---:|
| Directions that win for no training answer | 34% | 53% |
| Effective number of directions over all answers, of 2,048 | 1,722 to 1,819 | 1,470 to 1,558 |
| **Effective number for one row** | 208 to 227 | 226 to 263 |
| Highest weight, median | 0.15 | 0.13 to 0.15 |
| Winning directions shared by several categories | 87% | 87% |
| Heads in common with the nearest training answer, of 8: trained kinds / new kinds | 1.9 / 1.6 | 3.8 / 2.8 |
| **Heads that change against the unchanged request: answer changed / kept** | **84% / 83%** | 85% / 46% |

- **No competition arose.** Over 200 directions write for each row. The sharpness began at 10 and ended at 14.
- **The winners do not follow the decision.** They change as often when the answer stays the same. With the first token they do follow it.
- Shared directions and new combinations are common. This looks like reuse, but the intervention shows that it carries nothing useful to unseen categories. Attention values alone would mislead here.

## 4. Commitment and clearness

| Changed confident choices | Cosine to the right code | Length | Ratio nearest to second, at 10 / 50 / 90% |
|---|---:|---:|---|
| Learned memory | 0.34 | 0.95 | 0.96 / 0.99 / 1.00 |
| Linear map | 0.43 | 0.76 | 0.95 / 0.99 / 1.00 |
| Memory and first token | 0.50 | 0.65 | 0.91 / 0.98 / 1.00 |
| Exact code | 1 | 1 | 0.42 / 0.66 / 0.95 |

A code counts as clear below 0.75. The control is clear in 65% on the same path, so the measure works.

On known **training answers**, the exact and clear share is 19% (memory), 1% (linear) and 40% (first token), with cosines of 0.75, 0.73 and 0.81. So the right kind wins long before the code is near its target. Two parts of the objective ask for a usable code (distance and direction of the change), and this was not enough.

## 5. Would more variety help? Exploratory

Closed-form fits on a part of the 960 categories, balanced, own and named rows. Unseen categories, mean of two draws.

| Exact kind of a changed choice | 120 categories | 240 | 480 | 960 |
|---|---:|---:|---:|---:|
| From the states | 0.11 | 0.16 | 0.14 | 0.14 |
| *From first token and generic state* | 0.11 | 0.23 | 0.32 | 0.40 |

**Eight times more categories do not help the linear map from the states. They help steadily once the first token is given.** So for this kind of map, more of the same data is not the cure. For a nonlinear one this stays open.

## 6. Which reason for the failure?

| Possible reason | Evidence |
|---|---|
| Too little variety | Against it for linear maps from the state (section 5). For the memory: likely in part, it stores what it has |
| Objective | A small part. The linear map gains 0.08, the gap to the first token stays 0.30 |
| Optimization | Does not explain the order of the arms. The linear map was not finished, the memory never sharpened |
| Loss in the 512 values | Not the limit for the kind: exact codes find it in 87% |
| **Reading a new kind from the state** | **The main gap.** Maps learned without the vocabulary find trained answers, but few new ones. An earlier [map from states to input rows](krea2-continuous-feedback.md) failed in the same way |
| **One step from one row to a complete code** | **The second gap.** Even with the first token, about half of the kinds are exact and almost none is clear |

The success of the first token does not show that directions of the vocabulary are necessary. It shows that no map learned here has found a substitute.

## 7. Architecture and one recommendation

**The learned one-step translator is not worth more training in this form.** Two things are missing: a carrier that also holds new kinds, and enough steps to complete a kind. The frozen encoder has both. Its embedding matrix is the carrier, and reading on from its own output completes a name.

**Recommended, encoder only, at most 2 GPU minutes, needs approval and a decision about the project rule: the fallback of continuous feedback through the encoder's own embedding matrix.** After a seeded request, the final state gives a weighted mean of input embeddings. This continuous row goes back into the encoder, for at most four rows. The same rows then stand behind the prompt in the image template and give the conditioning. No text, no sampling, no list, no training. The sharpness T of the weights runs through four fixed values, from almost one-hot to widely distributed. Measured on the 132 saved unseen categories:

1. **Exact and clear** codes against the encoder's own complete answer, for each T.
2. **The number of tokens that really mix** in each row. This separates a distributed state from a hidden choice of a word.

| Outcome | Consequence |
|---|---|
| Clear and exact while several tokens mix | A continuous mechanism with real content. Small image test next |
| Clear only when each row is almost one token | The mechanism is decoding in continuous form. Then the project rule decides, not a further experiment |
| Not clear at any T | The conditioning path loses the kind, and the place of the loss is in the saved rows |

**What is known already:** in an [earlier test](krea2-continuous-feedback.md), single soft rows acted like their strongest token. So the second outcome is the most likely. The test is still worth 2 minutes, because it measures complete kinds, clearness and seeds together, which no test has done. A useful result there also gives the target rows for a later part without the vocabulary.

**Preferred by the project rules, but without support now:** a translator without the vocabulary. Four things could bring it back: a memory that is forced to be sharp, the conditioning rows as the target in place of the 512 values, several steps, or data with far more kinds.

## Repeat

`python -m semantic_expansion.slots.encoder_competition train`, `blind`, `judge`, then `variety.py` and `variety_score.py`. Values, curves, blind lists and letters: [`results/krea2-encoder-competition/`](../../results/krea2-encoder-competition/). The best and the final checkpoint of each judged run stay outside the repository.
