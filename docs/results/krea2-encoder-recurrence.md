# Continuous feedback carries the encoder's choice to new kinds. The strongest token does this work, the rest of the mixture adds nothing shown

**Fixed verdicts.** Distributed feedback gives exact and clear codes (T = 1.5). At no temperature do the other tokens add something beyond the strongest one.

| 132 unseen categories, rows end by themselves | Both of two choices followed (48) | Changed choice, exact kind (72) | **Exact and clear** (72) | Same, new kinds (58) | Tokens mixed in the first row, median |
|---|---:|---:|---:|---:|---:|
| *Best learned translator before, without the vocabulary* | 0.34 | 0.21 | 0 | 0 | – |
| **Strongest token only** | 0.92 [0.85, 0.98] | 0.88 [0.81, 0.95] | **0.48** [0.38, 0.59] | 0.52 [0.39, 0.64] | 1 |
| T = 0.25 | 0.92 [0.85, 0.98] | 0.88 [0.81, 0.95] | **0.48** [0.38, 0.59] | 0.52 [0.39, 0.64] | 1.0 |
| T = 1 | 0.91 [0.84, 0.98] | 0.88 [0.80, 0.94] | **0.45** [0.35, 0.56] | 0.49 [0.36, 0.61] | 2.2 |
| **T = 1.5** | 0.89 [0.81, 0.95] | 0.84 [0.76, 0.91] | **0.37** [0.27, 0.47] | 0.42 [0.30, 0.54] | **10.1** |
| T = 2.5 | 0.43 [0.32, 0.53] | 0.22 [0.14, 0.31] | 0.03 [0.01, 0.06] | 0.06 [0.02, 0.11] | 6,242 |
| *Exact code of the answer (control)* | 0.90 [0.81, 0.97] | 0.87 [0.79, 0.94] | 0.64 [0.54, 0.73] | 0.63 [0.50, 0.74] | – |

- **The frozen encoder completes its own choice without any training**, also for kinds that no earlier fit has seen (exact 0.86). Learned translators found 0.11 to 0.20 of these new kinds.
- **The mechanism is token selection in continuous form.** The strongest token alone is as good or better at every T. Without it, the kind is gone (0.59 to 0.10). With random tokens in place of all others, it stays (0.55).
- **The rows must stop at the right time.** Always four rows cut exact and clear from 0.48 to 0.08. The encoder's own end signal is as good as the known length.

**Main limits.** (1) The right answer is defined by the encoder's own written answer. The strongest-token loop writes this same answer, in 97% of the requests exactly. So its high value shows that the *transmission* works, not that a new choice was found. A mixture can hardly beat it on this measure, so section 3 also uses measures that do not depend on the written answer. (2) These are codes and nearest names, no images.

[Protocol](../experiments/krea2-encoder-recurrence.md), fixed before the run. One run with the frozen encoder, 61.7 s of 120 s with loading, all parts complete. No training, no images, no downloads. The 25 reserved categories stay unread. New nearest names were labeled blind before the judgment, by one rater.

## 1. What ran

- **One matrix.** Krea 2's encoder loads one embedding matrix (151,936 × 2,560, bfloat16) and no separate output matrix. The run uses this matrix for scores and for rows. 151,669 rows belong to tokens. Three end tokens carry the stop and never enter a row.
- **No filter.** Every row mixes the complete vocabulary. Known answers enter only the evaluation and the arm marked as oracle.
- **Length.** A mean of different directions is short: 0.68 of its tokens at T = 1, 0.47 at 1.5, 0.24 at 2.5. It was scaled back. Without this step, T = 1.5 gives nearly the same (exact 0.55 against 0.59 on 32 categories).
- **Place.** Rows stand behind `, `, chosen on training categories.

## 2. Is the mixture really distributed?

All 4,356 requests, median (10% to 90%).

| First row | Highest weight | Effective tokens, entropy | Inverse participation | Cosine to the strongest token |
|---|---:|---:|---:|---:|
| T = 0.25 | 0.99 | 1.1 (1.0–2.2) | 1.0 | 1.00 |
| T = 1 | 0.59 | 3.7 (1.2–12.8) | 2.3 | 0.94 (0.71–1.00) |
| T = 1.5 | 0.35 | 23.7 (3.1–120) | 5.8 | 0.84 (0.59–0.99) |
| T = 2.5 | 0.04 | 7,497 | 245 | 0.35 (−0.11–0.71) |

- **Later rows are much narrower.** At T = 1.5 the medians are 23.7, 3.1, 2.1 and 1.9 tokens for rows 1 to 4. The first row holds the choice, the others mostly complete a name.
- Row lengths stay at 0.94 to 1.06 of ordinary tokens.

So T = 1.5 is distributed by the numbers. The next section shows that it does not act so.

## 3. Do the other tokens matter?

**All tokens against only the strongest tokens of the same loop**, changed confident choices:

| Difference | Exact | Exact and clear | Both followed |
|---|---:|---:|---:|
| T = 0.25 | 0 | 0 | 0 |
| T = 1 | 0.00 | **−0.03** [−0.06, −0.00] | −0.00 |
| T = 1.5 | −0.03 [−0.06, −0.00] | **−0.07** [−0.12, −0.03] | −0.02 [−0.05, −0.00] |
| T = 2.5 | −0.07 [−0.15, 0.01] | −0.04 [−0.08, −0.01] | −0.19 [−0.31, −0.07] |

**Interventions**, 32 categories drawn before the run, 28 with values, all seeds with a valid answer:

| Exact / exact and clear | T = 1 | T = 1.5 | T = 2.5 |
|---|---:|---:|---:|
| Complete row | 0.65 / 0.23 | 0.59 / 0.17 | 0.19 / 0.04 |
| **Without the strongest token** | **0.06 / 0** | **0.10 / 0** | 0.06 / 0 |
| **Other tokens replaced at random** | **0.65 / 0.23** | **0.55 / 0.16** | 0.13 / 0 |

**Unsure first rows show no benefit either.** Where the first row at T = 1.5 mixes over 20 tokens (2,316 seeds), exact is 0.43, against 0.79 for the strongest-token loop on the same seeds.

**Measures that do not depend on the written answer** (exploratory, paired over 132 categories, 32 seeds, against the strongest-token loop):

| | T = 1 | T = 1.5 |
|---|---:|---:|
| Nearest kind valid | −0.04 [−0.06, −0.02] | −0.11 [−0.14, −0.07] |
| Different valid kinds | +0.30 [0.15, 0.46] | +0.23 [0.02, 0.45] |
| **Different valid *and clear* kinds** | **−0.17** [−0.28, −0.06] | **−0.48** [−0.62, −0.34] |

- The extra kinds are unclear codes. An unclear code lies between neighbors, so its nearest name changes easily. This is no added choice.
- **One small trace of meaning.** A mixed row can break the spelling: *Quetzalcoatl* becomes *Quzozte*, *Coq au vin* becomes *Coqquilles*. In these cases the complete row names a valid kind more often than its own strongest tokens (T = 1: +0.09 [0.05, 0.14], T = 1.5: +0.08 [0.04, 0.11]). The rest of the row repairs a part of the damage that the mixing caused. The strongest-token loop is still better there (valid 0.67 against 0.50 at T = 1).

**Distributed contributions have not demonstrated additional value.** This holds for softmax means of the embedding matrix at these four temperatures. It does not exclude other distributed states.

## 4. Length and end

All seeds with a valid answer, confident or not. Exact / exact and clear.

| | Seeds | Strongest token | T = 1.5 | Exact code (control) |
|---|---:|---:|---:|---:|
| All | 2,319 | 0.80 / 0.44 | 0.56 / 0.23 | 0.83 / 0.57 |
| One token | 222 | 0.65 / 0.22 | 0.41 / 0.03 | 0.68 / 0.35 |
| Two to four tokens | 1,895 | 0.82 / 0.50 | 0.57 / 0.26 | 0.85 / 0.60 |
| **More than four tokens** | 202 | **0.42 / 0.03** | 0.23 / 0 | 0.69 / 0.55 |
| Shares its first token with another answer | 340 | 0.80 / 0.56 | 0.47 / 0.23 | 0.87 / 0.69 |

- **The first token is not the kind.** Answers with one shared first token are told apart. Later rows do real work.
- **Rows after the end do damage.** One-token answers fall from 0.65 to 0.05 with four rows. 90% of the loops end by themselves within four rows: 7% with one row, 37% with two, 35% with three.
- **Names over four tokens are cut** (*Labrador Retri*). More rows would cost nothing in training, but this was not tested.
- The known length gives no gain (0.48 against 0.48 exact and clear for T = 0.25).

## 5. Where a kind is lost

| Place | Finding |
|---|---|
| Choice to rows | No loss with the strongest token. At T = 1.5, 37% of the loops spell another answer than the encoder's own |
| 12 layers read by Krea 2 | The lowest similarity is in the first three layers. Soft against own strongest tokens, changed answers: 0.86 to 0.96 at T = 1, 0.76 to 0.93 at T = 1.5, 0.50 to 0.85 at T = 2.5 |
| 512 values | **No loss of the choice.** Own answer nearest among the answers of its category: 0.94 before and 0.94 after |
| Clearness | 0.48 against 0.64 for the control. The rows begin with a capital letter and no space, unlike the reference names. In the check on training answers, this spelling alone gives cosine 0.88 to the usual one, and 28% clear |

So the remaining gap in clearness comes at least in part from the spelling of the references, not from a weak choice.

## 6. What the mechanism can do

**The strongest-token loop is an implicit, vocabulary-mediated token selection.** The encoder writes a short name inside itself and reads it again. The effect is that of a prompt with this name added. It needs no list, no second model, no training and at most four one-token steps.

| 32 seeds for each category | Strongest token | Unchanged request |
|---|---:|---:|
| Nearest kind valid | 0.76 [0.72, 0.81] | 0.86 |
| Different valid kinds | 3.4 [3.1, 3.6] | 0.86 |
| Different valid and clear kinds | 1.4 [1.1, 1.6] | 0.29 |
| Different valid *encoder* answers that arrive | 2.1 [1.8, 2.4] (control 2.2) | – |

**The bottleneck moves.** Transmission into the code now nearly equals the control. The next limits are the images, and the small number of different choices that the random push makes (3 to 4 kinds in 32 seeds, a quarter of the codes invalid).

This page approves no production use. The strongest-token loop selects by vocabulary at runtime. Whether that is an acceptable final design is an open project decision.

## 7. Can the loop teach a smaller part without the vocabulary?

**Possible as data, but without a present reason.**

- **What exists.** Each T gives single transitions from a state to the next row, about 11,700 at T = 1. They and the states between them are kept. They belong to *evaluation* categories, so they may not train anything. For training categories, the first transition can be computed from saved states and the matrix on a CPU. The later ones need a new encoder run.
- **The hard step stays the same.** The first row contains the choice. Its function is a sharp competition between 151,669 stored directions. Three learned maps have tried to replace this competition, and none has found new kinds well. Steps two to four are easier (about two tokens mix), but they do not hold the choice.
- **No saving.** The matrix is already in memory as part of the encoder. A student would save one matrix product for each row.
- **What would give a reason:** the project excludes vocabulary selection at runtime, *and* images show that the loop is worth copying. Then the target should be the complete conditioning rows of the strongest-token loop, not mixed rows. The mixed ones are worse targets.

## 8. One recommendation

**Done, see the [result](krea2-recurrence-images.md): a small image test of the strongest-token loop, at most 5 GPU minutes.** No further work on temperatures, mixtures or students before it. The rows go to Krea 2 directly as the 12 layers. The 512-value code and the reader are not needed for this mechanism.

30 Turbo images: five categories drawn by a fixed rule from the 132, two semantic seeds each, also drawn by rule and *not* chosen for a good answer. One diffusion seed for each category.

| Images | Arm | Answers |
|---:|---|---|
| 5 | Unchanged prompt | The generic default |
| 10 | Strongest-token rows, own end | Does the internal choice reach the image? |
| 10 | The same answer as ordinary prompt text (control, supplies the name) | Can this prompt and kind work at all? |
| 5 | T = 1.5 on the first seed | Does a distributed row act differently in images? |

| Outcome | Next |
|---|---|
| The loop shows its kinds as often as the control, and more kinds than the unchanged prompt | The path works from prompt and seed to image. Then: more and better choices for each category |
| Control and loop both fail | The known competition between category words and name limits both. [Weakening the category](krea2-attenuation-images.md) comes next |
| Only the loop fails | The loss is in the rows behind the prompt |
| T = 1.5 is better than the strongest token | The mixture must be studied again, against the present finding |

Ten pairs can show a large difference only. In an [earlier test](krea2-control-images.md) the full name reached a recognizable kind in only 2 of 8 images, so the control is necessary.

## Repeat

`python -m semantic_expansion.slots.encoder_recurrence measure` (GPU), then `read`, `blind`, `judge`, and `mixing.py` for the exploratory values. Results: [`results/krea2-encoder-recurrence/`](../../results/krea2-encoder-recurrence/). Rows, codes and states between the rows stay outside the repository.
