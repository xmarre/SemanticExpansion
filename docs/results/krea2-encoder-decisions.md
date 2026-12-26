# Fitted on the encoder's own choices, a fixed map still does not follow them. A sharp competition is missing

**Fixed verdicts: the code does not follow the choice, is not shown better than the map from named requests, and does not reach the first token with the category.** The map now saw 16,276 choices of the encoder itself, in 960 training categories. On 132 unseen categories the code follows both of two different choices in 24% [15, 34] of the pairs (before 15%, random pairing 5%). A changed choice is exact in 14% [7, 20], the same as before and close to the unchanged code (12%).

**The change of the state does point the right way.** For two different choices, the difference of the two codes points from one kind to the other in 86% [80, 91] of the pairs. Chance is 50%. For kinds that the fit never saw it is 85%. But this change is small beside the part that all seeds of a category share, and it carries much that belongs to no kind.

**Why the map fails, exploratory.** The encoder makes a choice by a *competition*: the highest score wins, however small its lead. A linear map cannot do this. It passes on a mixture. In a test on the saved states, the same fit got the encoder's own scores with a competition of growing sharpness. The exact kinds rose steadily from 9% to 40%, the followed pairs from 7% to 55%. This test reads the vocabulary and is a diagnosis only.

**No image test follows.** No code of a seeded choice is clear.

[Protocol](../experiments/krea2-encoder-decisions.md), fixed before the run. One GPU run, 98.6 s with loading, of 180 s. Fits 169 s and the exploratory test 135 s on the CPU. No gradient training, no images. The 25 reserved categories stay unread.

## 1. What the fit has seen

| | |
|---|---:|
| States (960 categories, unchanged request and 16 seeds) | 16,320 |
| Finished answers | 16,276 |
| Different answers | 4,074 |
| Effective number of answers (exponential of the entropy) | 2,357 |
| Different confident answers other than the unchanged one | 1,114 |
| Different answers in a category, mean | 4.9 |
| Share of the most common answer of a category, mean | 59% |
| Categories with at least 2 / 3 different confident answers | 662 / 291 |
| The same, only answers listed as valid for the category | 160 / 30 |
| Answers listed for the category / in another list / in no list / unfinished | 5,662 / 2,663 / 7,951 / 44 |

- **The raw number overstates the material** about fourfold for different answers, and about fifteenfold for confident alternatives.
- **Unlisted answers:** of 200 drawn at random from the 3,587 unlisted pairs of category and answer, 132 were read as valid, 17 as too general, 40 as wrong, 11 as unclear. So most of them are usable. Invalid answers stay in the fit: the translator must follow what the encoder says, whatever it is.
- **Overlap with the evaluation:** 139 of 868 different answers in unseen categories also occur in the fit, and 101 of 413 in the 64 training categories left out. Most evaluated choices are new kinds.

## 2. Does the code follow the choice?

132 unseen categories, 32 seeds each, states, letters and rules of the [test before](krea2-encoder-translation.md). Means over categories.

| Code from | **Both choices followed** (48 categories) | **Changed choice, exact kind** (72) | Among the first five (72) | Direction between two choices (48) | All seeds: nearest kind valid (132) |
|---|---:|---:|---:|---:|---:|
| Named requests only (test before) | 0.15 | 0.14 | 0.39 | 0.86 | 0.76 |
| Own choices, not balanced | 0.14 | 0.09 | 0.32 | 0.82 | 0.52 |
| Own choices, balanced | 0.18 | 0.13 | 0.34 | 0.84 | 0.68 |
| Own choices, final state before the output matrix | 0.14 | 0.11 | 0.32 | 0.86 | 0.63 |
| Own choices, all three states | 0.17 | 0.13 | 0.36 | 0.85 | 0.67 |
| **Own choices and named requests (main fit)** | **0.24** [0.15, 0.34] | **0.14** [0.07, 0.20] | 0.44 | 0.86 | 0.79 |
| *Random pairing in the category* | 0.05 | 0.12 | – | 0.50 by design | – |
| *Code of the unchanged request* | 0 | 0.12 | – | – | 0.83 |
| *First token (diagnosis)* | 0.69 | 0.07 | 0.16 | 0.82 | 0.07 |
| ***First token and generic state (diagnosis)*** | **0.55** [0.42, 0.67] | **0.40** [0.29, 0.51] | 0.59 | 0.89 | 0.63 |

- **Against the map from named requests:** both followed +0.09 [−0.02, 0.20], exact 0.00 [−0.05, 0.04]. Among the first five, the gain is small but clear: +0.06 [0.01, 0.11].
- **Against first token and generic state:** −0.30 [−0.42, −0.19] and −0.27 [−0.37, −0.16].
- **"Both followed" and "direction" compare two given kinds. "Exact" finds one kind among 13,754.** Only the last one would be enough for a runtime.
- **Balance helps** in left-out training categories (0.11 to 0.14 exact answers) and brings back valid kinds. **The final state adds nothing.** It was read again for this run, and 2.1% of its seeds gave another first token than the saved ones, by rounding.
- **New kinds:** changed choices are exact in 12% for kinds outside the fit (63 categories) and 20% for kinds in it (18 categories). With own choices alone 9% and 29%. A part of the small success is recognition of trained kinds.
- **Collapse to the unchanged answer is not the fault.** Only 6% of the changed choices stay at the original kind. Most codes lie between kinds.
- **Different valid answers translated:** 0.54 for each category, against 0.30 with the unchanged code and 0.85 with the first token.
- **Pairs with one first token** exist in only 6 categories. There the direction is right in 94%, where the first token alone can say nothing. So the state holds more than the first word. The support is small.

The 64 training categories left out of the fit agree: 0.22 and 0.17 for the main fit, 0.57 and 0.37 for first token and generic state.

## 3. Does the change of the state carry the change of the kind?

Partly in its direction, not enough to find the kind.

| Map | Start | Both followed | Exact | Direction | Cosine with the true change |
|---|---|---:|---:|---:|---:|
| Generic state and change → code | none | 0.14 | 0.13 | 0.75 | 0.05 |
| Change → change of the code | predicted | 0 | 0.12 | 0.70 | 0.06 |
| Differences inside a category | predicted | 0.00 | 0.12 | 0.71 | 0.07 |
| Differences inside a category | **exact, oracle** | 0 | 0.04 | 0.65 | the same |
| Main fit, for comparison | none | 0.24 | 0.14 | 0.86 | 0.10 |
| *First token and generic state* | none | 0.55 | 0.40 | 0.89 | 0.25 |

- The maps of the change predict steps that are far too short. With the exact start, 82% of the changed choices stay at the original kind. **So the poor start is not the reason.**
- The first map holds the same information as the pair of states. Its lower values come from the ridge weight.
- **A seed moves the state equally far whether the answer changes or not** (median 28.1 against 27.1), and with equal shares in the main directions between categories and between named kinds (15% against 14 to 15%, a random vector 1%). The size and the rough direction of the step do not tell that a choice changed. A small lead in the scores does.

## 4. Named and own states for the same answer

For 1,228 answers in training categories and 219 in unseen ones, the squared difference between the named and the own state splits as follows: 5% is the same for all requests, 33 to 35% belongs to the category, and **61 to 62% belongs to the single kind**. No shared component of the request format can be removed to make them equal. A linear map from own to named states finds the right named state in 14% of the unseen answers, the plain difference in 21%, chance is 7%.

A named request puts one kind into the state. A state before a choice holds several candidates at once.

## 5. Size, shape, or competition? Exploratory

Made after the verdicts, on the saved states. Unseen categories.

| Change to the fit | Both followed | Exact |
|---|---:|---:|
| Main fit | 0.24 | 0.14 |
| Its change times 2 / 4 / 16 | 0.34 / 0.41 / 0.53 | 0.17 / 0.10 / 0.04 |
| Gaussian kernel regression on the same states | 0.12 | 0.11 |
| *Softmax over token scores at T = 64 (almost linear), with the generic state* | 0.07 | 0.09 |
| *T = 8* | 0.18 | 0.12 |
| *T = 4* | 0.24 | 0.19 |
| *T = 2* | 0.39 | 0.28 |
| *T = 1 (the encoder's own probabilities)* | 0.53 | 0.36 |
| *T = 0.25 (almost the first token)* | 0.55 | 0.40 |

- **Size alone does not help.** A larger change separates two given kinds and moves away from every real kind.
- **A general smooth nonlinearity does not help.** The best setting lay at the edge of the small grid, so this does not close all nonlinear maps.
- **Competition does.** All softmax rows get the same state and the same fit. Only the sharpness differs. The scores are linear in the final state, so everything needed for the higher values is in that state.
- **Limit:** the 151,000 rows of the vocabulary matrix are pretrained directions for almost every word. A competition over fewer, learned directions could lose much of this. The softmax here covers only the tokens that were a first token somewhere in the data, evaluation included.

## 6. Why are the codes unclear?

Exact recovery did not improve, so the averaging is not the main fault. It is a second one:

- **Also on rows of the fit itself** the main map is exact in 56% and clear in 10%. Exact codes are clear in 73%.
- **Its output has a median length of 0.76** where every target has length 1. Squared error rewards such middle positions.
- **With the known first token, still no code is clear.** So a competition alone would not give a code ready for images. The objective must also reward one kind against its neighbors.

Nothing here shows whether 512 values are too few. The exact codes pass the same check.

## 7. Architecture and one recommendation

**The frozen encoder chooses, a small part translates: this stays. A linear translator is closed for this encoder row, with either kind of training material.** The translator needs two things that no closed-form fit here has: a sharp competition, and an objective that rewards one clear kind.

**Done, see the [result](krea2-encoder-competition.md). Recommended, one training run on the saved states of at most 5 GPU minutes, needs approval.** No encoder, no images, no new data. A small network reads the unchanged and the seeded state. Its core is a softmax over a learned memory of about 2,000 directions, with several heads, followed by a small network that writes the 512-value code. It never reads names or the vocabulary at runtime. The objective compares the output with the right code against the codes of all other answers, those of the same category first. Training data: the 16,276 own choices, balanced, and the 13,000 named requests. Three arms with one budget:

1. **Learned memory**: the proposal.
2. **The same objective with a linear map**: tells whether the objective alone is enough.
3. ***The same network with the first token as an input***, a diagnosis: the most that this target can give.

| Outcome on unseen categories | Consequence |
|---|---|
| Arm 1 near 0.55 and 0.40, with clear codes | Images from these codes |
| Arm 1 well below arm 3 | The competition needs the pretrained directions of the vocabulary. Then a decision about the project rule is due: whether a continuous mean of token embeddings inside the encoder, never turned into a word, counts as vocabulary-based selection |
| Arm 3 also unclear | One step from one row cannot build a kind. Then the encoder must build it: a feedback step that writes a row and reads on, trained with the pairs saved here |

**Main risk:** 4,074 answers are few for a learned memory, and trained kinds already do better than new ones. A set of training categories left out of the training stops it early.

**Not recommended now:** more seeds in the same categories (59% of the answers repeat), images from the present codes, and other layers of the same row (three choices gave the same result).

## Repeat

`python -m semantic_expansion.slots.encoder_decisions prepare`, `collect`, `fit`, `blind`, `judge`, then `sharpen.py` and `sharpen_score.py`. Values, blind lists and letters: [`results/krea2-encoder-decisions/`](../../results/krea2-encoder-decisions/). States, codes and the 12 conditioning layers of 6,093 answers stay outside the repository.
