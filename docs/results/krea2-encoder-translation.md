# The map reads a name in the request. It does not follow the encoder's own choice

**Fixed verdicts: named requests transfer, the seeded choice is not followed.** One closed-form map turns the last request row of a *named* request into the right code in 68% of 132 unseen categories, among 13,754 kinds. For the encoder's *own* seeded choices, the code follows both of two different choices in only 15% of the pairs.

**Why.** The map learned to read the kind that stands in the request, not the kind that the encoder is about to answer. This shows where the two differ: if a named request names one kind and the encoder answers another, the code is the *named* kind in 54% and the *answered* kind in 8% (84 requests whose answer has a reference).

**The choice itself is not lost.** Its first token, with the category, gives the right kind of a changed choice in 34%, against 14% for the map. This comparison reads the vocabulary and is a diagnosis only. The encoder makes this token from the same row, with one more layer. So the row very likely holds more about the choice than the map uses.

**No image test follows.** Almost no code is clear enough: 3% of the named ones, none of the seeded ones, against 73% of exact codes.

[Protocol](../experiments/krea2-encoder-translation.md), fixed before the run. One GPU run, 133 s with loading, of 180 s. Fits on the CPU. No gradient training, no images. The 25 reserved categories stay unread.

## 1. Does the code follow the seed?

132 unseen categories, 32 seeds each. Main value: two seeds of one category give different confident valid kinds; both codes must lie nearer to their own kind than to the other one. Means over categories, 95% intervals.

| Code from | **Both choices followed** (48 categories) | Changed choice, exact kind (72) | Among the first five | All seeds: nearest kind valid | Different answers translated, for each category |
|---|---:|---:|---:|---:|---:|
| **Layers 32 and 35, linear (chosen fit)** | **0.15** [0.08, 0.23] | **0.14** [0.07, 0.21] | 0.39 | 0.76 | 0.48 |
| Layer 32 alone | 0.11 [0.06, 0.17] | 0.16 | 0.38 | 0.74 | 0.48 |
| Layer 35 alone | 0.18 [0.10, 0.26] | 0.12 | 0.38 | 0.75 | 0.52 |
| Layers 32 and 35, random features | 0.19 [0.11, 0.28] | 0.14 | 0.39 | 0.74 | 0.47 |
| *Random pairing inside the category* | 0.05 | 0.11 | – | – | – |
| *Code of the unchanged request* | 0 | 0.11 | – | 0.80 | 0.30 |
| *Linear map from the prompt* | 0 | 0.06 | 0.20 | 0.80 | 0.20 |
| *First token (diagnosis)* | 0.76 | 0.05 | 0.17 | 0.05 | 0.11 |
| ***First token and generic state (diagnosis)*** | **0.52** [0.40, 0.63] | **0.34** [0.24, 0.45] | 0.52 | 0.65 | 0.89 |

- **There is a weak trace of the choice.** The main value lies above random pairing by 0.10 [0.04, 0.16]. But a changed choice is not exact more often than with the unchanged code (+0.03 [−0.03, 0.09]). The rule for "in part" needs both.
- **A valid nearest kind means little here.** The unchanged code has the highest share. A map that ignores the seed would look good by validity alone.
- **It is not only the new category.** Seeded requests of 64 training categories *inside* the fit give 0.14, and of 64 categories left out 0.24, both on few categories (12 and 20). The step from a name to a free choice breaks the map, not the step to a new category.
- **It is not only low confidence.** Exact kinds of changed choices rise slowly with the probability of the answer: 10%, 14%, 14%, 19% in the four quarters.
- **Pairs with the same first token** occur in only 6 categories: 0.32 [0.02, 0.65]. No conclusion.

### What the encoder chose, all 4,224 seeds

| | Confident (at least 0.5) | Not confident |
|---|---:|---:|
| The original answer | 1,199 | 739 |
| **Another valid kind** | **330** | 1,008 |
| Too general | 245 | 268 |
| No valid kind | 62 | 373 |

Of the 330 confident alternatives, **250 (76%) have a reference** and could be judged. The other 80 are valid and not counted as failures. Each category has 1.7 different confident valid answers over 32 seeds, and 4.3 at any probability.

**End to end, nothing removed:** 0.48 different valid answers for each category are translated to their exact kind, against 0.30 without any seed. With the demand of a clear code it is zero for every map from states.

## 2. Named requests: the state holds far more than the next token

| Named requests, exact kind | Requests | Layer 32 | Layer 35 | **Both** | First token and generic state | Exact codes |
|---|---:|---:|---:|---:|---:|---:|
| Training categories left out of the fit | 1,147 | 0.77 | 0.71 | 0.76 | 0.24 | 0.95 |
| Withheld kinds of fitted categories | 1,800 | 0.76 | 0.69 | 0.74 | 0.17 | 0.96 |
| **Unseen categories** | 1,784 | 0.70 | 0.64 | **0.69** | 0.21 | 0.94 |
| … kind in the fit | 141 | 0.81 | 0.77 | 0.81 | 0.39 | 0.98 |
| … **kind not in the fit** | 1,643 | 0.69 | 0.63 | **0.68** | 0.19 | 0.94 |
| … … and its first token begins no fitted kind | 149 | 0.57 | 0.54 | 0.56 | 0.13 | 0.87 |
| One token | 52 | 0.25 | 0.19 | 0.23 | 0.10 | 0.79 |
| Several tokens, first one unique | 72 | 0.64 | 0.61 | 0.60 | 0.15 | 0.92 |
| First token shared | 996 | 0.71 | 0.67 | 0.71 | 0.24 | 0.95 |
| Two or more tokens shared | 664 | 0.71 | 0.63 | 0.69 | 0.18 | 0.95 |

Shares of requests. Mean over unseen categories: 0.68 [0.65, 0.72].

- **Inside a group with the same first token,** the own kind is nearest in 90%, against 56% for first token and category, and 10% by chance. If the group is also limited to the same category: 87% against 44%, which is chance.
- **The two layers do not complete each other.** Layer 32 alone is as good as both for names. Layer 35 alone is a little weaker. For seeded choices, no difference is reliable.
- **Names of one token fail most.** Their codes are also poor targets: exact codes reach only 79%.
- The straight map beats the random features, also inside the fit (87% against 82%).
- **What "new" means here.** Kinds not in the fit also had no part in the space of the codes or in earlier readers, except kinds that stand in the 100 left-out training categories.

**Clear codes stay rare.** Among kinds in the fit, 29% of the named codes in unseen categories are clear, among new kinds 1%. The right kind is nearest, but the next one is almost as near: the median ratio of the two distances is 0.93, and 0.61 for exact codes. Regression pulls codes of new kinds toward the middle.

## 3. Named and seeded states differ although the answer is the same

Similarity of a seeded state to the named state of the *same* kind and category, relative to the mean named state there (unseen categories, layer 35):

| Seeded answer | Own named state | Other kinds | Own is the nearest | By chance |
|---|---:|---:|---:|---:|
| Confident, original | 0.20 | −0.02 | 31% | 7% |
| **Confident, changed** | **0.16** [0.10, 0.23] | −0.01 | **19%** [10, 30] | 8% |
| Not confident | 0.15 | −0.01 | 19% | 7% |

The states share a direction, but a small one. Confidence hardly changes it.

## 4. Does a fit on the encoder's own answers help?

Exploratory, after the verdict, on saved states and without the GPU. Own answers from the seeded *training* categories join the named requests or replace them. A relative form uses only the difference to the unchanged request.

| Fit | Both choices followed | Changed choice, exact |
|---|---:|---:|
| Named requests (other ridge weight) | 0.17 | 0.13 |
| Named requests, relative | 0.15 | 0.08 |
| Own answers | 0.09 | 0.02 |
| Named requests and own answers | 0.17 | 0.12 |
| Own answers, relative / both, relative | 0.01 / 0.01 | 0.08 / 0.07 |

**This does not decide the question.** The saved own answers cover only 198 kinds in 93 categories. The fit on names had 7,271 kinds. Three fits also took the largest ridge weight on offer, which means that they learned almost nothing.

## 5. Reading

**Supported**

- A late encoder state can carry an exact kind through one fixed map, for new kinds in new categories and beyond the first token. This holds if the request *names* the kind.
- For a free choice, the same map gives the region of the category and almost no choice.

**Likely, not proven:** the last request row holds two different things. One is the content that the encoder has read. The other is the word that it will write next. A named request fills both with the same kind. A seeded request changes only the second.

**Not shown**

- That the state holds *only* the next token of a free choice. Too few own answers, the capacity of a linear map, the target code and the shrinking of the regression remain possible reasons.
- Anything about images.

**Limits.** One seed vector is added to all category rows, one wording, one encoder. In 34 of 132 categories the strength reached its upper end, so the mean divergence is 0.21 bits and not 0.25. One language model read the 734 unlisted answers and kinds, no second reader. The protocol expected about 25% for random pairing. It is 5%, because codes of one category lie close together and one kind often wins both. The comparison with random pairing already contains this.

## 6. Architecture and one recommendation

**The separation stays the main hypothesis: the encoder chooses, a small part translates.** What changes is the training material. A translator fitted on *given* names learns to read names. It must be fitted on choices that the encoder made itself. This has an advantage over all earlier selectors: each state has exactly one right answer, the encoder's own. No list decides what is right, and no network must draw one kind out of many.

**Done, see the [result](krea2-encoder-decisions.md). Recommended, one GPU run of at most 3 minutes, needs approval:** collect the encoder's own seeded choices in all 1,024 training categories, about 16 seeds each at one fixed strength. For each, save (a) the state *before* the answer and (b) the states of the encoder after it has read its own written answer, at the layers that Krea 2 uses. Then repeat the same closed-form fit on the CPU, with the unseen states that are already saved. No gradient training, no images. The written answer is a training target only, never a part of the runtime path. The time follows from this run: 8,600 seeded rows and 13,000 rows for the strength took 73 s.

| Outcome on unseen categories | Consequence |
|---|---|
| Follows at least as well as first token and category (0.52 and 0.34) | The choice is readable without the vocabulary. Next: sharpen the codes, then images |
| Better than now, but below this | The row gives the first word, not the whole kind. Next: a small trained feedback step. The state writes a continuous row, the encoder reads it and goes on. Its training pairs are the ones saved in this run |
| No better than now | Direct translation from one row is closed for this encoder. Only the feedback step remains |

So the data serve both ways. The run also saves the row states themselves, so that a later map can aim at the conditioning rows of Krea 2 and not at the 512-value code.

**Not recommended now**

- *Images from the saved codes.* In an [earlier test](krea2-rebuilt-states-wide.md), 5 of 6 names below a ratio of 0.75 were drawn, and 1 of 5 above. Here the median is 0.93 for named and 0.98 for seeded requests.
- *A larger map on named requests.* The nonlinear fit is not better, and the fault lies in the material.
- *Several positions or recurrence at once.* They need the same training pairs first.

Random directions stay the source of the choice.

## Repeat

`python -m semantic_expansion.slots.encoder_translation prepare`, `measure`, `fit`, `blind`, `judge`, then `alignment.py` and `alignment_score.py`. Values, blind lists and letters: [`results/krea2-encoder-translation/`](../../results/krea2-encoder-translation/). States and codes stay outside the repository.
