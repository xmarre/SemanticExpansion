# Continuous feedback: soft choices near one token work, a linear map without the vocabulary does not

**The fixed decision cannot be read, because its positive control failed.** Two questions to the encoder should agree on the kind. They agreed on none of 293 real names. By the fixed rule every form is therefore "not shown", including the sampled tokens, and this says nothing about the forms.

**A second reading of the same data, chosen after the run, gives a consistent picture.** It uses the third question, which names 98 to 100% of the real names. It is exploratory.

1. **A vector does not have to be a vocabulary entry.** Blended choices that lie near one token carry a kind as often as the token itself.
2. **The map without a vocabulary step does not work.** It already fails where the right word is known, so it says little about selection.
3. **The encoder reads more than Krea 2 would get.** Many vectors are read as a kind while their fused state matches no name.

No images, no gradient training. Protocol: [`krea2-continuous-feedback.md`](../experiments/krea2-continuous-feedback.md). Data: [`results/krea2-continuous-feedback/`](../../results/krea2-continuous-feedback/).

## The reader

| Question | Real names, `place` | Real names, `ask` | Finding |
|---|---|---|---|
| `kind`: which kind is named directly before? `none` allowed | 0% | 28% | Answers `none` |
| `repeat`: the last words | not counted, right in some samples | 0 in the samples | Mostly repeats the category, or words of the question |
| **`member`: which member of the category was mentioned last?** `none` allowed | **98%** | **100%** | Works |

`place`: rows inside the prompt. `ask`: rows after the assistant header. The failure of the first two questions is a fault of their wording and not of the rows.

**The working question on known answers:**

| Rows | Named correctly, `place` / `ask` | Any valid kind | State matches a listed name |
|---|---|---|---|
| Real names | 98% / 100% | 98% / 100% | 100% / 50% |
| Rebuilt by the map, word announced | 7% / 19% | 26% / 21% | 0% / 0% |
| Average of several names | – | 38% / 25% | 0% / 0% |
| Blend of two names | 57% / 58% (one of the two) | 65% / 63% | 22% / 0% |
| Random | – | 3% / 0% | 0% / 0% |

- **It rejects random vectors, but not averages.** An objective that only asks this question would reward some averages.
- **The yes-or-no question is weaker still.** It accepts 88% of the averages and 62% of the random vectors at `place`.
- **Only one of three wordings works.** By the protocol's own standard, this is a weak basis for a training objective.
- Blends often read as a merged word, such as `guimunk` for guinea pig and chipmunk. Such answers count as unclear.

## Forms of feedback

12 development categories, 16 seeds. Valid kinds by the working question. "Like its token" means that the fused state is as near to that of the token as two readings of one name (distance 0.11).

| Form | Valid, `place` / `ask` | Different kinds, median | Like its token | Median distance to its token |
|---|---|---|---|---|
| `hard`: sampled tokens (prompt expansion) | 58% / 91% | 3 / 3 | – | 0 |
| `soft-0.25` | 58% / 90% | 3 / 3 | 97% / 97% | 0.000 / 0.000 |
| `soft-0.5` | 55% / 86% | 2 / 3 | 84% / 92% | 0.003 / 0.000 |
| `soft-1.0` | 55% / 85% | 3 / 3 | 61% / 81% | 0.057 / 0.005 |
| `mean`, no seed | 58% / 92% | 1 / 1 | 83% / 75% | 0.009 / 0.004 |
| `map`, no seed | 17% / 17% | 0 / 0 | 0% | 0.81 / 0.42 |
| `map`, best seeded form | 16% / 20% | 1 / 0 | 0% | 0.83 / 0.43 |
| `random` | 3% / 0% | 0 / 0 | 1% / 0% | 0.71 / 0.62 |

- **Soft choices act like their dominant token.** With a valid word as dominant token, the reader names the same kind in 90 to 100% of cases. At the highest temperature, about 14 entries contribute at `place` and 3 at `ask`, and the cosine to the nearest entry is 0.86 and 0.95.
- **So an exact token is not needed, but a concentrated choice is what was tested.** Even the plain mean is usually near one token, because the encoder's distribution is narrow.
- **This is no candidate for the goal.** A soft choice weighs the whole vocabulary at runtime. It selects a word without printing it.
- **The map gives a weak signal and no variety.** The best form at `place` beats random vectors in 8 of 9 categories that differ (p = 0.04, unplanned, several forms compared). Its kinds are mostly the usual ones, such as bicycle and carriage. No state of it matches a listed name.

## Stages, each on its own

| Stage | Judgement | Evidence |
|---|---|---|
| 1. Distribution | **Good after an instruction, moderate in the prompt** | 91% and 60% valid words |
| 2. Selection by a seed | **Works, but narrow** | 2.4 to 2.8 effective kinds. Noise on the vocabulary scores cannot add kinds that the encoder hardly considers |
| 3. One vector, one kind | **Shown near a token, not shown elsewhere** | Soft forms against the map |
| 4. Coherent 12 taps | **Yes for soft forms.** The map's rows are far from their token at every tap | Similarity 0.80 at tap 2, 0.87 at tap 35 for `soft-1.0`; 0.14 to 0.32 for the map |
| 5. Interface to Krea 2 | **The place matters** | Real names match their ordinary state in 100% at `place`, 50% at `ask` |

**Does the second pass turn a prediction into useful taps?** For soft choices, yes: all 12 taps come close to those of the read word, including 29 and 32, which [carry most of the way](krea2-tap-transfer.md#does-the-fusion-favor-one-group). The later taps are slightly closer than the first, so the encoder sharpens a blend a little, but does not repair a wrong vector.

**After the assistant header, names are less compatible.** Their late taps fit the early ones worse (rank 0.88 against 0.64). Rows at `ask` also start with a capital letter and no space, so position and spelling are not separated. An instruction *before* the rows inside the prompt was not tested.

**Normal lengths prove little.** The random vectors and the map have the usual input length by construction, and carry almost no kinds.

## Why the map fails

| Check | Value |
|---|---|
| Fit | 5,609 pairs, 2,377 different tokens, effective rank 560, condition number 828 (6.7 × 10⁷ without ridge) |
| Variation of the input states | Participation ratio 8.9: a few directions dominate |
| Right token nearest, training names | 87% |
| Right token nearest, development names | 12% at `place`, 29% at `ask` |
| Tokens that occur in the fit | 27% and 51% |
| **Tokens that do not occur** | **1% and 5%** |

- **It stored the tokens of its fit and learned no general rule.** The rule "expected word to its input vector" was never shown, although the word was announced. The announced word had a probability of 69% and 89%.
- **It is not just the average.** For a generic prompt, its cosine to the probability-weighted mean is 0.18 and 0.28, and to the average name 0.23 and 0.41. Most of the vector is neither.
- **The chosen ridge weight is the largest of the five**, so a better one can lie outside the range. The nearest token was right more often with the second largest.
- **A linear map has a second limit.** If a state holds several kinds, a linear map returns a mixture of their vectors. A choice needs a nonlinear step before or inside the map.

**Not refuted:** maps with broader data, nonlinear and recurrent feedback, learned internal codes, and vectors far from every token.

## Several rows

- Every draw was a sequence: each row was computed from the state after the earlier rows, on average 1.3 to 2.5 rows.
- The first rows alone were judged with the two failed questions only. **One row against several rows is therefore not answered.** Several coordinated rows from one state were not tested.
- By name length, the map rebuilds 9, 8, 4 and 6% of names with one to four tokens at `place`. There is no trend, and all values are low.
- One of two blended names is read in 65% of pairs with two tokens and 29% with four. Longer blends mix more.

## Chains: no gain from the context

| Form | Different valid kinds in a chain of four | Four independent draws |
|---|---|---|
| `hard` | 0.85 | 1.44 |
| `soft-0.5` | 0.85 | 1.42 |
| `map-last-1` | 0.29 | 0.37 |

**Asking for `, a` again does not start a list.** The encoder continues with a scene or repeats: `mouse`, then `gray mouse with a`. For `tropical plants` some chains do list kinds (`fern`, `banana plant`, `coconut palm`, `cactus`). The [13 kinds of a list](krea2-encoder-knowledge.md#knowledge-choice-and-access) came from an explicit instruction. Avoiding earlier kinds is thus a behavior of the *instructed* list, and not a property of the context alone. A chain inside an instructed list was not tested.

## Consequences

| Mechanism | After this result |
|---|---|
| **Second pass through the encoder** | **Stays the leading construction.** It builds complete taps from a vector near a word, also from an inexact one |
| Linear map from the state | **Rejected as fitted.** Its data cover too few tokens |
| Nonlinear or recurrent feedback | **Next candidate.** It has to learn two things apart: the general rule from a prediction to an input vector, and a seeded choice |
| Learned internal codes | **More relevant.** The working vectors are concentrated. A small set of learned codes, without names, can give this concentration. A code for each named concept would be a dictionary and is outside the goal |
| Several coordinated rows | Open |
| Complete states without the encoder | Fallback, if no general rule from state to vector can be found |
| Diversity by exclusion | Not by repetition of a cue. Only inside an instructed list, or with a trained penalty between rows |

**Signals for a later objective.** No single one is sufficient, and no training should start with them yet.

| Requirement | Candidate signal | State |
|---|---|---|
| One valid kind for each sample | `member` question | Rejects random vectors, accepts 25 to 38% of the averages |
| Category | Yes-or-no question | Works on real names, not on vectors |
| **Specific for Krea 2** | Distance of the fused state to the state of the *answered* name | Needed. It separates "is read" from "arrives". Measured here only for listed names |
| Coverage | Energy distance between sets | [Tested on known answers](krea2-tap-transfer.md#training-objective-corrected), blind to blends |
| Variety over seeds | Number of different answers | Usable once single samples are valid |
| Natural states | Agreement of the tap groups | Weak: averages and blends look normal |
| Original conditioning kept | By construction, rows are only added | Holds |

## Recommended next experiment

**Done since:** [the broad reconstruction](krea2-reconstruction.md). A general rule exists for single words, and not yet for names. The plan below is kept as it was.

**Can a general rule from prediction to input vector be found at all?** Repeat only the reconstruction, with broad data and no selection. Inference only, no images, no gradient training. It needs approval.

- **Fit:** the same closed form on about 20,000 different announced words from the vocabulary, instead of 2,377 tokens from names. A second closed-form fit with fixed random nonlinear features tests whether linearity is the limit.
- **Test:** the 12 development categories, with all their tokens left out of the fit.
- **Measures:** the `member` question, and the distance of the fused state to that of the announced name.
- **Order:** first check the questions on 20 real names, and stop if they fail. This check would have saved the fixed decision here.

| Outcome | Next |
|---|---|
| At least 50% of the announced names are rebuilt, in answer and state | The construction works. Then add a seeded nonlinear choice, for example learned codes, and ask for a small training |
| Only the nonlinear fit works | The same, with a nonlinear feedback module |
| Both fail | A closed form is not enough. Compare a small trained feedback module with learned complete states, before any image test |

Estimate: 3 to 5 minutes. The present run needed 31 seconds for loading and fitting 5,609 pairs. **Images of soft choices are not recommended now**, because they would test hidden word selection.

## Run and limits

- One GPU process: 8.8 of 15 minutes with loading and evaluation, all 44 parts complete. Peak 28 GiB on the whole card. Model files and the earlier slot results are unchanged.
- **The second reading was chosen after samples had been seen.** Its labels were written before its counts, but the labeler had seen samples of three categories together with their form. A language model wrote all labels, and no person checked them.
- The `member` question names the category. A reader can guess a common member from a vague vector, so the usual kinds in the map's answers are weak evidence.
- The state check needs a listed name with an equal number of tokens. Many valid answers, such as `mouse`, are not listed. The 0% for the map is a statement about listed names.
- 16 draws for each category measure variety only roughly.
- Nothing here shows an effect on images.
