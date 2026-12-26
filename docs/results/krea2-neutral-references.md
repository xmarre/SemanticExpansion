# Neutral references: the repaired judgment changes the picture

**Fixed verdict: the references pass, and the flows lie between kinds.** Exact codes find their own kind in 95.7% (287 of 300) among 13,754 neutral references. The limit was 80%. No flow gives clear kinds, also not on its training categories.

**Three conclusions change:**

1. **The linear map from the prompt finds the right region far better than was visible.** The kind nearest to its point is valid in 85% [77, 93] of 60 unseen categories. The earlier judgment showed 40%.
2. **The residual flow is better than the present flow under the repaired judgment:** 54% against 26% valid, +0.28 [0.17, 0.38], and 1.60 against 0.98 different valid kinds. But it does not beat random deviations of the same size (53%). The gain comes from starting at the map's point, not from the learned direction.
3. **The trace of the prompt is not a likely main reason for the missing decision.** A stored kind keeps nearly the same place after different prompts.

**Strongest limitation:** these are geometric readings. "Nearest kind valid" says that a code lies in the right region. It does not say that the code *is* this kind, and nothing here says what an image shows.

[Protocol](../experiments/krea2-neutral-references.md), fixed before the run. One GPU attempt, 43 s with loading, encoding and evaluation, of 5 minutes. No training, no images. 25 reserved categories stay unread. The [earlier verdict](krea2-residual-selector.md) "no difference shown" stays as the result of its own rule.

## 1. The references are valid

"The same kind" and "a valid kind" are two different measures. For the same 300 exact codes:

| | Earlier judgment | Neutral references |
|---|---:|---:|
| **Same kind** | 18.7% (56) | **95.7%** (287), [93, 98] over categories |
| Another valid kind of the category | 26% | 4.0% (12) |
| **Valid in total** | 45% | **97%**, mean of categories |
| Sibling / associated / unrelated | rest | 0.3% (1) / 0 / 0 |
| Clear (nearest at most 0.75 of the next distance) | 19% | 79% |

Both columns use the same letters. Of the 13 misses, none is a synonym. One is a broader or narrower form (*punch*, *center punch*). Examples: *ra* gives *zeus*, *noh mask* gives *oni mask*, *thrust stage* gives *proscenium stage*. The 13 cover 11 different pairs.

| Exact codes | Codes | Same kind | Clear |
|---|---:|---:|---:|
| Near / far categories | 150 / 150 | 95.3% / 96.0% | 79% / 79% |
| Trained / never-trained kinds | 33 / 267 | 93.9% / 95.9% | 67% / 80% |
| 1 / 2 / 3 / 4 / 5+ tokens | 28 / 137 / 91 / 29 / 15 | 86 / 96 / 97 / 100 / 100% | 61 / 76 / 88 / 79 / 80% |
| **Names with several senses** | 20 | 80% | 55% |
| Names with one sense | 280 | 97% | 80% |
| *All stored codes of listed kinds:* train / dev / near / far | 13,845 / 564 / 867 / 917 | 96.3 / 96.5 / 95.9 / 93.1% | 79 / 82 / 75 / 71% |

Median distance of an exact code to its own reference: 0.54. Median ratio: 0.61.

**The neutral prompt loses the sense of ambiguous names in part.** For names with several senses, the neutral code lies nearest to the middle of its own category in 15%, against 59% for other names. Most are still found, because no other name lies nearer. With 20 codes, the size of this effect is uncertain. Such names are poor neutral *targets*, even where they work as references.

**Wording and compression are no problem here.** With 1,756 candidates, the same 300 questions find their kind in 98.3% with the second wording and in 96.3% with the first. The complete pooled state without compression gives 97.7%, the mean over the tokens alone 99.0%, the last token alone 92.3%.

**Checks:** 256 stored readings repeated with a mean cosine of 0.99997. All 4,752 earlier answers of the selectors repeated exactly.

## 2. The saved selectors again

The same networks, prompts and seeds, 60 unseen categories, 5 answers each, blind reading. Mean over categories, 95% intervals over categories.

| Source | Valid before | **Valid now** | Different valid kinds before | **now** | Unrelated now | Clear now | Trained kinds now |
|---|---:|---:|---:|---:|---:|---:|---:|
| Present flow | 0.27 | **0.26** [0.18, 0.35] | 0.95 | 0.98 | 0.18 | 0 | 0.84 |
| Present flow, strength 0.5 | 0.35 | 0.58 [0.48, 0.67] | 0.88 | 1.50 | 0.02 | 0 | 0.56 |
| Present flow, strength 1.5 | 0.19 | 0.20 [0.13, 0.28] | 0.67 | 0.75 | 0.33 | 0 | 0.86 |
| **Residual flow** | 0.31 | **0.54** [0.45, 0.63] | 0.95 | **1.60** | 0.04 | 0 | 0.53 |
| Residual flow, last step | 0.31 | 0.56 [0.47, 0.65] | 0.88 | 1.60 | 0.04 | 0 | 0.52 |
| Residual flow, strength 0.5 | 0.41 | 0.71 [0.61, 0.80] | 0.85 | 1.30 | 0.02 | 0 | 0.41 |
| Residual flow, strength 1.5 | 0.22 | 0.37 [0.29, 0.45] | 0.85 | 1.35 | 0.17 | 0 | 0.63 |
| Random residual, same angle | 0.24 | 0.53 [0.45, 0.61] | 0.92 | 1.73 | 0.23 | 0.003 | 0.56 |
| Draws by similarity to the map* | 0.28 | 0.67 [0.59, 0.74] | 0.90 | **2.08** | 0.02 | – | 0.43 |
| **Linear map alone, one answer** | 0.40 | **0.85** [0.77, 0.93] | 0.40 | 0.85 | 0.02 | 0 | 0.32 |
| Exact codes | 0.45 | 0.97 [0.95, 0.99] | 1.72 | 4.08 | 0 | 0.79 | 0.11 |

*A control only. It picks from the stored list of names, which a runtime method must not do. Its answers are stored kinds, so clarity has no meaning.

| Difference | Valid, before | **Valid, now** | Different valid kinds, now |
|---|---:|---:|---:|
| **Residual − present flow** | +0.04 [−0.05, 0.13] | **+0.28** [0.17, 0.38] | +0.62 [0.28, 0.97] |
| of these, near / far | −0.01 / +0.09 | +0.15 [0.01, 0.29] / +0.41 [0.25, 0.55] | +0.53 / +0.70 |
| **Residual − random residual** | +0.07 [0.01, 0.14] | **+0.01** [−0.06, 0.08] | −0.13 [−0.43, 0.17] |
| Residual − draws by similarity | +0.03 [−0.04, 0.10] | −0.13 [−0.20, −0.06] | −0.48 [−0.83, −0.15] |
| Residual − linear map alone | −0.09 [−0.19, 0.01] | −0.31 [−0.41, −0.21] | +0.75 [0.48, 1.03] |

- **The learned direction** lowers unrelated answers against random deviations (0.04 against 0.23), but gives no more valid ones and not more kinds. More of its errors are siblings (0.31 against 0.17).
- **A shorter way** (strength 0.5) is more often valid and gives fewer kinds. All variants of the flow trade one for the other.

### Was the earlier judgment unfair?

**Yes, against methods that reach kinds outside the training text.** It could name a kind only if this kind was also stored after another category. This holds for 15% of all kinds.

| | Before | Now | All references |
|---|---:|---:|---:|
| Answers that name a kind stored after several categories: present flow | 34% | 29% | 15% |
| Residual flow | 31% | 19% | |
| Linear map | 30% | 15% | |

The present flow stays near trained kinds, so its value did not change (−0.01 [−0.06, 0.04]). The residual flow gained 0.23 [0.13, 0.32], the random residuals 0.29, the map's point 0.45. The order of the nine selectors is similar for the valid share (rank correlation 0.88) and less so for different valid kinds (0.60). Draws by similarity move from the fifth to the third place in the valid share and to the first place in different valid kinds.

**Older values from the clean stored codes have the same fault.** This concerns the [selector comparison](krea2-selector-comparison.md) and the [relation reading](../architecture/relation-supervision.md). Values near the training kinds are little affected, values of the linear map much. They were not computed again.

## 3. No answer is one kind

| Median of the 300 answers | Similarity to the nearest kind | To the next one | Difference |
|---|---:|---:|---:|
| Exact codes | 0.86 | 0.57 | **0.25** |
| Linear map | 0.58 | 0.56 | 0.02 |
| Residual flow | 0.43 | 0.41 | 0.02 |
| Present flow | 0.45 | 0.42 | 0.02 |

A right kind with added noise would also be far away, but it would keep about half of the difference of 0.25. The measured difference is a tenth. So the codes lie mostly *between* kinds. A part of the distance can still be noise that the flow does not remove.

**The same holds on training categories.** The nearest kind is listed in 87% (present) and 86% (residual), but it is listed *and* clear in only 1.2% and 0.5%. Exact codes: 74%. The flows know the region and the listed kinds around it, and do not settle on one. This rules out missing transfer as the only reason.

## 4. What does a prompt add to a code?

| Mean angle of a stored code | Degrees |
|---|---:|
| To the same kind after other prompts | 22 |
| To the neutral code of the same kind | 30 |
| To the nearest other kind after the same prompt | 54 |
| To the nearest other kind, neutral | 59 |

- **Identity is stable.** With the same 2,102 kinds as candidates, codes after other prompts find the kind in 98.9%, neutral codes in 98.7%. Neutral codes are not better, they only exist for every kind.
- **The trace of the category is real, but small.** The difference between a stored and a neutral code identifies its category in 70% of 1,197 categories. The other kinds of the category forecast 21% of this difference.
- **Neutral codes are distinct.** Half of the kinds have no other kind within 49 degrees. Within 20 degrees: 0.7%. The closest pairs are true neighbors (*three-toed sloth*, *two-toed sloth*: 10 degrees) or spellings (*hot pot*, *hotpot*).
- **In training, each kind has exactly one target after each category.** Only 28% of the pairs of category and kind belong to a kind with several targets. Targets of one category lie 65 degrees apart as stored codes and 68 degrees as neutral ones.

**Consequence:** contextual variation can make sharing between categories harder. It is not a plausible main reason why the flows do not decide *within one training category*. A change to neutral targets alone has weak support. The idea stays open: a selector for neutral identities, followed by a reader that knows the prompt. Before any use, neutral codes must pass the reader and a test with real images.

## What this means for the causes

| Cause | State |
|---|---|
| Measurement | **Repaired.** It hid a large part of the map's quality |
| Representation | **Passed** for exact kinds. The code of 512 values keeps the identity |
| Region for unseen categories | **Solved to a large part** by the linear map (85%) |
| **Decision for one kind** | **The open bottleneck.** Missing already in training categories |
| Learned direction for unseen categories | No gain in valid kinds over random ways |
| More training text | Not supported as the next step |

A candidate for the missing decision is visible in the code (`choice.Flow`): the network forecasts the *velocity*, the difference between the target and the full noise of 512 values. It must therefore carry all noise through its layers and has no direct path for it. Errors there stay in the answer as remaining noise and as averages. **This is a hypothesis, not a finding.**

## Recommended next experiment

**Done: [clean-code prediction](krea2-clean-code.md).**

**One matched training that tests the decision, judged first on training categories.** The residual flow stays, with two changes in separate arms:

1. The network forecasts the clean code instead of the velocity. Targets as before.
2. The same, with neutral codes as targets.

The saved residual flow is the reference. Both arms use the same start, prompts, kinds, noise and steps.

| Outcome on training categories (listed and clear) | Next |
|---|---|
| Neither arm reaches half of the exact codes (37%) | A flow with one common average is the wrong form. Test a choice that decides by construction |
| Arm 1 reaches it | The objective was the cause. Then unseen categories decide, against random residuals |
| Only arm 2 reaches it | Neutral targets matter. Then the reader for them comes first |

By the measured speed, two flows need about 85 s, with loading and evaluation about 2.5 minutes. No new text, no encoder pass, no images.

## Limits

- The categories were used before, and one training seed exists. The comparison of the selectors is a corrected evaluation of known answers, not a confirmation on fresh data.
- The references contain the listed kinds of the tested categories. This is needed to judge, but a sparse list would give other valid shares. The present flow shows that the judgment is not simply generous: it stays at 26%.
- The readers are language models that knew the purpose of the experiment, but no source and no value. They repeated 234 of 240 earlier judgments. Known pairs keep their earlier letters.
- One neutral wording was judged completely.

## Reproduce

`python -m semantic_expansion.slots.neutral encode ...`, then `manifest`, `draw`, `judge`. `evaluate` repeats all values from the saved references without the encoder, also on a CPU. Values, letters, keys and hashes: [`results/krea2-neutral-references/`](../../results/krea2-neutral-references/). `manifest.json` names the template, the normalization, the model files and the SHA-256 of the reference file. The tensors are kept outside the repository.
