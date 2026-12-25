# Four selectors on stored states: they find the category and commit to no kind

**No arm passes, in both ways of reading, by the original rules and by the added outcome.** Every arm is also worse than a copy of a kind from similar training prompts. The rejected step differs: the three structured arms fail at their own quantization, and the flow fails at the choice.

**Status: exploratory continuation, released separately.** The [rank test](krea2-selector-choice.md) had missed its gate. Its verdict "not better than the nearest contexts" stays, and nothing here replaces it. The near and far categories had been read before, so they are a screen and no confirmation.

Protocol: [krea2-selector-comparison.md](../experiments/krea2-selector-comparison.md). Raw values: [`results/krea2-selector-comparison`](../../results/krea2-selector-comparison). One GPU run, 5.9 of 11 minutes. Stored states only, no images.

## Result

**Later finding:** clean values can name a kind only if it was also stored after another category (15% of all kinds). They are too low, above all for the linear map. [Neutral references](krea2-neutral-references.md) repair this. The values here were not computed again.

*Clean:* no row counts that was read after the tested prompt. *Clean valid:* the nearest kind is listed, and the ratio (distance to the nearest kind, divided by the distance to the next) is at most 0.75. 70 near and 87 far categories, 32 seeds.

| Arm | Clean valid, near / far (learned reader) | Closed-form rule | Own category ranked first, near / far | Nearest kind listed, clean, near / far |
|---|---:|---:|---:|---:|
| A 2×128 | 0 / 0 | 0.0004 / 0.0004 | 0.70 / 0.40 | 0.014 / 0.006 |
| A 6×64 | 0 / 0 | 0 / 0 | 0.81 / 0.45 | 0.034 / 0.015 |
| B flow | 0 / 0 | 0 / 0 | **0.87 / 0.53** | 0.074 / 0.020 |
| A 6×64 after the linear map (added) | 0.0063 / 0 | 0 / 0 | 0.72 / 0.38 | 0.034 / 0.014 |
| Linear map, no choice | – | 0 / 0 | **0.87 / 0.55** | 0.143 / 0.046 |
| Copy of a near training context | 0.060 / 0.023 | | – | 0.060 / 0.023 |
| Perfect choice, exact states | 0.216 / 0.189 | | – | 0.275 / 0.238 |

- Needed: 0.054 near and 0.047 far, 25% of the perfect choice.
- "Own category ranked first" compares the mean code of a prompt with all categories of the group that have clean kinds (47 near, 60 far). Chance is 2%.
- The copy passes nowhere either. It reaches the needed share only in near categories, with fewer than two kinds in the median category.
- The earlier selector: clean valid 0 / 0, nearest listed 0.021 / 0.006.

Earlier findings with the same measures: [review of the prompt trace](../architecture/prompt-trace-review.md).

## The structured arms could not pass

**Their codebook destroys the kind before any choice.** Exact codes of known names were written with the codebook and read again:

| Right and clear | Trained names | Withheld | Dev | Near | Far |
|---|---:|---:|---:|---:|---:|
| A 2×128, reader | 0 | 0 | 0.003 | 0 | 0 |
| A 6×64, reader | 0.028 | 0.003 | 0.003 | 0.003 | 0 |
| A 6×64 after the linear map, reader | 0.033 | 0.003 | 0.003 | 0 | 0 |
| **B flow, exact code, reader** | **0.983** | 0.825 | 0.850 | **0.823** | **0.855** |
| Closed-form rule, exact code | 0.870 | 0.763 | 0.788 | 0.775 | 0.800 |

- **This is a fault of the protocol.** Its check before the training passed exact codes through the rule, but not through the codebook. A check of the complete path would have stopped these arms at no cost.
- The added arm uses the same codebook. **It is therefore no fair test of the linear map as the input of a selector.**
- 14 and 36 bits do not hold the detail that a state of a new name needs, and a reader cannot invent it. This speaks against coarse codes with a fixed reader. It does not speak against structured choice in general.

## The flow: a real test of selection, failed at the choice

**The code itself is unclear before any reader sees it.**

| Median ratio of the code | Trained | Near | Far |
|---|---:|---:|---:|
| B flow | 0.982 | 0.988 | 0.991 |
| Exact code of a name, from another prompt | 0.39 | 0.41 | 0.47 |

- In *trained* categories, the nearest kind is listed in 91% (46% clean), but only 0.3% are valid. **The choice fails without any transfer.**
- Localization and commitment peak at different times. On dev, listed kinds peak at 1,000 steps (0.111) and fall to 0.086 at 16,000. Clear states rise from 0.001 to 0.027 and still rise at the end. The rule for the look weighs both and took step 1,000. Commitment in trained categories at the last step is therefore not known.
- Its codes spread over seeds (mean cosine distance 0.68 near, 0.77 far). **This is variety of positions, not of kinds.** The number of distinct valid kinds is zero in the median category, with or without the condition "clear".

## Reader: a rule with some detail, not a memory

| Test of the flow's reader | Result |
|---|---|
| Exact codes of new names | 82 to 86% right and clear. A clear *trained* kind instead: 0 to 0.3% |
| A pure memory on the same codes | 0% right by construction, always a clear trained kind |
| Halfway between two trained kinds | 9% clear, closed-form rule 33% |
| 65/35 between two trained kinds | 87% clear, rule 67% |
| Halfway between two new kinds, near / far names | 10% / 7% clear |
| 65/35 between two new near names | 57% clear, rule 46%, never a trained kind |
| Unclear codes of the selector that become a clear state | 0 of 5,024 near and far (closed-form rule: 3) |

**The reader does not turn unclear codes into memorized kinds.** By the protocol it is not mainly a memory. It is slightly better than the closed-form rule. In contrast, the reader of the added arm made 27 clear states from unclear codes in near categories, and all 27 are trained kinds. That is work of the reader.

## The linear map: localization, not selection

| Property | Finding |
|---|---|
| Category | Alone, it is as good as the flow and better than the three structured arms |
| One kind | Never. It gives one mean code. Median ratio of the code 0.96 |
| Diversity over seeds | None, by construction |
| Never-trained kinds | Its code is nearest to a listed one in 4.3% near and 8.0% far. The flow: 0.9% and 0.3%. Difference in far categories +0.077 [0.022, 0.135], near +0.034 [−0.007, 0.085] |
| Trained identities | Share of trained kinds among its nearest kinds: 73% near, 52% far. The selectors: 86 to 96% |

A part of its lead over the flow comes from the comparison of a mean with single draws. The mean codes of the flow find the category equally well.

**A selector behind the map did not keep its accuracy** (first rank 0.87 → 0.72 near, 0.55 → 0.38 far). The loss arises behind the input.

### The competing explanations

| Explanation | Evidence | State |
|---|---|---|
| Overfitting | Dev localization peaks at 500 to 1,000 steps in the three arms with the raw input, while the training loss falls to the end | Supported |
| Distortion of the representation | The map keeps the category, and all structured arms lose some of it, also behind the map | Supported for these arms. The codebook is a sufficient cause |
| Optimization or objective | The flow commits late and not even in trained categories | Supported. Objective and training length are not separated |
| Too little data | Would also show as an early peak | Not separated from overfitting |

**No finding asks for a larger network.**

## Memory and transfer

Share of all answers whose nearest kind is listed (clean, learned reader):

| Arm | Trained kinds, trained categories | Trained kinds, near / far | Never-trained kinds, near / far |
|---|---:|---:|---:|
| A 2×128 | 0.137 | 0.013 / 0.006 | 0.000 / 0.000 |
| A 6×64 | 0.267 | 0.029 / 0.015 | 0.005 / 0.000 |
| B flow | 0.452 | 0.068 / 0.020 | 0.006 / 0.000 |
| A 6×64 after the linear map | 0.321 | 0.033 / 0.014 | 0.000 / 0.000 |
| Perfect choice | 0.318 | 0.197 / 0.119 | 0.078 / 0.119 |

- **The outputs lie nearest to trained kinds in 86 to 96% of the cases.** At best this is routing among known kinds. No open-ended expansion is shown.
- 54% (near) and 40% (far) of the flow's nearest kinds are held by the four most similar training contexts, 70% and 51% by the 16 most similar.
- The flow finds listed kinds no more often than the copy: +0.014 [−0.017, 0.050] near, −0.003 [−0.018, 0.012] far.

## What a ratio accepts

Mixtures of two real states of equal length, dev names:

| Share of the first kind | 50% | 55% | 60% | 65% | 80% |
|---|---:|---:|---:|---:|---:|
| Median ratio | 1.00 | 0.62 | 0.38 | 0.23 | 0.05 |
| Pass 0.75 | 0% | 100% | 100% | 100% | 100% |
| Pass 0.50 | 0% | 0% | 99% | 100% | 100% |
| Pass 0.25 | 0% | 0% | 1% | 78% | 100% |

**No limit up to 0.75 proves one kind. Even 0.25 accepts most 65/35 mixtures.** The conclusions above do not depend on this, because the selectors fail the weakest limit. In near and far categories, one single draw of all arms was valid at 0.50.

**Clean values are strict for all.** Even exact states of listed kinds are clean valid in only about 20%, because many listed kinds have no row from another prompt. With the prompt's own rows counted, the selectors still have 0 to 0.6% valid answers.

## Where the bottleneck is

| Part | Finding |
|---|---|
| Encoder's expectation | Holds the category. This place is **not** excluded |
| Input of the selector | A linear map is enough for the category |
| Quantization | Limit of the three structured arms |
| Choice (flow) | Limit of the flow. Objective, random draw and training length are not separated |
| Reader | Not the limit of the flow |
| Clarity limit | A stand-in. The later [image test](krea2-flow-images.md) shows valid kinds from codes above the limit |

**A transformation that keeps the pretrained geometry is the better base for localization.** It cannot choose alone: a mean of kinds is no kind. A choice also needs something that tells a kind from a point between kinds. Training kinds can teach this only for themselves. For new kinds, it must come from a pretrained model.

## Recommendation: images of the saved flow outputs, before another selector

**Done in a changed design: [result](krea2-flow-images.md).** The text below is the proposal before the run.

**Question: does the image model itself turn such a state into one valid kind?** If yes, the clarity limit asks for too much. If it draws mixtures or the usual picture, a choice with its own commitment is needed.

- **Evidence for it:** in the [image test of rebuilt states](krea2-rebuilt-states-wide.md), unclear states mostly drew a recognizable common sibling.
- **Evidence against it:** points drawn from a [fitted space of plant names](krea2-name-space.md) gave blends and hybrids. A negative result is therefore quite possible.
- 60 images with Krea 2 Turbo in 4 unseen categories, about 8 to 9 minutes, limit 12. For each category: 6 semantic seeds with one image seed, 6 image seeds with the generic prompt, 1 state of the linear map, 2 exact states.
- Valid kinds outside the lists count here, because a labeler sees the image.
- It needs a separate approval, and so does any new training.

## Run

| Arm | Steps | Time | Steps/s | Chosen step, reader | Chosen step, selector | Peak memory |
|---|---:|---:|---:|---:|---:|---:|
| A 2×128 | 16,000 | 71.4 s | 224 | 250 (first allowed look) | 500 | 1.93 GB |
| A 6×64 | 16,000 | 75.9 s | 211 | 500 | 500 | 3.20 GB |
| B flow | 16,000 | 78.6 s | 204 | 16,000 (last look) | 1,000 | 4.44 GB |
| A 6×64 after the linear map | 16,000 | 74.5 s | 215 | 500 | 12,000 | 5.87 GB |

- Loading 6.9 s, limits 0.6 s, speed test 4.0 s, looks 4.1 s, readers 4.1 s, answers 19.4 s, summary 11.2 s. Total 350.8 s counted, 363.2 s wall. Peak 13.66 GB.
- The added arm took no steps from the others: 16,000 is the planned maximum.
- 16,000 steps were more than the structured arms needed. All their readers were best by step 500.
- One training seed for each arm. The arms are no ranking of the forms. Lists are incomplete. Nothing here shows what Krea 2 draws.

## Reproduce

`python -m semantic_expansion.slots.choice compare` with the stored states of the [first training](krea2-learned-feedback-training.md).
