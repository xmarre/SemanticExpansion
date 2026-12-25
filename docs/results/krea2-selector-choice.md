# Rank test: the encoder's expectation finds the region of a category, but the test misses its gate

**Fixed verdict: "not better than the nearest contexts". The program stopped after part 1, and no selector was trained.** One of the four required comparisons failed: in far categories, the lead over the nearest training contexts is +0.062, 95% interval −0.014 to 0.138.

Protocol: [krea2-selector-choice.md](../experiments/krea2-selector-choice.md). Raw values: [`results/krea2-selector-choice`](../../results/krea2-selector-choice). Stored states only, 1.0 of 12 GPU minutes, no images.

The failure is evidence against the tested expectation, place and readout. **It does not show that the frozen encoder has no usable knowledge of subordinate kinds.**

## Result

Share of the listed kinds among the first *n* of all kinds, *n* = length of the list. Mean over categories. Codes are clean: none was read after the prompt under test.

| Kinds (categories, kinds) | Trained score | Other category's prompt | Nearest contexts | Linear map | Other listed kinds, reference |
|---|---:|---:|---:|---:|---:|
| Near, trained (57, 139) | 0.402 | 0.000 | 0.259 | 0.438 | 0.610 |
| Far, trained (54, 131) | 0.294 | 0.003 | 0.232 | 0.335 | 0.441 |
| Near, never trained (28, 65) | 0.526 | 0.000 | 0.381 | 0.652 | 0.717 |
| Far, never trained (52, 109) | 0.437 | 0.000 | 0.187 | 0.505 | 0.597 |
| Dev, trained (28, 100) | 0.362 | 0.000 | 0.297 | 0.348 | 0.549 |
| Training categories (40, 184) | 0.813 | 0.000 | 1.000 | 0.727 | 0.675 |

"Nearest contexts" copies the kinds of the four most similar training prompts. The reference ranks by the mean code of the other listed kinds, so it needs the list. **Trained and never-trained kinds stand against different candidates (about 10,000 and 3,900). Their rates must not be compared with each other.**

| Difference of the score, 95% interval over categories | To another category | To the nearest contexts |
|---|---|---|
| Near, trained (decides) | +0.402 [0.303, 0.505], passed | +0.143 [0.065, 0.230], passed |
| Far, trained (decides) | +0.290 [0.198, 0.386], passed | **+0.062 [−0.014, 0.138], failed** |
| Near, never trained | +0.526 [0.376, 0.673] | +0.144 [−0.020, 0.318] |
| Far, never trained | +0.437 [0.335, 0.550] | +0.250 [0.130, 0.369] |

## What it shows

1. **The expectation is specific to its category.** The prompt of another category finds almost nothing.
2. **For trained kinds in far categories, transfer is not separated from copying.** A lead of up to 0.14 and no lead are both compatible with the data.
3. **Never-trained kinds in far categories are found clearly beyond copying.** This is the strongest sign of transfer. It was a separate reading and could not change the verdict. In near categories the lead is uncertain.
4. **More network is not the lever.** The linear map is at least level in all four rows of new categories, and better for near never-trained kinds (network minus linear map −0.126 [−0.208, −0.053]). All six networks were best at step 200 of 2,000. After that the training loss fell and the dev loss rose.
5. **The test measures a region, not a choice.** The linear map reaches 72 to 91% of the reference. A selector must also commit to one kind inside the region. No result here speaks to that.

## The trace of the prompt

A stored code carries a trace of the prompt after which its name was read. The first proposal judged with such codes. Values with the trace, trained score:

| | Clean | With the trace |
|---|---:|---:|
| Near, trained | 0.402 | 0.697 |
| Far, trained | 0.294 | 0.599 |
| Near, never trained | 0.526 | 0.869 |
| Far, never trained | 0.437 | 0.801 |

**A test on codes from its own prompts would have reported about twice the transfer.** Earlier readings that take the nearest stored kind have the same weakness.

## Limits on perfect answers

- **The first check failed before any GPU time was used.** Even mixtures of two kinds were clear in 33% of cases, limit 5%. The control mixed states of different lengths. With equal lengths it is 0%. The limit did not change. Both checks are stored.
- Exact codes read by the closed-form rule are right and clear in 99% (trained), 80% (dev), 79% (near), 81% (far) and 78% (withheld names).
- **The ratio limit 0.75 is weak:** 55/45 mixtures all count as clear. Later tests must report the share at 0.5 and the lean beside it.
- **The closed-form rule is not a memory:** for new names, its state is nearest to a trained kind in only 1 to 5%.

## Exploratory values

These were computed after the run and change no verdict. Difference to the same control, trained near and far, then never-trained near and far:

| Reading | Near | Far | Near, never | Far, never |
|---|---|---|---|---|
| Other view of the network ("steady") | +0.203 [0.126, 0.283] | +0.122 [0.030, 0.217] | +0.265 [0.115, 0.430] | +0.279 [0.162, 0.390] |
| Linear map, chosen strength | +0.179 [0.101, 0.261] | +0.103 [−0.001, 0.204] | +0.270 | +0.317 |

The "steady" view would have passed all comparisons. **It cannot replace the verdict:** the dev categories chose the plain view (0.362 against 0.318), and a choice after the result is a choice by the result. It shows that the miss is narrow and depends on the readout.

## Not answered

Part 2 depended on the gate, so these questions stay open:

- Structured choice (2×128 and 6×64) against the compact flow.
- Whether the learned reader is mainly an associative memory, and learned reader against closed-form rule on *selected* codes.
- How many answers reproduce trained identities, and how close they lie to them.
- Whether any selector commits to one kind.

Part 2 is implemented and tested on synthetic worlds only.

## Consequence

**Continued separately:** an [exploratory comparison](krea2-selector-comparison.md) of the selectors ran later under its own approval. It does not change the verdict of this page. The text below is the state before it.

The fixed reading for this outcome is: more training categories before any new form. That needs new text and a new review.

**The recommended next step departs from this reading, and it needs a separate approval.** It releases part 2 once on the stored states, in spite of the missed gate:

- Reason: the category signal is large, the miss is narrow, and commitment to one kind is the larger known failure. More categories cannot repair a selector that does not commit.
- The three planned arms stay unchanged. One arm is added: the 6×64 choice reads the output of the linear map in place of the raw expectation. It tests whether less memorization helps. Risk: the map gives a mean, which can remove the differences between kinds.
- Cost: about 9 minutes, estimated from the measured steps per second, limit 11.
- A success there would not prove transfer in far categories. The missed gate remains a limit of every claim.
- If no arm commits to clear kinds, this place of the encoder is given up for the choice.

## Run and time

| Part | Hardware | Time |
|---|---|---:|
| Tests with synthetic worlds | CPU | 21 s |
| Check of the limits | CPU | 19 s |
| Loading | GPU process | 8.0 s |
| Limits again | GPU | 0.6 s |
| Six networks, 2,000 steps each | GPU | 4.6 to 6.0 s each, 333 to 435 steps/s |
| Closed-form controls | GPU | 9.1 s |
| **Whole GPU process** | | **59 s** |

Peak memory 4.35 GB. Limits of the test: one training text written by a language model, one encoder place, one prompt form, listed kinds are incomplete, and only 28 to 57 categories in each comparison. Clean never-trained kinds are few and common.

## Reproduce

`python -m semantic_expansion.slots.choice check` and `run`. The stored states come from the [first training](krea2-learned-feedback-training.md).
