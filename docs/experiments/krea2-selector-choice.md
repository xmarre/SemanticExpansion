# Protocol: does the encoder's expectation identify a kind, and which selector commits to one?

**Status: done, stopped after part 1. [Result](../results/krea2-selector-choice.md).** Fixed before the first GPU step. Plan: [`selector-choice.json`](../../experiments/selector-choice.json). Code: `semantic_expansion/slots/choice.py`. Reasons for this test: [integrated assessment](../architecture/selection-assessment.md).

One process on the stored states of the first training. No encoder, no image model, no images, no new text. **Limit: 12 minutes of GPU time in total, loading included.** The program stops at 11.5.

## A fault of the first proposal, found before the run

**A stored code carries a trace of the prompt after which its name was read.** Measured on the CPU with trained kinds that also stand in a new category (139 near, 131 far): their code from the new category identifies this category among 157 in 92% (near) and 66% (far), the code of the *same* kinds from a training category only in 64% and 30%.

A score judged with codes from the tested category would therefore succeed partly without any knowledge of kinds. The control "another category's expectation" does not detect this. The nearest kind of a generated state has the same problem.

**Clean values** solve it: no row that was read after the prompt under test counts. Every candidate gets a code from *other* prompts.

| Clean kinds of new categories | Near, 70 categories | Far, 87 categories |
|---|---|---|
| Trained | 139 in 57 | 131 in 54 |
| Never trained | about 65 in 28 | about 109 in 52 |

Values with the trace are reported beside them. They are upper readings.

## Part 0. Limits on perfect answers

A state is *clear* if its distance to the nearest kind is at most **0.75** of the distance to the next one. The value stays the candidate from the image tests.

| Condition | Needs |
|---|---|
| Exact codes of trained names, closed-form rule: right and clear | At least 70% |
| The same for dev names of new kinds | At least 60% |
| Even mixtures of two real states of equal length: clear | At most 5% |

If one fails, nothing is trained.

**Change before the first GPU step.** The first form of the last condition mixed states as stored. 33% were clear, so the check failed and nothing started. The distance sees directions alone, and the states of names differ in length (median ratio of the two parents 1.19 for the clear mixtures, 1.06 for the others). The longer state therefore had more than half of the mixture. With both parents at equal length, 0% are clear. The condition and its limit stay, only the control is now even.

**The limit is weak, and this stays.** Mixtures of 55 to 45 are clear in 100%. *Clear* thus means "leans to one kind", not "is one kind". It is kept because rebuilt states up to this ratio drew their kind in images. Three values stand beside every result and decide nothing:

- the share with a ratio of at most **0.5**,
- the median ratio,
- the **lean**: the place of a state on the line from the next kind (0) to the nearest kind (1). An even mixture has 0.5. States of exact codes and the perfect choice give the reference.

## Part 1. Rank test

A network with two inputs learns to score an expectation and a code. It trains on 1,024 categories with their narrower requests. Three seeds, 2,000 steps, best look on dev categories. **It draws from a list and is an instrument, no selector.**

- **Value:** share of the clean kinds that stand among the first *n* of all candidates. *n* is the length of the category's list. Mean over categories.
- Trained kinds compete with all trained kinds, never-trained kinds with all never-trained kinds. Other listed kinds do not compete.
- Two views of the codes: as stored, and with the directions weakened in which one trained kind changes with its prompt. Dev categories choose one view.

| Control | Rules out |
|---|---|
| Expectation of another category (two shifts) | Frequent kinds alone |
| Kinds of the 1, 4, 16 or 64 nearest trained contexts, by list or by the middle of their codes. Dev chooses | A copy of similar training categories |
| Closed-form linear map to a code. Dev chooses the ridge | The need for a network. Reported, not in the gate |
| Middle of the other listed kinds | No control. Shows what good knowledge of the category reaches |

**Gate:** for trained kinds, the score must be better than another category's expectation *and* than the nearest contexts, in near *and* in far categories. Better means a 95% interval above zero for the paired difference over categories. If not, the run stops here. Never-trained kinds are judged in the same way and reported apart. They do not decide the gate.

**A failure is evidence against this expectation at this place with this reading of it.** It cannot show that the frozen encoder holds no usable knowledge of kinds.

## Part 2. Three selectors, equal conditions

| Arm | Selector |
|---|---|
| A 2×128 | Two choices among 128 entries |
| A 6×64 | Six choices among 64 entries |
| B flow | Velocity from noise to a code of 512 values, 32 parts |

- **Equal:** contexts, target draws, batch, number of steps, learning rate, weight average, width of the hidden layers, reader and rule of the looks. The number of steps is set once from the measured speed of all arms, at most 16,000, at least 4,000.
- **Reader:** each arm has its own reader of the same form. It writes four rows from the code alone. No reader gets the prompt or a length.
- **Second reading:** the closed-form rule for the same codes. It forecasts the number of tokens from the code.
- **Looks** at 250, 500, 1,000, 2,000, 4,000, 8,000, 12,000, 16,000 steps and at the end. Dev names choose the look of the reader, dev categories the look of the selector (share listed plus share valid).
- The present selector stands beside them, read by the closed-form rule. It gets no new training.

**Judged:** 48 trained, 41 dev, 70 near and 87 far categories, 32 seeds, with the own prompt and with the prompt of another category.

| Value | Definition |
|---|---|
| Valid | The nearest kind is listed, and the state is clear |
| Clean valid | The same without all rows that were read after the tested prompt |
| Perfect choice | Exact states of evenly drawn listed kinds, judged in the same way. Many listed kinds have no other row, so the clean value of a perfect choice is far below 100% |

**An arm with one way of reading passes** if in near *and* in far categories

1. its clean valid share is at least **25% of that of the perfect choice**, *and*
2. at least **twice** its share with the other prompt, *and*
3. the median category has at least **two** effective valid kinds.

*The first proposal asked for 25% of all draws. Under clean judging even a perfect choice may not reach this, so the limit is now relative. Trained categories come first: an arm that is unclear there failed by its form or its training and says nothing about transfer.*

## Memory or transfer

| Question | Measure |
|---|---|
| New categories or new kinds? | Valid answers split into trained and never-trained kinds |
| Does success repeat trained identities? | Share of valid answers that are trained kinds, and the share that the 16 nearest trained contexts hold |
| Is the reader an associative memory? | Exact codes of new names: right, clear and wrong, nearest is a trained kind. Distance of the answer to its target and to the nearest trained kind. Beside it a pure memory (the stored state of the nearest trained code) and the closed-form rule |
| Does it snap? | Codes between two trained kinds of a category. A memory gives a clear kind, a rule gives something between |

A reader is **mainly a memory** if exact codes of new near and far names give a clear *trained* kind more often than the right clear kind, *and* codes halfway between two trained kinds are clear at least twice as often as with the closed-form rule.

## Reading

| Result | Then |
|---|---|
| Part 1 fails against another category | This expectation and reading hold no usable choice |
| Part 1 fails against the nearest contexts | Not separable from memory of the training text |
| Part 1 passes, no arm passes | Writing one kind is the limit, or its training |
| An arm passes only with trained kinds | It chooses among known kinds in new categories. No access to new kinds is shown |
| An arm passes, also with never-trained kinds | Next proposal: images from generic prompts |

**Limits:** lists are incomplete, so valid kinds outside a list count as wrong. One training seed for each arm in part 2. Clean kinds of new categories are few, and they occur in two categories, so they are rather common kinds. Nothing here shows what Krea 2 draws.

## Resources

All tensors stay on the GPU (a few GB). Batches are drawn there, and losses are read only at looks. `result.json` holds the seconds of every part and the steps per second of every training. Estimate: 1 minute for loading and part 0, 1 to 2 for part 1, 5 to 6 for the arms, 2 for the evaluation.
