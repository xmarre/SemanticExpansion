# Earlier findings and the trace of the prompt in stored states

**Two earlier readings need a qualification: the share of listed kinds that the first selector reached, and its reach of never-trained kinds. No fixed verdict changes. The image results do not depend on it.**

A state of a name was stored after a prompt with its category. It keeps a trace of this prompt: the code of a trained kind identifies the new category after which it was read in 92% (near) and 66% (far), codes of the same kinds from other prompts only in 64% and 30% ([protocol](../experiments/krea2-selector-choice.md)). A comparison with states that were read after the *tested* prompt can therefore succeed by the trace.

This review uses stored results. Nothing was run again.

## Affected

| Finding | Why | Qualification |
|---|---|---|
| [First training](../results/krea2-learned-feedback-training.md): the nearest kind is listed in 27% (near) and 19% (far) of the answers | The comparison held the rows of the tested prompt | **Upper readings.** The control with another prompt does not detect the trace. "The prompt steers the choice" stands. The size of the transfer of *kinds* is open |
| Same page: kinds absent from the training text are reached as often as others (27% and 19%) | Most of these kinds have only the row after the tested prompt | **Most affected.** For the same selector, read by the closed-form rule, never-trained listed kinds are 3.2% and 0.8% of the answers with these rows and 0% without them. Transfer to new kinds is not shown |
| Same page: the choice favors what the encoder already offers | Counted with the same nearest kinds | Open. A comparison inside the same bias, so its direction can still hold |
| [Rank test](../results/krea2-selector-choice.md), values "with the trace" | By design | Shown as an upper reading only. The verdict uses clean codes |

For the first selector, read by the closed-form rule, the nearest kind is listed in 5.8% (near) and 1.7% (far) with all rows and in 2.1% and 0.6% with clean rows. **This drop is not the size of the trace.** Leaving rows out also removes many listed kinds completely: even exact states of listed kinds fall from 100% to 27.5% and 23.8%.

## To be read more narrowly

| Finding | Why | Qualification |
|---|---|---|
| "The nearest code is right for all 4,139 names, also after another wording" | Code and reference come from the same prompt or from a rewording of the same category | It shows stability against wording, not against another category. With only codes from other prompts, 91 to 98% are right, for the few names that have such codes |
| Exact codes rebuild 80 to 86% of new names as clear states ([widths](../results/krea2-constructor-widths.md), [comparison](../results/krea2-selector-comparison.md)) | Input and target share their prompt | A selector's code will not hold the trace of a real reading. The value is a ceiling for the reader |
| Ratio limits, also 0.75 | Derived from states and references of the same prompt | One more reason to treat 0.75 as a candidate |

## Not affected

| Finding | Reason |
|---|---|
| Images from [rebuilt states](../results/krea2-rebuilt-states-wide.md): 6 of 11 | Judged in images. The states did belong to known names and their own prompt, which the page states |
| Failed verdicts of the first slot training, the first feedback training and the four selectors | The trace can only raise these values |
| The first selector's codes lie between two kinds (median ratio 0.98) | The trace makes answers nearer to a kind, not less clear |
| [Encoder knowledge](../results/krea2-encoder-knowledge.md) and [continuous feedback](../results/krea2-continuous-feedback.md), counted on words that the encoder writes | No comparison with stored states |
| Reading of rebuilt names by the encoder's words | The question names no stored state |

The states of the continuous feedback test that "match a listed name" were compared with stored states. Their main result is a zero, which the trace cannot explain.

## Rule for later tests

Judge a generated state only against states that were read after other prompts. Report the reading with all rows beside it, as an upper value, and the clean value of a perfect choice as the ceiling.
