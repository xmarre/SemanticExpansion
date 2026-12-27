# Four forms of a selector

How can a small network choose one specific kind from a generic prompt and a seed, without a name, a list or an external length at runtime? This page compares four forms, tests them in an artificial world on the CPU, and proposes the smallest training that decides between them. **No model was run. The simulation says nothing about Qwen3-VL or Krea 2.**

Evidence classes: **Project** (measured with the real models), **Simulation** (artificial world), **Literature**, **Hypothesis**.

## Result

1. **Ranking: A, B, D, C.** A: a few combined choices, then a reader that writes the state. B: a flow over a compact code. D: a small random bottleneck. C: a flow over complete states.
2. **Choice and reconstruction need separate losses, not separate systems.** The choice has many right answers. The state of a chosen kind has nearly one. Forms that learn both with one loss (C and D) end between kinds.
3. **"Structured" is not what makes A work.** Two levels were not better than six (59% against 68%). The prompt as a second input of the reader brought at most 2 points in A after long training, and 4 in B. What counts is a choice among combinations, and a reader that turns an inexact code into a clear kind.
4. **This reader works from memory.** No state that a trained part wrote was a clear kind that training had not shown, in any run. A sharp answer of A is a *known* kind in a new category.
5. **The prompt says more than the forms can write.** A network that only *scores* given kinds also found never-trained kinds in new categories. The first question for the real states is therefore: can such a score rank the listed kinds of unseen categories at all? On real states the answer is narrow: clearly above the prompt of another category, but in far categories not reliably above a copy of the nearest training contexts ([result](../results/krea2-selector-choice.md)).

## The four forms

```text
A  expectation + seed ─► level 1 ─► … ─► level n ─► reader ─► state        choice: likelihood    state: distance, contrast
B  expectation + noise ─► flow, about 32 steps ─► code ─► reader ─► state  choice: flow          state: distance, contrast
C  expectation + noise ─► flow, about 32 steps ─────────────────► state    one loss for both
D  expectation + 4 random values ─► decoder ────────────────────► state    one loss for both
```

All forms have the same interface: the original prompt, a seed and an optional strength. The expectation is the state of the frozen encoder after the prompt.

## Do selection and reconstruction have to be separate?

| Question | Finding |
|---|---|
| Are they different problems? | **Yes.** For one prompt many kinds are right. For one kind, nearly one state is right. A distance is wrong for the first and suitable for the second |
| Does one loss for both work? | **Not in the simulation.** Most values of a state are detail, so detail dominates the loss and the choice stays blurred. At equal steps the flow gives 10% valid answers over a compact code and 0.4% over states |
| Must they be trained one after the other? | **No.** In the simulation both trained in the same steps. The reader learns from exact codes |
| Must the reader see the prompt? | **Not for identity.** 68.1% with and 67.9% without it. It may still help wording and context in real states |
| Is a trained reader necessary? | **Open for real states.** In the simulation it raises valid answers from 25% to 68%, but only for trained kinds. The closed-form rule is weaker and works for kinds that never trained |

The last row is a real conflict: **a reader with memory gives clear kinds, a rule gives new kinds.** The images show the same rule at work: it draws 6 of 11 *unseen* kinds from their own exact code ([result](../results/krea2-rebuilt-states-wide.md)). It needs a precise code, and a choice does not give one.

## Simulation

Code: `python -m semantic_expansion.selector_forms`. Data: [`results/selector-forms-simulation/`](../../results/selector-forms-simulation/).

**World.** 4,096 kinds, categories of 16 neighbors, a context that mixes patterns of these kinds, and a state of 256 values for each kind. The code explains 64% of the variance of a state. One fifth of the kinds never trains. Judged on 48 new categories with 64 seeds. An answer is *valid* if its nearest kind belongs to the category and the squared distance is at most 0.75 of the distance to the next kind.

**The test accepts a perfect answer.** States from exact codes by the closed-form rule pass in 96% (trained kinds) and 95% (never trained). A reader that knows the world reaches 96% valid answers with 3.0 kinds, and 23% of its answers are never-trained kinds.

### New categories

Contexts never repeat. *Kinds*: effective number of valid kinds in 64 seeds.

| Form | Steps | Valid, trained reader | Kinds | Valid, closed-form rule | Nearest kind in the category | Never-trained kinds |
|---|---:|---:|---:|---:|---:|---:|
| A, 6 levels of 64 | 4,000 | 29% / 21% | 2.5 / 2.5 | 7% / 8% | 64% / 54% | 0 / 0 |
| **A, 6 levels of 64** | 16,000 | 68% / 60% | 4.1 / 4.4 | 25% / 26% | 69% / 62% | 0 / 0 |
| A, 2 levels of 128 | 4,000 | 36% / 29% | 2.8 / 2.9 | 0.3% / 0.8% | 59% / 54% | 0 / 0 |
| A, 2 levels of 128 | 16,000 | 59% | 4.3 | 0.5% | 65% | 0 |
| B, flow over codes | 4,000 | 4% / 5% | 1.1 / 0.8 | 0.5% / 0.9% | 66% / 62% | 0 / 0 |
| B, flow over codes | 16,000 | 10% | 2.0 | 0.6% | 66% | 0 |
| B, flow over codes | 48,000 | 18% | 2.8 | 1% | 64% | 0 |
| C, flow over states | 4,000 | 0.0% / 0.1% | 0.0 / 0.1 | – | 46% / 39% | 0 / 0 |
| C, flow over states | 16,000 | 0.4% | 0.2 | – | 51% | 0 |
| D, sampled bottleneck | 4,000 | 8% / 6% | 1.9 / 1.5 | – | 54% / 52% | 0 / 0 |
| D, sampled bottleneck | 16,000 | 11% | 2.9 | – | 40% | 0 |
| D, nearest of 8 draws | 4,000 | 4% / 4% | 0.5 / 0.3 | – | 74% / 74% | 0 / 0 |
| One answer, no seed | 4,000 | 2% / 4% | 0.0 / 0.0 | – | 96% / 88% | 0 / 0 |
| *Scores of given kinds (instrument)* | 4,000 | 70% | 5.6 | – | 70% | 10% |

*C, D and the one answer write states directly, so their values stand in the first column. The scores draw from a list. Two values: two seeds.*

With 2,048 fixed contexts:

| Form | Steps | Valid, trained reader | Kinds | Valid, closed-form rule | Nearest kind in the category | Never-trained kinds |
|---|---:|---:|---:|---:|---:|---:|
| A, 6 levels of 64 | 16,000 | 55% | 3.5 | 21% | 61% | 0 |
| B, flow over codes | 16,000 | 12% | 1.8 | 1% | 68% | 0 |
| *Scores of given kinds (instrument)* | 4,000 | 79% | 4.6 | – | 79% | 10% |

- **Training length changed the picture.** At 4,000 steps A with 6 levels had 29% and 21%, less than with 2 levels. At 16,000 it has 68% and 60%, and more than with 2 levels. A comparison of forms after a short training is worthless.
- **The flow finds the right place as often as A, but does not commit.** Its nearest kind is in the category in 64%, against 69%. Only 18% are valid, after three times as many steps. A trains one network for each level, so A still had about twice the updates. The flow may improve further. Nothing here shows that it cannot work.
- **Two levels need the trained reader completely.** Their code alone is valid in 20%.
- **Few contexts cost less than expected.** With 2,048 fixed contexts, which is half a context for each kind and near the real density of 0.7, A still reaches 55%.

### What the last row means

The network for scores learns `score(expectation, code of a kind)`. It draws from a list of all kinds, so it is **a measuring instrument and no candidate**. Its answers are always clear, because the list gives exact codes. Only the share in the right category counts.

- **10% of its draws are valid kinds that never trained.** The best possible reader has 23%. All forms that write states have 0%, and the codes of A and B alone at most 1%.
- So the information about new kinds is in the context, and the scoring part generalizes. Writing does not.
- **Hypothesis:** a score could steer a writer at runtime, for example as guidance for the flow in B or as a second loss in A. This needs a model of which codes are real at all. Not tested.

### Limits

- The world has a simple superposition. The real expectation is not known to have this form.
- Its codes are random points in areas. The real difficulty, that a rare kind is confused with a common sibling, is not in it.
- One or two seeds. Differences below 10 points are not established.
- The bottleneck has 4 values. Larger ones were not tried. The nearest-draw variant ran 4,000 steps only.

## The eight criteria

| | A. Combined choice, reader | B. Flow over a compact code | C. Flow over states | D. Bottleneck and decoder |
|---|---|---|---|---|
| **Unseen categories** | Best in the simulation, 60 to 68%. **Project:** the present selector finds listed kinds in 27% (near) and 19% (far), with unclear codes | Finds the place almost equally well, 18% valid | Finds the place in 51%, 0.4% valid | 11% valid |
| **Several valid modes** | Yes, by the likelihood of combinations. 4.1 to 4.4 kinds | Yes, by its form. 2.8 kinds | In principle | Weakest guarantee. The decoder may ignore the random values. 2.9 kinds |
| **Averages and hybrids** | Low if the levels are predictable. **High if not:** the present 24 levels give a median ratio of 0.98 | Medium. A smooth field connects neighboring modes ([2406.09358](https://arxiv.org/abs/2406.09358)). With one step it gives the average | High. All detail must agree by chance | High. A distance loss prefers averages |
| **Memory of the training kinds** | **High.** The reader recalls trained kinds. A combination can be new, its state is not | Medium in the flow, high in a trained reader. The exact optimum of a flow is memory; generalization comes from the limits of the network ([2506.03719](https://arxiv.org/abs/2506.03719)) | High | High |
| **Breadth and density** | Many contexts for each kind help. Long training on few lists stores them (**Project**) | The same need, and more steps | Highest need | Medium |
| **Tokens and rows** | The count can be one more choice | The count needs an own output | Needs a fixed number of rows | Needs a fixed number of rows |
| **Computation** | Training: about 1 min on stored states, from the 61 s of the present selector. Runtime: a few small passes | Similar training, probably longer. Runtime: about 32 small passes | Larger network, 2,560 values for each row | Smallest |
| **Krea 2 and ComfyUI** | Equal for all. See below | | | |

### Number of rows

No runtime part may get the length from outside.

| Way | Evidence | Assessment |
|---|---|---|
| **Fixed number, tokens doubled** | Exact states with a doubled token draw their kind in 4 of 4 images (**Project**, two plants) | First choice. Works in all four forms. Rebuilt states in this form are not tested |
| Count as an own choice | A linear forecast from the 512 values is right for 72 to 77% of unseen names, but for 10 of the 20 test names (**Project**) | Second choice. Natural in A |
| Pooled state, one row | One average row for each name failed in 16 of 16 images (**Project**) | Rejected |

### Frozen Krea 2 and ComfyUI

- Krea 2 stays frozen in all forms. The new rows stand after those of the prompt. LoRAs, schedules and sampler see an ordinary, slightly longer conditioning. This was not tested with LoRAs or a quantized model.
- States directly after the fusion projector have no input in ComfyUI and need a small model patch. Four input rows and a second encoder pass use the ordinary input, but the trained constructor for this way failed in all images.
- The seed is separate from the noise of the image, so one kind can be kept over several images and stages.
- **Strength:** the length of a row is no control, because `txt_in` normalizes it. Suitable are the log of the attention weight of the new rows, or a mixture of the outputs with and without the rows. Both need the same patch.

## Literature

*Read from the text of the papers, partly as summaries. None of them chooses a kind from an unspecific prompt.*

| Work | What it says for this question |
|---|---|
| [unCLIP, 2204.06125](https://arxiv.org/abs/2204.06125) | A prior from text to an image embedding is B in a large form. Its diffusion prior gave better quality than a prior over combined codes. It had hundreds of millions of training pairs |
| [TIGER, 2305.05065](https://arxiv.org/abs/2305.05065) | Learned codes of a few levels predict the next item better than random or hashed codes, and reach items that never trained. Its items are looked up in a list, which is not allowed here |
| [MAR, 2406.11838](https://arxiv.org/abs/2406.11838) | A small diffusion head can replace codes for *local* detail, with the choice made by a larger network. Supports a mixture of A and B |
| [Generated word embeddings, 2610.01016](https://arxiv.org/abs/2610.01016) | Embeddings generated in a very fine space land between words. A space with soft neighborhoods decodes better. Supports a compact code that was made for reading |
| [LCM, 2412.08821](https://arxiv.org/abs/2412.08821) | A distance loss on sentence embeddings gives the smallest distance and the worst choice |
| [Mode interpolation, 2406.09358](https://arxiv.org/abs/2406.09358) | Diffusion makes samples between neighboring modes. The spread of the last steps detects most of them. A flow in B can use this to refuse bad seeds |

## Smallest decisive training

**State: question 1 ran and missed its gate, so question 2 did not run ([result](../results/krea2-selector-choice.md)).** The far lead over the nearest contexts is +0.062, 95% interval −0.014 to 0.138. The ranking of the four forms is therefore still untested on real states. Two corrections to the text below follow from the run:

- **Judge only with codes that were read after another prompt.** A stored code keeps a trace of its prompt. With this trace, the recall in new categories is about twice as high.
- **A trained score is not needed.** A closed-form linear map was at least as good in all groups of new categories.

*Plan before the run. Stored states of 1,222 categories and 16,548 names, no new text, no encoder pass, no images.*

**Question 1: does the expectation rank the kinds of an unseen category?** Train the score with the 7,400 stored contexts. For near and far categories, count the listed kinds among the first *n* of all kinds, with *n* the length of the list. Separate values for trained, related and absent kinds. The list is a tool of the evaluation and never of the runtime.

| Control | Rules out |
|---|---|
| Expectation of another category | Frequent kinds alone |
| Closed-form linear map to the code | That a trained network is needed |
| **Kinds of the nearest trained contexts** | That the result is a copy of a similar training category |

**Question 2: does a form commit to one kind?** Two forms with the same code of 512 values, the same contexts and the same reader:

| Arm | |
|---|---|
| A, 2 levels of 128 | 14 bits. Its code is only a place, the reader does the rest |
| A, 6 levels of 64 | 36 bits. Best in the simulation |
| B, flow | The same reader |
| Present selector, 24 levels | Stored. No new training |

Each arm is judged with the trained reader and with the closed-form rule. This separates memory from transfer.

**Before the comparison**

1. Exact codes, written and read again, must pass the limit for trained and for dev names. If they fail, the code is wrong, and no selector is trained.
2. **Trained contexts come first.** An arm that is unclear there has failed by its form or its length of training. The present selector fails here already.
3. The number of steps is chosen on dev categories, and the loss of the levels is reported with it. The present selector was best after about 250 steps. Short training blurs, long training stores the text. This conflict must be visible.
4. The limit of 0.75 is a candidate from images. It stays fixed. Report the ratio itself beside it.

**Cost, estimated:** scores about 1 min, three arms of 1 to 2 min, loading and evaluation 2 min. **About 8 min of GPU time, limit 12 min.** Basis: the present selector took 61 s for 6,295 steps.

| Result | Then |
|---|---|
| The score ranks new kinds, and A or B gives clear kinds in new categories | Images: the choice from a generic prompt, with an exact arm. The reader decides whether only trained kinds appear |
| The score ranks, but no form is clear | Writing is the limit. Next: a score that steers the writer, or more contexts for each kind |
| The score ranks trained kinds only | No form can give new kinds with this expectation. Another place or depth of the encoder comes before any new selector |
| The score is no better than the kinds of the nearest contexts | Memory. More categories come before a new form |
| The score is no better than another category's expectation | The expectation is unusable. Stop this route |

**What a negative result does not show.** Lists are incomplete, so a valid kind outside the list counts as wrong. Compare with the controls and not with 100%. One training seed separates only large effects. A clear kind in the stored states is not yet a kind in the image.

**Smallest version:** question 1 alone, about 3 min of GPU time with loading, or some minutes on the CPU. It can stop the route before a form is built.

## Not recommended now

- **C with complete states.** More values, more detail and no advantage, unless B shows that its code loses what the image needs.
- **More levels or a finer code for the present selector.** Its detail is already wrong.
- **A sensitivity-weighted objective before the selector.** It improves the reader and not the choice. See [reconstruction-objective.md](reconstruction-objective.md).
