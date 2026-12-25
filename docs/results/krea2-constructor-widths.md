# Constructor with 512 values and with complete pooled states

**More input helps clearly, also for unseen names of three or more tokens. It is not enough.** With 128, 512 and 5,120 input values, the frozen encoder reads 18%, 40% and 47% of unseen names in near categories, and 16%, 36% and 51% in far ones. The words of the names reach 86% and 90%. By the rule that was set before the run, **no width rebuilds unseen names**: no width has more than half of its names read in a clear majority of categories.

**There are two limits, not one.** The code of 128 values loses information. In addition, the learned way through four rows loses information that its input holds: with the complete state it reads only 60% of its *own training names*.

One GPU run, 14.8 of 25 min with loading. One training seed for each width. No images, no selector training, no new text.

- Protocol, fixed before the run: [krea2-constructor-widths.md](../experiments/krea2-constructor-widths.md). First training: [krea2-learned-feedback-training.md](krea2-learned-feedback-training.md). Its verdicts stay.
- Data: `results/krea2-constructor-widths/`, with one line for each name in `answers.json.gz` and `closed.json.gz`.

## The trainings

| Input | Values | Trained values | Of these in the first layer | Steps | Time | Loss on trained / dev names (`agree`) |
|---|---:|---:|---:|---:|---:|---:|
| `128`, stored | 128 | 5,919,232 | 132,096 | 2,000 | earlier run | 0.284 / 0.401 |
| `512` | 512 | 6,312,448 | 525,312 | 2,000 | 335 s | 0.220 / 0.317 |
| `all` | 5,120 | 11,031,040 | 5,243,904 | 2,000 | 341 s | 0.173 / 0.260 |

- Batches, order, steps, length of the noise, loss and the start of all later layers were equal. The first layer and its size differ, and the same noise disturbs a wide input less. `512` adds 6.6% trained values, so capacity hardly explains its gain. `all` adds 86%, so its gain can come from input or capacity.
- Width costs no time. The encoder pass decides the cost.
- **Learning curves:** the loss on dev names falls by 1% over the last 400 steps, because the learning rate goes to zero. This does not show that a longer schedule would not help. The gap between trained and dev names grows during the whole training.

## Functional result: can the encoder read the name?

| Group | Names | 128 | 512 | all | Words of the name |
|---|---:|---:|---:|---:|---:|
| Near, new | 553 | 18% | 40% | 47% | 86% |
| Far, new | 592 | 16% | 36% | 51% | 90% |
| Dev, new | 464 | 16% | 38% | 48% | 86% |
| Withheld, trained categories | 92 | 20% | 41% | 48% | 89% |
| Seen in training | 553 | 41% | 55% | 60% | 88% |

Categories with more than half of the names read: near 0, 14, 20 of 48. Far 2, 11, 22 of 48. Trained 17, 28, 29 of 48.

- **Controls pass.** Words are read in at least 86% (needs 80%). Rows of another name are read as the intended name in at most 0.2% (at most 10%).
- **The rows follow the input.** With the input of another name, the encoder reads that other name about as often as in its own case.
- The reader must write the exact name. "pipet" for *pipette* and "heat sensor" for *heat detector* count as wrong. The value is a lower bound for the right kind.

Paired improvement over `128`, mean over categories, 90% interval:

| | Near | Far |
|---|---:|---:|
| `512`, all names | +20 points [16, 24] | +20 [16, 23] |
| `512`, 3 or more tokens | +21 [16, 28] | +10 [6, 14] |
| `all`, all names | +28 [23, 32] | +34 [30, 39] |
| `all`, 3 or more tokens | +25 [19, 32] | +27 [21, 34] |

**Both widths help by the fixed rule**, in near and far categories, and also for longer names. Ratio, distance and conditioning improve in the same comparisons.

### By number of tokens

Share read, near / far:

| Tokens | Names | 128 | 512 | all | Words |
|---|---:|---:|---:|---:|---:|
| 1 | 33 / 62 | 45 / 63% | 79 / 84% | 79 / 89% | 94 / 97% |
| 2 | 263 / 300 | 23 / 13% | 46 / 40% | 58 / 56% | 86 / 93% |
| 3 | 172 / 171 | 11 / 9% | 34 / 20% | 35 / 35% | 86 / 88% |
| 4 | 60 / 48 | 8 / 2% | 18 / 8% | 28 / 27% | 80 / 79% |
| 5 or 6 | 25 / 11 | 4 / 0% | 16 / 18% | 20 / 45% | 92 / 82% |

For one and two tokens, `all` contains the exact states. It is then a test of the way through the rows and not of transfer. **This test is failed at two tokens:** the answer lies in the input and is read in only 57%, against 90% from words. For three and more tokens, `all` holds the mean and the last state but not the single tokens. There it reads 32% and 33%.

## Geometric result

Median over names. *Ratio*: distance to the nearest kind against the next one, lower is better.

| Group, input | Nearest is right | Ratio | Distance | Right and inside the new ratio limit | Conditioning: cosine | Conditioning: relative error |
|---|---:|---:|---:|---:|---:|---:|
| Near 128 | 90% | 0.76 | 0.39 | 0% | 0.977 | 0.22 |
| Near 512 | 97% | 0.62 | 0.31 | 1% | 0.981 | 0.20 |
| Near all | 98% | 0.48 | 0.24 | 2% | 0.985 | 0.18 |
| Far 128 | 88% | 0.78 | 0.39 | 0% | 0.976 | 0.23 |
| Far 512 | 95% | 0.66 | 0.32 | 0% | 0.979 | 0.21 |
| Far all | 98% | 0.53 | 0.25 | 1% | 0.984 | 0.19 |
| Seen all | 100% | 0.30 | 0.14 | 11% | 0.991 | 0.14 |
| *Near, random input* | *0 to 2%* | | | | *0.944 to 0.948* | *0.34 to 0.35* |
| *Near, other name* | *0 to 1%* | | | | *0.951 to 0.958* | *0.31 to 0.33* |

- **A cosine of 0.98 is not a good agreement.** Random input reaches 0.945, because all states share a large part. Use the distance from this floor.
- **Geometry and reading are different measures.** Reading rises with a better ratio: 5% at 0.9 and above, 32% at 0.6 to 0.7, about 70% at 0.2 to 0.4. But at the same ratio of 0.4 to 0.6, names of one token are read in 71% to 88% and names of three tokens in 32% to 43%. Almost no name that is read lies inside the geometric limit. The limit is therefore no condition for a readable name. What an image needs is not known.

## The trained constructor against a closed-form rule

The rule predicts the states directly from the same input, without rows and without the encoder. It gets the true number of tokens, which the constructor does not. Median ratio, near / far:

| Tokens | 128: trained | 128: rule | 512: trained | 512: rule | all: trained | all: rule |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.57 / 0.58 | 0.67 / 0.74 | 0.42 / 0.51 | 0.41 / 0.48 | 0.38 / 0.42 | 0.28 / 0.33 |
| 2 | 0.71 / 0.74 | 0.76 / 0.80 | 0.55 / 0.66 | 0.52 / 0.57 | **0.42 / 0.49** | **0.07 / 0.08** |
| 3 | 0.79 / 0.83 | 0.86 / 0.86 | 0.64 / 0.69 | 0.66 / 0.71 | 0.49 / 0.57 | 0.44 / 0.47 |
| 4 | 0.89 / 0.92 | 0.91 / 0.92 | 0.76 / 0.76 | 0.79 / 0.84 | 0.70 / 0.74 | 0.69 / 0.73 |
| 5 or 6 | 0.93 / 0.88 | 0.96 / 0.97 | 0.83 / 0.80 | 0.95 / 0.93 | 0.79 / 0.72 | 0.91 / 0.93 |

1. **At 128 values, the learned path is better than the rule.** Its input is the limit.
2. **At 512 values, both are about equal** up to four tokens. The second encoder pass gives no visible repair here.
3. **With the complete state, the learned path is much worse for two tokens.** It cannot pass on a state that it receives. This is a limit of the constructor, of its objective, of the training or of four rows. The run does not tell which. It is no proof against four rows, because no exact inversion was tried.
4. **For three and more tokens, two very different maps end at similar values.** This points to missing information in the pooled state (*hypothesis*). Mean and last state do not hold the tokens between.
5. The rule fails for five and six tokens, because few trained names have this length.

## Where does information get lost?

Medians, 300 names for each group (92 withheld). CPU, from stored states and weights. A first calculation read the stored codebook with wrong signs of the code directions. The values below are the corrected ones, and the GPU run was not affected (largest difference to the stored codes 0.0001).

| Step | Near | Far | Trained |
|---|---:|---:|---:|
| Exact code: nearest is right | 100% | 100% | 100% |
| Code after another wording: error | 0.08 | 0.10 | – |
| **Code written with 24 levels: error** | **0.51** | **0.54** | **0.43** |
| Written code: nearest is right | 99.7% | 99.7% | 100% |
| Written code: ratio | 0.67 | 0.69 | 0.59 |
| Written code: inside the first limit / the new limit | 0 / 0% | 0 / 0% | 2 / 7% |
| Constructor, exact code: read | 18% | 16% | 41% |
| **Constructor, written code: read** | **8%** | **7%** | **27%** |
| Constructor, exact code: nearest is right, ratio | 90%, 0.76 | 88%, 0.78 | 98%, 0.52 |
| Constructor, written code: nearest is right, ratio | 74%, 0.88 | 73%, 0.88 | 94%, 0.68 |
| Selected code: distance to the nearest kind | 0.86 | 0.90 | 0.81 |
| Written real code: the same | 0.50 | 0.54 | 0.43 |

**Was the failure of the exact written codes (2.4% and 0.03% clear) a loss or a wrong test? Both.**

- *The test:* its limit came from rewording alone. The new limits come from dev names with two controls. Real names after another wording must pass (99.5%, 98.6% and 99.7%), and mixtures of 65% and 35% of two names must fail (95% do, by construction).
- *The loss:* written codes fail the new limit too. Writing moves a code about six times as far as another wording does. The limit was not relaxed for this.
- *The effect is real and not geometric only:* the same constructor reads about half as many names from written codes.
- What survives is the identity. The nearest name stays right. A code can therefore name a kind without holding its state.
- The constructor trained with a noise of up to 0.3, 0.15 on average. The selector's codebook adds 0.43 to 0.54. **The constructor never learned to accept the inputs that the selector can give.**

## The objective of the selector

*Analysis of stored weights. No training.*

**The choice is asked for much more than a choice.** One of 10,067 kinds needs 13 bits. The code asks for 24 levels of 6 bits, 144 bits. A code that keeps the exact state would need more: even 144 bits leave an error of 0.5 in 128 dimensions.

| Mean loss for each level (a uniform guess gives 4.16) | Level 1 | Levels 2 to 16 | Levels 17 to 24 | Sum |
|---|---:|---:|---:|---:|
| Trained contexts | 0.74 | 1.9 to 2.7 | 1.0 to 2.4 | 49.6 |
| New kinds, dev categories | 1.89 | 3.3 to 4.4 | 1.1 to 3.4 | 78.8 |
| Categories without a trained kind | 1.77 | 3.3 to 4.5 | 1.1 to 3.4 | 78.0 |

- **For a new context, the selector predicts the first level and little of the next fifteen.** The first level holds the region. The first three levels name the right kind in only 7% to 16% of new names, and twelve levels are needed for 98%.
- **The answers are no category averages.** Selected codes of trained categories are as far from the middle of their category as real codes (0.77 against 0.73), and nearly as different from each other (0.93 against 1.01). But their median ratio is 0.98, against 0.60 for written real codes. They are in the right region, with details that do not belong together.
- **This already happens in trained categories.** It is a fault of the form of the target and not only of transfer.
- **Valid alternatives are not punished by the form of the loss.** It is a likelihood over listed kinds, and siblings are no negatives there. Two weaknesses remain. A valid kind that the list lacks counts as wrong, and each level has the same weight, whether it chooses or only describes.

| Task | Targets | Suitable objective | Not suitable |
|---|---|---|---|
| Constructor: write a known kind | One | Agreement and contrast. Siblings are right as negatives | – |
| Selector: choose a kind | Many | Likelihood or flow over valid kinds, with a separate term for coverage | Distance to one target, siblings as negatives |

| Alternative | Assessment |
|---|---|
| **Structured code: few levels choose, the rest is a function of them** | First choice. The levels are learned together with the constructor, so that each combination of the first two to four levels gives a readable kind. 12 to 24 bits in place of 144. The seed acts only on these |
| Flow or diffusion on a continuous state, with the seed as start noise | Second. No quantization error. Needs several steps and may also end between kinds with 0.7 contexts for each kind. Its samples on *trained* contexts are the first check |
| Constructor trained on written or selected codes | Cheap addition to both. It teaches the constructor to turn an inexact code into a clear kind. Without a contrast or a judge of realism it can learn averages |
| Learned transport from expectation to kinds | A form of the second. No separate evidence |
| Contrast between categories, a sum over valid kinds inside the logarithm | Addition for validity. Alone, it permits one answer for all seeds |
| The present selector with 512 values | **Rejected.** More unpredictable detail, and the present detail is already wrong |

**The exact name is a harder goal than the project needs.** At runtime, any clear and valid kind is a success, also if it differs from a listed name. The rebuilding of a given name stays the test of the constructor. For the selector, the test must be a clear and valid kind and the number of different ones.

## Integrated assessment

1. **Did 512 values and complete states improve transfer?** Yes, in reading, geometry and conditioning, near and far.
2. **For really unseen names of several tokens?** Yes, with a gain of 10 to 27 points at three or more tokens. The absolute level stays low: 17% to 33%, against 85% from words.
3. **Is the width the bottleneck?** It is the first one. 512 values reach about three quarters of the gain of the complete state in near categories and 58% in far ones.
4. **Is it the only one?** No. The constructor also loses what its input holds.
5. **Are four rows refuted?** No. Constructor, objective, length of training and number of rows were not separated.
6. **Does this support a selector with 512 values?** No. A constructor can have a wide input that is derived from a narrow choice.
7. **Is the state good enough for an image?** Unknown. Every measure here is a substitute for this question. The measures already disagree with each other, so further work on them alone can optimize the wrong value.

### Ranking of the routes

The routes are described in [conditioning-routes.md](../architecture/conditioning-routes.md). They share the selector and differ in the constructor.

| Rank | Route | For | Against | Decided by |
|---|---|---|---|---|
| 1 | **B. Direct fused states** | At 512 values as good as the trained rows, without encoder pass. Can pass on a complete state (0.07 against 0.42 at two tokens). Training takes seconds to minutes | Nothing repairs an error. The number of tokens must be chosen or fixed. The place needs a model patch | Whether the image model accepts the error |
| 2 | **A. Rows and a second pass** | Better than the rule at 128 values and for long names. Fits the ordinary conditioning input. Names are partly readable | Reads 60% of its own training names. Expensive training. The hoped repair is not visible at 512 values | The same images |
| 3 | **C. Generated activation changes** | Natural strength | No evidence for single kinds of objects. Loses prompt fidelity in its published form. Highest cost | Only if text states fail |

B leads by a small margin and only on geometry. The image test below can reverse the order.

**Done since: [images from rebuilt states](krea2-rebuilt-states.md).** The rule for B draws unseen plants in 4 of 6 images from 512 values, the constructor of A in 0 of 6. A [wider test](krea2-rebuilt-states-wide.md) with 20 names in five categories followed.

### Ranking of the next steps

| Rank | Step | Expected value | Cost |
|---|---|---|---|
| 1 | **Rebuilt states directly in Krea 2 images** | Decides A against B, and gives the first limit that has a basis in images | About 8 min, no training |
| 2 | Structured code with few choosing levels, for the winning route | Attacks the main fault of the selector | Training, after step 1 |
| 3 | Inversion of single names through four rows | Tells whether four rows or the training is the limit of A | Few minutes. Only if A stays |
| 4 | More contexts for each kind | Transfer of the selector | New text. After step 2 |
| 5 | Longer or larger constructor training | Unknown | Only with a target from step 1 |

## Recommended next experiment: rebuilt states in images

*Fixed since in a [protocol](../experiments/krea2-rebuilt-states.md) with 42 images. The arm with the code of another plant would only repeat images of route B.*

*Done. [Result](krea2-rebuilt-states.md). The plan was:*

**Question:** does Krea 2 Turbo draw an unseen kind from a rebuilt state, and does the picture follow the code? States from existing files and weights, no training.

Four plants of the near category "a prairie or meadow wildflower", never trained, chosen by token count and form before any image (their geometric errors were already known): **purple coneflower** (4 tokens), **red clover** (3), **prairie smoke** (3) and **ragged robin** (3). Seeds 2108 and 2109, not used before.

| Arm, rows after the projector | Images | Purpose |
|---|---:|---|
| Generic prompt, unchanged | 2 | What appears without a name |
| Exact states of the name | 8 | Positive control |
| Closed-form states, complete input | 8 | Small error |
| Closed-form states, 512 values | 8 | Route B |
| Trained constructor, 512 values | 8 | Route A, same input |
| Closed-form states, 512 values, of another of the four plants | 8 | Does the image follow the code? |
| Exact states with a random error of equal size as route B | 8 | Direction or size of the error? |

**50 images, about 5 min of generation at 6.1 s, about 8 min with loading.** Suggested limit: 12 min. Labels blind to the arm, with separate values for the plant, hybrids, the rest of the scene and quality.

| Result (8 images for each arm) | Then |
|---|---|
| Exact states show the plant in fewer than 6 | Test invalid. No statement about a route. A plant that fails here is left out of all arms |
| Route B at 6 or more, and the other plant follows its code | B leads. Next: structured code and selector for B |
| Route A at 6 or more, B at 1 or less | A leads. The pass through the encoder repairs what the geometry does not show |
| Both at 6 or more | B for its cost, A as reference |
| Only the complete input works | 512 values are not enough. A representation with single tokens comes before any selector |
| No rebuilt state works | The error must become much smaller, or the loss must use the image model |
| 2 to 5 of 8 | Undecided. No ranking from this |

*Limits of the test:* four plants of one category and two seeds separate only large effects. It tests known targets, not the choice from a generic prompt and not diversity. Both follow only if a rebuilt state can carry a kind into an image.

## Limits

- One training seed for each width. `128` comes from an earlier process.
- The intervals draw categories again. They do not cover the variation between trainings.
- Names of five and six tokens are few (25 and 11).
- The reader is the same frozen encoder that the constructor was trained through. No image was made.
- The names were written by a language model, and no person checked them.

## Reproduce

`python -m semantic_expansion.slots.widths` with `limits`, `losses`, `run`, `read` and `closed`. The first training's folder is needed for the stored states. `run.json` lists the step times of the second training only, because both trainings used the same labels.
