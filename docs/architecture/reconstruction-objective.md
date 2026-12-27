# An objective for rebuilt states that follows Krea 2

Analysis of source code, published work and committed measurements. No model was run. The question: a constructor writes the state of a chosen kind. Which error should its training punish, if the usual distance does not tell whether Krea 2 draws the kind?

Evidence classes: **Source fact**, **Project** (measured here), **Derived** (calculated here from published values), **Literature**, **Hypothesis**.

## Result

1. **The usual distance measures the wrong thing, but no corrected distance is proven yet.** A weighting by covariance explains why random errors are harmless. It does **not** explain why the trained constructor failed.
2. **The usual form of a covariance-aware distance has the wrong sign here.** Mahalanobis distance divides by the variance. It would rate the harmless random error as the *worst* one.
3. **Matching the predicted velocity needs no complete run.** One forward and one backward pass at one step is enough. This has a direct precedent. It is the reference objective for a learned constructor.
4. **The cheapest useful check comes first:** test each candidate measure on states whose images already exist. A measure that cannot rank these states must not become a training loss.
5. **It is not the next step.** The [wider image test](../results/krea2-rebuilt-states-wide.md) does not show reconstruction as the main obstacle: 6 of 11 usable kinds work with the closed-form rule, 5 of 6 below the candidate limit. The choice of a kind comes first. This page prepares the objective for a later learned constructor.
6. **Two different faults need two different remedies.** The rule fails *between two kinds*. That calls for contrast with neighbors. The trained constructor fails although it is *not* between two kinds. Only a measure from Krea 2 itself can find that.

## What the measurements show

From [`geometry.json`](../../results/krea2-rebuilt-states/geometry.json). Errors relative to the length of the exact rows, on the standardized scale. The part in the main directions is **derived** as total error times the root of its share.

| Plant | Arm | Total error | Error in 512 main directions | In 128 | In 32 | Drawn |
|---|---|---:|---:|---:|---:|---:|
| coneflower | random | 1.13 | **0.51** | 0.25 | 0.13 | 2 of 2 |
| | rule, 512 values | 1.06 | 0.85 | 0.55 | 0.32 | 0 |
| | constructor | 0.77 | 0.61 | 0.40 | 0.26 | 0 |
| clover | random | 0.70 | **0.31** | 0.16 | 0.07 | 2 |
| | rule, 512 values | 0.78 | 0.61 | 0.39 | 0.23 | **2** |
| | constructor | 0.77 | 0.61 | 0.41 | 0.22 | **0** |
| robin | random | 0.73 | **0.32** | 0.16 | 0.08 | 2 |
| | rule, 512 values | 0.78 | 0.58 | 0.35 | 0.17 | **2** |
| | constructor | 0.69 | 0.54 | 0.37 | 0.18 | **0** |

- **The random error is not special. It is spread evenly.** 512 of 2,560 directions are 20%, and 20% of the random error lies there. The names differ mostly in these directions (74% of the variance). A random error of equal length therefore puts about half as much error where names differ.
- **So "large random errors are harmless" does not show that Krea 2 has a special tolerance.** It is what any reader with sensitivity in the main directions would do.
- **Clover and robin are the decisive cases.** Rule and constructor have nearly the same error at each width, and opposite images. No weight on these directions alone can separate them.
- **"Closer to the target" needs a caution.** The constructor was trained on the aligned angle, and the comparison uses an aligned distance. A measure that was the training goal is not an independent judge.

### What the present distance cannot see

| Property | Present loss | Krea 2 |
|---|---|---|
| A row stands twice | Free, by the alignment | Two equal keys get twice the attention weight of one: their score rises by log 2 (**Source fact** for the attention form, **Derived**) |
| Length of a row | Ignored, only the angle counts | It decides how much the refiner changes the row. Only after the refiner does `txt_in` normalize it (**Source fact**) |
| Closing rows | Trained together with the new rows | They were those of the bare prompt in the image test |
| Direction of the error | All standardized directions count equally | The image reads a row only through keys and values of each block |

The controls of the wider test decide two of them. **Exact states with a doubled token work in 4 of 4 images, and the constructor with its own closing rows fails in 6 of 6.** Neither property explains the failure. The length remains possible, but rows of the rule are also too short and work. An error in directions that no present measure sees is therefore the best supported explanation. It is still not measured directly.

### What the wider test adds

For the 11 kinds whose exact state works, how well does a measure tell success of the rule from failure? 0.5 is no information.

| Measure | All pairs | Pairs in one category (**derived**, 8 pairs) |
|---|---:|---:|
| Ratio of nearest to next kind | 0.87 | 7 of 8 |
| Distance to the target | 0.70 | 5 of 8 |
| Error in the 512 main directions | 0.70 | 5 of 8 |
| Relative error | 0.63 | 5 of 8 |

- **The position against the neighbors says more than the size of the error.** This rests on 11 images and is no proof (p = 0.054, six measures tested).
- **Main directions alone do not help here either.** They are no better than the plain distance.
- **Failures go to a more common sibling:** Corinthian to Ionic, Ionic to Doric, elkhorn to staghorn. The constructor also drew a black-eyed Susan for the coneflower. **Hypothesis:** the image model decides like a classifier with a strong prior for frequent kinds. A state between two kinds then becomes the frequent one, and equal errors hurt a rare kind more than a frequent one. The loss should then weigh the *common* siblings most, not all siblings equally.

## Where an error can act (Source fact)

```text
row after projector, 2,560
  └► 2 refiner blocks (rows read each other) ► RMSNorm, linear, GELU, linear ► 6,144
       └► each of 28 blocks: RMSNorm ► scale and shift by time step
             ├► key   12 heads × 128, normalized per head ──► how much is read
             └► value 12 heads × 128 ──────────────────────► what is read
```

- Image rows read text rows only through key and value: 3,072 numbers for each row and block.
- Before block 0, everything depends on the text and the time step only. **Keys and values of block 0 can be calculated exactly without an image.** Later blocks change the text rows with content from the image, so a text-only calculation is an approximation there.
- 3,072 is more than the 2,560 values of a row. No error is guaranteed to be invisible. Sensitivity is a matter of degree and must be measured.
- Names act mostly in blocks 8 and 10, and in steps 2 to 7 (**Project**). A measure at block 0 alone can miss the important part.

## Contrast belongs into every form

All candidates below measure an error against the target. The ratio result says that the neighbors matter. Each candidate should therefore also be used as a contrast: the rebuilt state must be nearer to its target than to the common siblings, *in the measure of the candidate*. For a constructor with a given kind, siblings are correct negatives. The rule in closed form has no such term. A contrast on stored states costs no image pass and addresses the known fault of the rule.

## Candidates

| Rank | Objective | Needs | Backward through complete runs? | Expected value | Main risk |
|---|---|---|---|---|---|
| 1 | **Velocity at equal latents** | One pass for the target, stored. One pass and its gradient for the rebuilt state | **No** | Highest. It is the output that makes the image | Layout can outweigh identity. Cost |
| 2 | **Image-row responses up to block 10** | The same, first 11 of 28 blocks | **No** | High. About 39% of the cost of rank 1. Near the place where names act | Later blocks can correct or amplify the difference |
| 3 | **Low-rank sensitivity, applied to stored states** | Some passes once. Then no image model in training | **No** | High for many experiments, if it holds for large errors | It is a local description. Present errors are 0.7 to 1.1 of the row length |
| 4 | **Keys and values of the text rows** | Weights of the text path and of key and value matrices | **No image pass at all** | Cheap filter. Sees length, doubled rows and closing rows | Later blocks are approximate |
| 5 | **Covariance-aware distance** | Stored states only | **No** | Removes the harmless part of an error | Does not separate rule and constructor |
| – | Distance of final images | Complete runs | Yes | – | Not needed. Mixes identity with layout |

### 1. Velocity at equal latents

`L = |v(x_t, t, rebuilt) − v(x_t, t, exact)|² / |v(x_t, t, generic) − v(x_t, t, exact)|²`

- The denominator makes the value readable: 0 is the exact state, 1 is as wrong as no name.
- `x_t` comes from stored runs with exact states. Both passes get the same `x_t`. The gradient stays inside one step. Noise added to a finished image is a cheaper source, but gives latents that Turbo itself does not visit.
- **Precedent (Literature):** [Wang et al., 2503.19897](https://arxiv.org/abs/2503.19897) replace the text encoder of FLUX. Regression on the embeddings led to a collapsed embedding space. Matching the output of the frozen generator at equal latents worked, with one gradient step for each time step and only prompts as data. Their training used 320,000 iterations on 8 GPUs for a general encoder. A constructor for short names is a much smaller task, but the needed number of steps is unknown.
- **Cost (Derived, rough):** one Turbo step is about 0.76 s at 1024×1024. Forward and backward are about three times this, so about 2.3 s for each state and step. 2,000 updates with *one* state take about 75 min. At 512×512 the image has a quarter of the rows, and the time may fall to about 20 min. Not measured.
- **Use steps 2 to 7 of 8 only.** Steps 0 and 1 set the scene, and names act later (**Project**). Within these, 2 to 4 are the first choice: names in steps 2 and 3 alone gave 2 of 8 plants, in steps 4 to 7 alone 1 of 8, so no short window is established.

### 2. Responses inside the model

Compare the *change* of the image rows after block 10, or the attention output that comes from the new rows alone. The second form is more specific, because it removes the common part of the image. Use the same denominator as above. This place is chosen from descriptive data, so test blocks 6, 10 and 14 against the image results before using one.

### 3. Low-rank sensitivity

For a state `x` and an output `f` (velocity or responses), the local cost of an error `e` is `e'Ge` with `G = E[J'J]`. The full matrix is never needed.

| Way | Procedure | Property |
|---|---|---|
| Random probes | Draw a random output `u`, calculate `g = J'u` with one backward pass, collect the `g` | Unbiased for the local cost. Needs gradients |
| Differences | Run the exact state and the state with a *realistic* error, compare outputs | No gradient. Measures the errors that matter, at their real size |

- Start with **differences.** Existing rule and constructor errors are far too large to trust a local description.
- Then test whether a low-rank `G` predicts these differences. Only if it does may it replace the image model in training. Example: 256 names, 2 latents, 4 probes are 2,048 backward passes up to block 10, about 30 min at 1024×1024 (**Derived**, rough).
- One matrix for all names is the weakest form. Rows have different roles, so use at least one matrix for each position. A matrix for each name is accurate, but cannot be used for new names.

### 4. Keys and values

`L = Σ over blocks, w_b (|Δkey|² + |Δvalue|²)`, after refiner, `txt_in`, norm and the time-step scale. Calculate it with the complete set of text rows: prompt, new rows, closing rows.

- Compare the *sum over rows*, weighted by attention, and not row by row. Otherwise a doubled row is free again, or a harmless new order is punished.
- The exact form needs the queries of the image. A small stored set of queries from exact runs is enough: the value that a query reads from the text rows is `Σ softmax(q·k) v`. With stored queries of blocks 0, 4, 8 and 10, no image pass is needed in training.
- Without stored queries, only block 0 is exact and the weights `w_b` are a guess.

### 5. Covariance

- **Not Mahalanobis over all names. (Derived)** With the published shares, the mean squared error divided by the variance is 1.2 for the random error of clover, 0.85 for the rule and 0.78 for the constructor. The order is wrong: the best image gets the worst value.
- Suitable forms: error inside the main directions only, or weights from variation *between* names divided by variation of the *same* name in other wordings. The second one removes noise that is known to be harmless and keeps rare but important directions.
- Use it as a cheap base loss. Do not expect it to repair the constructor.

## How to choose without a training

*Proposal. The first part needs no GPU, the second needs authorization.*

The images of the first test and of the wider test already say which states draw their kind. Every candidate must rank these states before it becomes a loss.

| Part | Measures | Cost |
|---|---|---|
| 1 | Covariance forms, keys and values of block 0, text-only approximation of later blocks. Stored states, weights read on the CPU | Minutes on the CPU. No image model run |
| 2 | Velocity, and responses after blocks 6, 10 and 14, at latents of steps 2 and 4 from exact runs | Forward passes only. About 80 states, 2 steps: 2 to 3 min of GPU time, plus the runs for latents and loading. About 8 min in total |

**Rules, to fix before the calculation**

- Main value: share of correctly ordered pairs *within one kind* (a state that draws it against one that does not). Pairs between kinds mix difficulty of the kind with the error.
- A candidate must beat the plain distance and the ratio on the same pairs.
- **The states of clover and robin with constructor and rule must be ordered correctly.** Here the plain distance, the ratio and the main directions fail.
- **Doubled exact rows must be rated as good.** They draw their kind in 4 of 4 images. A measure that compares row by row without a sum over rows would fail this.
- Choose the measure on the first image test, and judge it once on the 11 usable kinds of the wider test. With so few pairs, only a large difference counts.

| Result | Then |
|---|---|
| Keys and values order the states | Use them as the loss. No image model in training |
| Only responses or velocity do | Fit a low-rank form to their differences. If it fails, train with rank 1 or 2 directly |
| No measure does | The label noise or the number of images is the limit, or identity depends on several steps together. No new loss from this |
| The covariance form is as good as the others | Stay with stored states. All other forms are unnecessary cost |

**What a negative result does not show:** a measure that fails at two latents can work with more. The set of kinds is small, and one image for each state is a noisy label.

## Consequences

- **For the present constructor:** its failure is real. If a constructor with a second encoder pass is trained again, its loss must include Krea 2, because no measure on stored states saw the fault.
- **For the direct rule (route B):** its known fault is the position between kinds. A contrast with common siblings on stored states is the cheap remedy. A measure from Krea 2 is not needed first.
- **For the selector:** a sensitivity measure would also define which differences between codes matter. The code can then be fitted to keep these and to drop the rest. This may be worth more than its use as a loss for the constructor (**Hypothesis**).
- **For later models:** velocity and responses exist in every diffusion or flow model with text conditioning. The low-rank matrix does not transfer between models.
