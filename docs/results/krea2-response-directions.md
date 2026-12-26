# Krea 2 Turbo: strong response directions of added text rows change the scene and add small plants, not the main kind

Evidence class: exploratory, two categories, one diffusion seed each, four semantic seeds. Arms, measures and rules were fixed before the run ([protocol](../experiments/krea2-response-directions.md)). Labels were committed before the key was opened. 16 images, 333 s of GPU time with loading.

**Results:**

1. **Fixed verdict: partial. The practical result is close to a failure.** The response directions add 3 new plant kinds (2 in the second label set), all beside an unchanged main plant. All 8 hats stay peaked caps.
2. **The random control was too weak, so the arms cannot be compared as planned.** It reached 0.08 to 0.16 velocity change instead of 0.25. A random change also saturates, so more input does not help. **Whether the direction or only the strength made the difference is open.**
3. **The subspace holds little about kinds.** It contains 2% of the differences between kinds. An equally large space of high natural variance contains 31 to 39%.
4. **The extra rows themselves work as intended.** With split attention weight, unchanged copies alter the velocity by 1.0 to 1.1%, the size of rounding. Without the split it is 10%.

![Sheet of all images](../../results/krea2-response-directions/sheet.jpg)

## Images

| 4 images each | Plants: response | Plants: random | Hat: response | Hat: random |
|---|---|---|---|---|
| Velocity change at step 2 | .22 to .31 | .07 to .10 | .22 to .31 | .12 to .16 |
| **New kinds** (second label set) | **3 (2)** | **0 (0)** | **0 (0)** | **0 (0)** |
| Images with a new kind | 3 (2) | 0 | 0 | 0 |
| Distinct kinds, all plants of an image | 7 (6) | 2 (2) | 1 | 1 |
| Default still present | 3 (4) | 4 | 4 | 4 |
| Main object the same | 3 | 4 | 4 | 4 |
| In the category, no hybrid, good quality | 4 | 4 | 4 | 4 |
| Correct form | 3 | 4 | 4 | 4 |
| Composition kept / partly | 2 / 2 | 4 / 0 | 4 / 0 | 4 / 0 |
| Background kept / changed | 2 / 2 | 4 / 0 | 4 / 0 | 4 / 0 |
| Color kept / partly | 1 / 3 | 4 / 0 | 0 / 4 | 3 / 1 |
| Light kept / partly / changed | 1 / 1 / 2 | 4 / 0 / 0 | 4 / 0 / 0 | 4 / 0 / 0 |

- **New kinds:** heliconia (seed 1, clear), croton (seed 2, only probable, and close to a red ti plant), palm (seed 3, blurred in the background). The second label set already sees a palm in a generic image, so it does not count it. **Without the croton, plants would not count as opened in the second set.**
- The large paddle-leaved plants keep their places in all images. In one image their leaves are broader, and the first rater calls their kind ambiguous.
- Hats change the color of the cloth and the badge. One badge resembles a state emblem. The type never changes.
- No single other prototype repeats, so this is no simple exchange of one default for another.

## Copies without extra weight

All text rows share one rotary position, so a copy has the same key as its original and would double its attention. The rows enter behind the text refiner. A bias of −log 2 on both halves, in all 28 joint blocks, restores the total.

| First velocity | Plants | Hat |
|---|---|---|
| Padding removed, no other change | 0.9% | 1.4% |
| Other attention kernel, no other change | 0.9% | 1.2% |
| **Copies with split weight, against the unmodified model** | **1.1%** | **1.0%** |
| Copies without the split | 10.4% | 9.7% |

The rest is rounding: bfloat16 and other kernels give the same size without any copy. The bias is rounded too, so each half has the weight 0.5009.

**Symmetry:** gradients of copy and original are identical. To first order, the extra row is no new direction. It only becomes one at real strength.

## What the directions are

The target was the leading right singular vectors of the velocity Jacobian at step 2, with row changes relative to the row length. **They are only approximate directions of strong local response.**

| Check | Plants | Hat | Reading |
|---|---|---|---|
| Backward passes against finite differences, cosine | 0.53 | 0.60 | Poor agreement |
| First singular value, backward / finite difference | 1304 / 488 | 1318 / 555 | The response bends |
| Kept directions inside the first sketch | 59% | 57% | Not converged |
| Effective rank among 12 probes | 4.2 | 5.4 | A few directions dominate |
| All values finite | yes | yes | |

- **The response saturates.** For one hat direction, 4.2 times the input gives only 2.1 times the velocity change, and almost twice more gives nothing. The step of 30% for the finite differences can already lie in the curved part. Rounding in the backward pass and too few probes are not excluded.
- At equal input (one row length), response directions move the velocity 2 to 5 times as much as random ones. So the search does find sensitive directions.
- The two subspaces share 0.3% of their squared length. One set for all categories is not suggested.
- **Cost:** 1.1 s for one backward pass, 0.61 s for a forward pass, 36 to 40 s for each category, 54.4 GB peak.

## Does the subspace hold kinds?

Median share of the squared length, row by row, in spaces of 24 dimensions. No averaging over tokens. The names did not influence any image.

| Known states | Response, plants / hat | High variance | Random |
|---|---|---|---|
| Named rows | 2.7% / 1.3% | 57% / 54% | 0.3% / 0.4% |
| Named − category rows | 2.3% / 1.4% | 56% / 48% | 0.5% / 0.4% |
| **Between two kinds** | **2.4% / 1.7%** | **39% / 31%** | 0.4% / 0.4% |
| Between unrelated objects | 1.5% / 1.0% | 35% / 30% | 0.4% / 0.4% |
| Between category words | 1.9% / 1.4% | 52% / 46% | 0.4% / 0.4% |

- **Fixed reading: the subspace does not hold differences between kinds.** It passes the limit against random (6.6 and 4.1 times), but holds only 6% and 5% of what high variance holds. The comparison of whole names in 8 dimensions says the same.
- It is slightly more related to kinds of the category than to unrelated objects (1.6 and 1.7 times). It is about equally related to a change of the category itself.
- **Sensitivity is not meaning.** A unit step along a real difference between kinds moves the velocity 3.4 and 2.5 times as much as a random step. For unrelated objects it is 2.2 times in both. Kinds are therefore visible to the model, but they are not its strongest response.
- High variance is no selector either. It holds unrelated objects almost as well.

## The control that did not match

| | Response | Random |
|---|---|---|
| Input change, in row lengths | 0.13 to 2.18 | 4.0 in all 8 images |
| Velocity change at step 2 | .22 to .31 | .07 to .16 |
| Rows outside the natural range, of 24 | 14 | 24 |

- **A fault of the runner contributed.** The protocol lowers the common strength to what all directions reach, but not below 15%. The runner counted only readings at the largest input. The matching stopped before it, so the target stayed at 25%.
- The stated rule would not have repaired it: 15% was out of reach for 7 of the 8 random directions. **A valid match has to weaken the response arm to about 8 to 10%.** That comparison was not made.
- The new kinds of the response arm therefore do not show that its directions are better than others of equal effect.
- Most changed rows of the response arm also leave the natural range.

## Interpretation

**What counts against the approach:** the main object never becomes another clear kind, no hat type changes, and the directions hold little about kinds.

**What stays open:** other strengths, steps, more rows, a converged search, and a matched control. The result does not show that the image transformer cannot supply a choice.

**Did the velocity objective favor global change?** Plausible, not proven. The plain length of the velocity counts every position equally, and a small object covers few of them. In hats, a coarse 8 × 8 pattern carries 36% of the change against 19% in the random arm. In plants it is 32% against 29%. The images fit: wall to sky, light, cloth color. The strengths differ, so this comparison is weak too.

**Useful space or useful choice?** This space was not useful to begin with. The case "good space, wrong mixture" does not apply.

**Computing the directions once and reusing them:** the fixed change already served all six steps. A small network could predict it, but there is no action worth learning yet. The two categories also need almost separate directions.

## Recommendation

**Stop undirected changes in the image transformer. Look at the choice inside the frozen text encoder.** The image transformer draws a kind reliably when the text holds one. Three tests in a row (image rows with high variance, exact image rows, response directions of text rows) found no way to make it choose.

What the encoder is known to do ([result](krea2-encoder-knowledge.md)): it holds many kinds and prefers few. Before a name, its state is a *distribution* over kinds, visible only in its last layers. Sampling a word would make the choice, but that is prompt expansion. **Unknown is whether a seeded change *before* these layers moves the distribution to other valid kinds, or only makes it flat or wrong.**

**Done: [result](krea2-encoder-choice.md). Seeds give other confident valid kinds, but random directions do so equally well.** The plan as proposed, encoder only, no images, no training, at most 2 GPU minutes with loading:

- 24 categories that earlier tests used, none of the 25 reserved ones. The state at the place where a name would start, 32 semantic seeds.
- Seeded change in one middle layer, along directions of high natural variance between category prompts. These hold far more of the differences between kinds than response directions do.
- Controls: random directions, and plain flattening of the unmodified distribution. **All matched by weakening the stronger arm** to an equal change of the output distribution.
- Known names only read the result: probability on valid kinds, and how many different valid kinds lead across the seeds.

| Outcome | Next |
|---|---|
| More valid kinds lead than with both controls, at equal validity | The encoder has an internal choice that a seed can move. Then: how to turn that state into rows for the image model without a word |
| Only as good as flattening | The seed adds noise to a fixed preference. A trained choice is needed |
| Validity falls | High variance leaves the category. A constraint must come first |

Main risk: even a success leaves the known gap of [continuous feedback](krea2-continuous-feedback.md). A state before a word is not yet a set of rows that the image model reads as a kind.

## Limits

- 8 images per arm, one noise per category. Small plants in the background vary easily, and the random arm was too weak to measure that.
- Both raters are language models. The deciding rater had the project background and the general design in view, but no condition of any image. It compared images from its first viewing. The author wrote the second set from contact sheets before reading the first.
- Generic images were drawn in batches, the new ones singly.
- The high-variance space comes from 64 other category prompts and is centered.

Files: [`results/krea2-response-directions/`](../../results/krea2-response-directions/) with labels, key, both scores, `checks.json`, `gradients.json`, `subspaces.json`, `strength.json`, `measures.json`. Code of the run: commit `47c2bc3`.
