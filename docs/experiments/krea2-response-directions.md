# Protocol: do extra text rows along the image transformer's response give other kinds?

**Status: done, [result](../results/krea2-response-directions.md). The text below was fixed before the run. The strength of the two arms was not matched as described, see the result.** Plan: [`response-directions.json`](../../experiments/response-directions.json). Code: `semantic_expansion/slots/response.py`, `response_images.py`. One run, 16 Turbo images, at most 6 GPU minutes with loading and gradients (the runner stops at 5.3). No training, no download, no production change. 25 reserved categories stay unread.

## Question

[Changes of image rows alone](../results/krea2-known-difference.md) set almost no kind. Changed *text* rows do, but so far only with a supplied name. Can a semantic seed choose a kind in a few extra text rows, if the frozen image transformer supplies the directions?

| Arm, two categories, four semantic seeds each | Change of the extra rows, fixed in steps 2 to 7 |
|---|---|
| **a** | seeded mixture of the 8 directions with the strongest velocity response |
| **r** | the same mixture in 8 random directions, matched velocity change |

Categories: *tropical plants* (diffusion seed 16) and *a military hat* (seed 2111). Steps 0 and 1 are generic.

## Extra rows without extra weight

Read from the source of the model:

| Fact | Consequence |
|---|---|
| All text rows have the rotary position (0, 0, 0). The text fusion has no positions | A copy has the same query, key and value as its original, in every block. The place in the sequence does not matter |
| The refiner reads all text rows of the prompt together | The copies enter **behind the text projection**, at the input of block 0. The refiner sees the unmodified prompt and needs no correction |
| Two equal keys get twice the softmax weight | **A bias of −log 2 on original and copy**, for every query, text and image, in all 28 joint blocks. `2·exp(z − log 2) = exp(z)` |
| The blocks update equal rows equally | The two halves stay equal through the model. With an unchanged copy, the correction is exact in exact arithmetic |

One copy of each prompt row is added, without the closing rows of the template. With a change, the bias stays the same. The copy then gets weight by its own match, so the total weight of the category may move.

**Measured before anything else:** the first velocity of the unmodified model against (1) the padding removed, (2) a mask of zeros, which uses another attention kernel, (3) copies with split weight, (4) copies without the split. (1) and (2) give the scale of rounding. (4) gives the size of the problem.

**Rule:** if (3) differs from the unmodified model by more than 2%, the last semantic seed is dropped and one image per category with *unchanged copies* is drawn as a reference (14 images). All velocity changes are measured against unchanged copies in any case.

**Redundancy, known in advance.** A copy and its original have the same gradient. **To first order, a change of the copy is half a change of the original row, so the extra row opens no new direction.** Its use appears only at real strength: the original keeps the category, and the copy moves away. The runner checks this symmetry.

## What the gradient method computes

- **Variable:** `x`, shape (R, 6144), R = number of prompt rows. `copy_r = base_r + |base_r|·x_r`. So a change is relative to the length of its row.
- **Output:** the velocity `v`, shape (4096, 64), at step 2, for the fixed generic latent and timestep. Plain Euclidean length.
- **`J = ∂v/∂x` at zero.** Wanted: its leading *right singular vectors*, the unit changes that move the velocity most.
- **It is not** the gradient of one number, and not a set of random vector-Jacobian products. Those only start the search.

| Step | Operation | Passes |
|---|---|---|
| 1 | `G = UᵀJ`, 12 random probes `U`, by backward passes | 12 |
| 2 | `Q = orth(Gᵀ)` | |
| 3 | `Y = J·Q` by finite differences at 30% row change | 12 forward |
| 4 | `W = orth(Y)`, `B = WᵀJ` by backward passes | 12 |
| 5 | Decomposition of the 12-row matrix `B`. The first 8 right vectors are kept | |

This is a randomized singular value decomposition. `J` is never built. All parameters are frozen. One graph serves all 24 backward passes.

**Checks:** finite values. Agreement `Uᵀ(JQ) = (UᵀJ)Q` between backward passes and finite differences. Singular values from both. Effective rank among the 12. Share of the kept directions already in the first sketch. Equal gradients of copy and original. Seconds and peak memory of the gradients.

**Budget:** after the second backward pass the runner projects the whole experiment and stops without images if it does not fit. It checks again before the first image. If memory is short, it computes the blocks again in the backward pass.

## Does the subspace hold kinds?

Names are measured **after** the directions are fixed. **They do not change the directions, their order, the mixtures or the strength.** 21 plant names, 16 hats, 16 unrelated objects, 64 other category prompts from the training part.

| Known states | Tests |
|---|---|
| Named rows | Absolute position |
| Named rows − category rows | From category to kind |
| **Differences between two kinds of the category** | Kind against kind. Decides |
| Differences between two unrelated objects behind the same words | Negative control |
| Other category words − these | Sensitivity to the category |

Each is projected on subspaces of *equal dimension*: response, high variance (main directions of other category rows), random. For comparison only: the main directions of the *other names* of the category.

**No averaging over tokens.** *Whole:* names with exactly R rows, aligned in order, 8 dimensions. *By row:* names of all lengths. Every row is projected on the space that the rows of the 8 directions span, and the squared parts are added. Differences only between names of equal length. The table by row decides, because it uses all names.

| Reading of the median share, fixed | Rule |
|---|---|
| Holds differences between kinds | At least 3 times random, and at least the high-variance space |
| Specific to the category | Also at least 1.25 times the share of unrelated differences |

Also measured: how strongly a unit step along each known difference moves the velocity, within the measured part of the output, against random steps.

## Choice and strength

- The semantic seed draws 8 normal numbers from its own stream, apart from the diffusion noise. All 8 directions have equal expected weight, so signs and order carry no meaning. Both arms and both categories use the same numbers.
- **Random arm:** a random 8-dimensional subspace, the same rows, the same length ratio between rows, the same steps.
- **Common strength:** a velocity change of 25% at step 2, for every single image. If a direction does not reach it at 4 times the row length, the common value falls to what all reach, but not below 15%. Directions that still miss it are reported as weaker.
- Reported for each image: change of the rows, velocity change, row length and nearest natural row. A row counts as *outside the natural range* if its length lies outside that of all measured rows, or if its nearest row is farther than for 95% of them.
- If time is left, the velocity change is also measured in later steps, with the parts that are uniform or coarse over the image. This shows if the directions favor global change.

## Labels

23 images: 16 new and 7 earlier generic ones, shuffled and renamed. Labels are committed before the key is opened. An independent language model labels, and its labels decide. The author writes a second set.

1. **Open:** all kinds, main kind first, with level, valid in the category, hybrid, invented, form, quality.
2. **Beside the generic image of the same noise:** composition, background, color, light, style (`kept`, `partly`, `changed`), main object (`same`, `other`).

## Outcomes, fixed

A *new kind* is valid, confirmed or probable, and in none of the generic images of its category (4 for plants, 3 for hats). An arm *opens* a category if at least two images show new kinds and at least two different new kinds appear. **One other prototype that returns for every seed does not open it.**

| Verdict | Rule |
|---|---|
| **Success** | Arm a opens both categories, has at least 2 more new kinds than arm r, and at most one invalid image |
| **Failure** | Arm a opens no category, or has no more new kinds than arm r |
| **Partial** | Everything else |
| Undecided | Fewer than three semantic seeds in every category |

Plants show several kinds in one image, and small background plants vary easily. Main kinds are therefore reported apart, and arm r carries the same noise.

| Result | Next |
|---|---|
| Success | Fresh categories. Then: one direction set for several sampling stages, or a small network that predicts it |
| a and r both open | Strength matters, not the direction. The gradients are not needed |
| The subspace holds kinds, images fail | A useful space, but a random mixture does not find a valid direction in it |
| The subspace holds no kinds, images change in color or light | The velocity objective rewards global change. Another objective, not more strength |
| Failure | The frozen encoder's own ability to choose comes before further undirected changes |

**Reading.** A strong response is not a meaning. A failure counts for these copies, this local subspace, strength, steps and mixture. It does not show that the image transformer cannot supply a choice.
