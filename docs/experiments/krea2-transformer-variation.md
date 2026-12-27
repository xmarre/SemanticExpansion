# Protocol: does a seeded change inside the image transformer give more valid kinds?

**Status: done, [result](../results/krea2-transformer-variation.md). Fixed before the run.** Plan: [`transformer-variation.json`](../../experiments/transformer-variation.json). Code: `semantic_expansion/slots/variation.py`, `variation_images.py`. One run, 36 Turbo images, at most 6 GPU minutes with loading and calibration (the runner stops at 5.7). No training, no download, no production change. 25 reserved categories stay unread.

## Question and arms

The prompt stays *tropical plants*, *a military hat* or *a piece of laboratory glassware*. The diffusion seed is fixed. Four semantic seeds change the image rows of the frozen transformer in steps 2 to 7.

| Arm | Directions of the change | Spatial mean |
|---|---|---|
| **a** | own directions of the image states (PCA) | unchanged |
| **b** | the same tensor as in a | weakened |
| **c** | the same spatial fields, random directions | weakened as in b |

**b against a** isolates the weakening. **b against c** tests whether the model's own directions matter. Three categories × four semantic seeds × three arms = 36.

## What exactly is weakened

At the output of block 7 (of 0 to 27), the image rows of one image are `h`, shape (1, 4096, 6144).

`h' = h − (1 − keep_t)·μ + scale_t·d`

- **μ is the spatial DC part:** the mean of `h` over the 4096 image positions, shape (1, 1, 6144). It is computed in the running forward pass. **It needs one image, no second diffusion seed and no further pass.**
- **This is not the part that is shared between diffusion seeds.** That would be a mean over images. The two can overlap. The calibration measures the cosine of μ between two diffusion seeds and between the three categories.
- **μ is not assumed to be the prototype.** It can also hold category, light, composition and the noise level. If μ is almost the same for three unlike categories, it is mostly general content, and arm b tests no prototype. This is reported.
- [DAVE](https://www.alphaxiv.org/abs/2606.06813) weakens the same quantity, but in several blocks and in early steps.

**Text rows are not changed at this site.** Later blocks let them read the changed image rows.

## The change `d` and one persistent choice

1. A pass of the unmodified model at step 2 gives the image rows `H` at block 7. All arms and semantic seeds of a category share steps 0 and 1, so this pass belongs to all of them.
2. `V`, `S`: the 1024 leading right singular vectors and values of `H − μ`.
3. The semantic seed draws noise `E` (64 × 64 × 6144). A low-pass filter with amplitude `1 / (1 + f)^1.5` makes it spatially coherent, *f* in cycles per image.
4. Arms a and b: `d ~ E·V·S·Vᵀ`. Arm c: `d ~ E·V·S·Rᵀ`, with random orthonormal `R`.

**Consistency.** `d` is computed once and stays the same tensor in all six steps. It enters at one block only, and the residual path carries it on. No basis is computed again, so nothing can change sign, order or orientation on the way. `V·S·Vᵀ` also does not depend on the signs or the order of the components or on a rotation between equal singular values, so another decomposition of the same states gives the same choice. Across categories a semantic seed has no common meaning.

**The directions are directions of high variance.** That they carry meaning is a hypothesis. Arm c tests it.

**Match of a and c:** same spatial fields, same spectrum, same rank, same singular values, same norm of `d` before scaling, same block and steps. Only the feature directions differ. Then one factor per category matches the effect on the velocity.

**Random streams:** semantic seed, random directions and diffusion noise use separate CPU generators.

[STRIDE](https://arxiv.org/abs/2605.11494) uses the same form of `d`. Differences: STRIDE groups 2 × 2 tokens, computes the basis again in each of several early blocks and acts only in the first step. One site is used here because the choice must persist, and block 7 because name rows act mostly in blocks 8 and 10.

**Why steps 2 to 7:** a supplied name sets the plant mainly there ([test](../results/krea2-place.md)). This does not show that an *unguided* choice forms there. A matched comparison with steps 0 and 1 stays open.

## Strength

Both strengths follow `σ_t / σ_2`: 1, 0.93, 0.84, 0.72, 0.57, 0.34. Late steps have little time to correct a coarse change.

| Value | Rule, fixed before any image |
|---|---|
| Zero strength | Must give exactly the same velocity as the unmodified model. Else stop |
| `keep` | The smallest of 0.2, 0.5, 0.7, 0.85 that changes the velocity by at most 30% in every category. One value for all |
| `scale` | Per category: the mean velocity change over the four semantic seeds in arm a at step 2 is 25%. At most twice the centred norm of the states |
| Factor of arm c | Per category: equal path length of the direct velocity change over **all six steps**, read on the states of the first image of arm b |

25 and 30% are a judgment: changes of the first velocity by 18 to 88% changed kinds in the [mask tests](../results/krea2-attenuation-images.md) without breaking the images. If the change reaches less than 10% in two categories, the run stops without images.

**Recorded:** relative change of the states, norms and largest values before and after the site for all images and steps. For semantic seed 1 in all steps and for the others in step 2: relative velocity change, cosine to the unmodified velocity, separate parts of the weakening and of `d`. For semantic seed 1: the sum and the path length of the direct velocity change, weighted by the step in σ.

**Direct effect and divergence.** The direct effect is measured on the *same* state: one more pass of the unmodified model, and in arms b and c one with the weakening only. The later divergence is the distance between the states of different images after each step. No complete reference trajectory is drawn. The generic image with the same noise already exists.

If the direct path length of c is outside 0.67 to 1.5 times that of b in a category, b against c is not read there.

## References

Existing images of the same prompts: tropical plants seeds 16 to 19, hat and glassware seeds 2111 to 2113. Model, text encoder and VAE files (SHA-256), sampler, steps, μ, size, precision and library versions are the same. They were drawn in batches of 4 and 5, the new images singly, so rounding can differ. The diffusion seed of the new images is 16 for plants and 2111 for the others, so each category has the unmodified image with the same noise.

Hat and glassware have three references. Kinds are compared at equal numbers: the mean over all choices of three images from four.

**A limit of this comparison:** the references vary the diffusion noise, the arms vary only the semantic seed.

## Labels

46 images, shuffled and renamed. Labels are committed before the key is opened. An independent language model labels from files, and its labels decide. The author writes a second set.

1. **Open:** all kinds in the image, main kind first, with level (`confirmed`, `probable`, `ambiguous`, `absent`), valid in the category. Hybrid, invented, form, quality. One spelling for one kind.
2. **Beside the generic image with the same noise:** composition and style (`kept`, `partly`, `changed`).

An image is *valid* if it lies in the category, is not invented and has a valid kind that is confirmed or probable. A hybrid main object is not valid in the two single-object categories. **Tropical plants often show several plants:** distinct kinds are pooled over all plants, and the main kinds of the images are reported apart.

Reported for each arm: valid images, distinct kinds, kinds that no generic image shows, category, form, level, share of the most frequent generic kind, hybrids, composition, style, quality.

## Outcomes, fixed

*More kinds* means: on average over the categories at least one more distinct valid kind at equal numbers of images, and at least one more in two of three categories. One category counts at most 3.

| Outcome for arm b | Rule |
|---|---|
| **Success** | More kinds than the generic images, at most one valid image of 12 fewer, and not in two categories one new kind that merely replaces the old default (3 of 4 images) |
| **Failure** | On average no more kinds than the generic images, or more than one valid image of 12 lost |
| **Inconclusive** | Everything else, or an incomplete run with fewer than three semantic seeds |

The same rule compares b with a and b with c. A success of a or c alone is exploratory.

| Result | Next |
|---|---|
| b succeeds, better than a and c | Both parts are useful. Test new categories and prompts with conditions |
| b succeeds, c as well | Own directions are not needed. Take the simpler form |
| a as good as b | The weakening is not needed |
| Other pictures, same kinds | This change varies the view. Do not raise the strength blindly |
| New kinds but broken form or category | One weaker strength may be tested |

**Reading.** A success shows that this change can raise valid variety under these conditions. It does not show that a kind can be controlled independently of the diffusion seed, nor that it holds for other prompts. A failure counts for this site, strength, window and form only.
