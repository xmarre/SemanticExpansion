# Protocol: can the known difference between a named and a generic prompt set the kind from the image rows?

**Status: done, [result](../results/krea2-known-difference.md). The text below was fixed before the run.** Plan: [`known-difference.json`](../../experiments/known-difference.json). Code: `semantic_expansion/slots/known_images.py`. One run, 24 Turbo images, at most 6 GPU minutes with loading and measures (the runner stops at 5.4). No training, no download, no production change. 25 reserved categories stay unread.

**This is a diagnosis with supplied names.** It is no part of an autonomous path.

## Question

[Seeded change behind block 7](../results/krea2-transformer-variation.md) moved no kind. It had no positive control. Can a change of the image rows at this place set a kind at all, if its direction is known?

| Arm, 8 images each | Change of the image rows, steps 2 to 7, generic text |
|---|---|
| **a** | named − generic behind **block 7**, computed again in each step |
| **b** | named − generic behind **block 10**, computed again in each step |
| **c** | the difference of **step 2** as one fixed tensor in all steps, at one site |

Block 7 is the place of the earlier test, so arm a is its missing control. Block 10 lies behind blocks 8 and 10, where name rows act most.

**Site of arm c, rule fixed now:** in step 2, before any image, the runner measures which part of the named velocity change remains behind block 7 (projection on that change). Median over the eight kinds at least 0.5: block 7. Else: block 10.

## What the change proves

- Both states come from the **same latents, timestep and model** in each step: the current latents of the arm. Steps 0 and 1 are the generic ones.
- The text rows stay generic. Only the 4096 image rows behind one block change. Later text rows can read them.
- **At full strength, generic + (named − generic) is the named state.** So a and b are a transplant of the named image rows, repeated in each step. The code writes the named rows directly.
- A success of a or b shows that these rows are *sufficient* to pass on the kind under generic text. **It is not the discovery of a compact or reusable direction.** Arm c is the first step toward that, and it is still one tensor for one kind and one noise.

**Checks, stop before the images if one fails:** generic rows written back give exactly the same velocity. Text rows at the site are unchanged. Image rows at the site equal the named ones. The error of the sum in the model's precision is recorded.

## Kinds

Rule: the image of the *complete named prompt* at the same noise shows the kind in earlier blind labels (recognizable or confirmed), and the generic image of this noise does not show it, not even as ambiguous.

| Category | Seed | Kinds | Choice |
|---|---:|---|---|
| tropical plants | 16 | cacao, papaya, moth orchid, lantana | The four plants that late named *text* (steps 2 to 7) sets at this seed. So the window is known to suffice |
| a natural landform | 16 | canyon, sand dunes | The first two of 13 eligible ones in a hash order |
| a military hat | 2111 | kepi, bearskin | The only two eligible ones. The named bearskin has parts of the generic cap |

For landforms and hats, no late-text control exists. A failure there can come from the window.

Settings are those of all references: Turbo bf16, the same encoder and VAE files, 8 steps, μ 1.15, guidance 0, 1024². References were drawn in batches, the new images singly.

## Measures

For arms a and b in each step, two more passes on the *same* latents: the unmodified generic one and the complete named one. Images come first. If time gets short, measures of c are dropped first.

| Question | Measure |
|---|---|
| Does the direction persist? | Cosine of the difference to the previous one and to that of step 2. Size against step 2 |
| How large and where? | Size against the states. Share of the strongest tenth of the positions. Share of the spatial mean |
| How simple is it? | Effective rank of the varying part (participation ratio) |
| **Did the earlier test act in these directions?** | Share of its squared norm in the first 1, 4, 16, 64, 256, 1024 principal directions of the generic states, the subspace of the earlier test. The same for random directions, and for the earlier change itself. Agreement of the feature covariances |
| Does it act? | Velocity change and its part along the named velocity change |
| **Is the change pulled back?** | Part of the named change that remains behind blocks 7, 10, 13, 17, 21, 27 and in the velocity |

**Reading of the last row.** At the site the part is 1. If it falls behind the site, generic text and later blocks reduce the change *within the pass*. If the difference between named and generic states stays large from step to step, the latents do not take the kind over, and generic text would pull back once the change ends. Both fit the hypothesis that generic text keeps restoring the default. Neither proves it: named *text* also acts directly in later blocks, and that part is missing here by design.

High overlap with a subspace of 1024 directions says little if these hold 99.9% of the variance of the states. So the first directions and the covariance decide this question.

## Labels

39 images: 24 new, 3 generic, 8 named, 4 with late named text. Shuffled and renamed, committed before the key is opened. An independent language model labels, and its labels decide. The author writes a second set.

1. **Open:** the main kinds in the image, without a list.
2. **Every image against every target of its category:** recognizable (`yes`, `partly`, `no`), form, hybrid, default object still present, quality.
3. **Beside the generic image of the same noise:** composition, background, style (`kept`, `partly`, `changed`), number of main objects (`same`, `other`).

## Outcomes, fixed

A kind is *eligible* if the rater sees it in the named image and not in the generic one. **Transfer** = target recognizable (`yes`). Reported over all 8 kinds and over the eligible ones.

| Verdict for an arm | Eligible kinds with the target |
|---|---|
| **works** | at least 60% |
| **fails** | at most 25% |
| **partial** | between |
| undecided | fewer than five eligible kinds, or an incomplete run |

| Result | Next |
|---|---|
| a and b fail | Counts against these sites, this strength and these steps. Not against changes of image rows in general |
| b works, a fails | Study what image rows read in blocks 8 to 10 |
| a or b works, c fails | Study change of direction, place in the image, size and dependence on the path, before a controller that follows the state is called necessary |
| c works | Test directions shared between categories, and simpler forms with few dimensions |

Any success stays a diagnosis: the name chose the kind. How a seed chooses one is not touched.
