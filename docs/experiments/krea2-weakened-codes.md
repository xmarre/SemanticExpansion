# Protocol: do the saved selector codes show their kinds when the category is weakened?

**Status: done, [result](../results/krea2-weakened-codes.md). Fixed before the first image.** Code: `semantic_expansion/slots/weakened_images.py`. Plan, codes and prompts: [`clean-images.json`](../../experiments/clean-images.json), unchanged. Exploratory. One run, 36 Turbo images, at most 6 GPU minutes with loading (the runner stops at 5.6). No training, no new text. 25 reserved categories stay unread.

## Question

In the [earlier images](../results/krea2-clean-images.md), the full category stood beside every code, and only 2 or 3 of 8 exact codes showed their kind. Weakening the category for image rows [reproduced most of a full mask](../results/krea2-attenuation-images.md) with full names. **Does it also help codes, and does it help learned codes more than random ones?**

## Conditions

| | Earlier, exists | New |
|---|---|---|
| Codes, reader states, prompts, semantic seeds, image seeds, batches, settings | the same | the same |
| Category words and their comma, read by image rows | full | **gain 1/256**, all blocks and steps |
| The same rows, read by text rows and refiner | open | open |
| Four rows of the code, closing rows | open | open, without any bias |

For each of four categories: 2 exact codes, 1 linear anchor, 3 flow codes, 3 random residuals. The 12 images of the generic prompt exist and get no weakening.

**Checks before the images** (`paths.json`): the weakened tokens are listed and are exactly the category words and the comma. The code rows start directly behind them, reach the refiner with exactly the saved numbers and carry no bias. The refiner output is the same as with full strength. Gain 1 gives the full-strength velocity (within 1%). Every state has a hash. The encoder gives the eight stored names again within 5%. The run stops if a check fails.

**Change after the run, before any label was made and any image was seen:** the runner stopped at its time limit with 32 of 36 images (292 s with loading). Missing are flow and random residual of *a military hat* for semantic seeds 1 and 2. No second start was made. **Exact control and anchor are complete.** Flow and random residual have 10 pairs each. For their comparisons, every missing image is filled in with *nothing valid*, *a new valid kind* and *a kind shown already*. A comparison or verdict counts only if all these cases agree, otherwise it is *undecided*. The rules below stay the same.

## Labels

**All 80 images are shuffled together and labeled again:** 32 new, 36 earlier with codes, 12 generic. The labels published earlier stay as they are. New labels are committed before the key is opened. Two readers share the work by category, so both images of a pair have the same reader. Their labels decide. The author writes a second set.

1. With the category only: the fields of the [earlier protocol](krea2-clean-images.md#labels) and structural defect. **Valid** means as before: confirmed or probable, valid in the category, no hybrid, not invented.
2. With one asked kind for each coded image: recognizable (`yes`, `partly`, `no`) and form. The asked kind is the name of an exact code, otherwise the nearest neutral reference of the code. The name does not tell the strength.

## Reading, fixed

**1. Exact control.** Passes only if all three hold:

- at least 5 of 8 exact kinds are recognizable with the weak category,
- at least 3 are recovered against full strength,
- at most 1 is lost.

Strict identity (named without help) and form are reported apart.

**2. Interaction of strength and type of code.** For exact codes, anchor, flow and random residual, each in its own pairs: images that become valid or invalid, asked kind, form, category, hybrids, invented forms, defects.

- *Flow gains more:* net gain of valid images at least 3 higher than for the random residual (12 pairs each), and with the weak category flow is better than random by the earlier rule (more different valid kinds in at least 3 of 4 categories, at most two valid images fewer).
- *Anchor works well:* valid in at least 3 of 4 images, as before.

**3. Diversity:** different valid kinds in three draws, only for generic, flow and random. **The anchor has one draw.** It is compared with the others only at its own image seed 2111.

The first line that fits gives the verdict:

| Outcome | Meaning |
|---|---|
| Exact control fails | **No statement about the selector, and none about the cause.** Text rows that read the category, the refiner, the knowledge of the model, an ambiguous category and the reader all stay possible |
| Flow gains more | The weakening helps the learned direction |
| Flow and random both better than generic | Prefer the simpler direction |
| Anchor works well | The weakening shows what the anchor holds. The learned direction is not shown to add |
| None | Exact codes work, selector codes do not |

**Limits:** four categories, two of them disjunctions, used before. Twelve pairs for flow and random, four for the anchor: only large effects show. The generic images have the full category, so *better than generic* mixes code and strength. **A success with exact codes is a success with given answers. It does not show autonomous selection.**
