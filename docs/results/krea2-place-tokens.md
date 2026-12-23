# Krea 2 Turbo: which text rows inside the model carry a plant

Evidence class: exploratory, four plants, two seeds, labels blind to the place, the tokens and the plant. Arms, seeds and the counting rule were fixed before the first image, and the readings were amended before it ([protocol](../experiments/krea2-swaps.md#tokens-inside-the-model)). It continues the [late steps](krea2-place-late.md).

**Results:**

1. **The added name rows are enough to reach the effect of all text rows after block 7.** Name rows alone give the plant in 5 of 8 images, in the same 5 pairs of plant and seed as all rows.
2. **The prompt's own tokens give 0 of 8, after block 3 and after block 7.** This is a failure of this transplant. It does not show that these tokens cannot carry a plant or that additional tokens are required.
3. **All text rows after block 3 transfer the plant in 6 of 8 images, after block 10 in 1 of 8.** With this transplant, most of the effect ends between blocks 8 and 10.
4. **The plain scene mostly stays, and the plants have correct parts.** One of the 12 confirmed targets in the new images has a wrong part.

Every count is the same with probable plants, because no target is probable.

## Setup

- Plan `experiments/place-tokens.json`, code at `9643ee7`: 40 images, seeds 16 and 17, steps 2 to 7, batch size 2, no failed samples. Model, settings and donor are those of the earlier place tests.
- 11.7 s per image on average.
- Every swap was applied: the next module read exactly the donor state in every planned step.
- One vision model labeled 66 shuffled images: the 40 new ones, 8 of the named prompts, 2 of the plain prompt, and 16 earlier images of two control arms. A second pass compared 64 pairs with the plain image. The 26 earlier images are identical files, and the labeler carried their labels over. They are no independent repeat. A person has checked only a few labels of this project ([human check](human-label-check.md)).
- Data: `results/krea2-swaps/place-tokens/`, `results/krea2-place/`.

## Identity

`C` confirmed, `a` ambiguous, `–` absent. A star marks a target with partly wrong morphology. All arms act in steps 2 to 7.

| Place, rows from the named run | Cacao 16 | 17 | Papaya 16 | 17 | Moth orchid 16 | 17 | Lantana 16 | 17 | Confirmed | Confirmed or probable | Reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Named prompt (earlier images) | C | C | C | C | C | C | C | C | 8 of 8 | 8 of 8 | control |
| `taps`, all (earlier images) | C* | C | C | C* | C | – | C | C | 7 of 8 | 7 of 8 | positive control |
| `block.07.text`, all (earlier images) | – | C | C | C | – | – | C | C | 5 of 8 | 5 of 8 | Partial |
| `block.03.text`, all | – | C | C | C* | C | – | C | C | **6 of 8** | 6 of 8 | Transfer |
| `block.10.text`, all | – | – | a | – | – | – | C | – | **1 of 8** | 1 of 8 | No transfer shown |
| `block.07.text`, name | – | C | C | C | – | – | C | C | **5 of 8** | 5 of 8 | Partial |
| `block.03.text`, category and suffix | – | – | – | – | – | – | – | – | **0 of 8** | 0 of 8 | No transfer shown |
| `block.07.text`, category and suffix | – | – | – | – | – | – | – | – | **0 of 8** | 0 of 8 | No transfer shown |

One-sided exact tests over 8 pairs with equal plant and seed, not corrected for the number of comparisons:

| Comparison | Pairs only in the first / second arm | p |
|---|---|---|
| After block 7: all rows against category and suffix | 5 / 0 | 0.03 |
| After block 7: name rows against category and suffix | 5 / 0 | 0.03 |
| After block 3: all rows against category and suffix | 6 / 0 | 0.02 |
| All rows: after block 3 against after block 10 | 5 / 0 | 0.03 |
| All rows: after block 7 against after block 10 | 4 / 0 | 0.06 |
| All rows: after block 3 against after block 7 | 1 / 0 | 0.50 |

## Morphology, hybrids and scene

| Place, rows | Target correct / partly wrong | Hybrids | Layout: with the plain image | With the named image | Wall kept / in part | Forest kept / in part | Arrangement kept / in part |
|---|---|---|---|---|---|---|---|
| `block.03.text`, all | 5 / 1 | 0 | 0.90 | 0.47 | 4 / 0 | 1 / 3 | 3 / 5 |
| `block.10.text`, all | 1 / 0 | 0 | 0.95 | 0.45 | 2 / 2 | 3 / 1 | 4 / 4 |
| `block.07.text`, name | 5 / 0 | 0 | 0.92 | 0.45 | 4 / 0 | 1 / 3 | 5 / 3 |
| `block.03.text`, category and suffix | – | 0 | 0.97 | 0.45 | 4 / 0 | 4 / 0 | 7 / 1 |
| `block.07.text`, category and suffix | – | 0 | 0.96 | 0.45 | 2 / 2 | 4 / 0 | 6 / 2 |

- No background is replaced in the 40 new images. Changes of the wall in the last arm and after block 10 are light and shadow on the same wall.
- Confirmed targets are secondary plants beside the default clumps. The swap adds a plant and does not replace the scene.
- Some arms change the default clumps as well. For cacao with seed 16, all rows after block 3 and the name rows after block 7 give the clump puckered leaves with net-like veins and no pod. This is not counted as cacao.
- All images have good technical quality and stay tropical plants.

## Interpretation

- **Name rows.** They act without the changed category and suffix rows of the named run. The equal result for all 8 pairs does not show that the two arms are equal at this size.
- **What the name arm also changes.** The generic prompt has only padding at these rows. The arm writes name states there and opens the text mask for them in the later blocks. The longer text and the changed attention are part of the arm. The plants that appear match the names, so added length alone does not explain them.
- **The prompt's own tokens.** The change of these rows from the generic to the named run is small: 4% to 8% of the state after block 3, and 7% to 14% after block 7. The zeros can come from its size, its content, or a mismatch with the image rows. The size cannot be compared with that of the name rows, where the recipient has only padding.
- **Depth.** Later blocks still change the picture through the text rows: one lantana after block 10, and small changes in other images. The place where the effect ends holds for complete rows in steps 2 to 7. Other changes there have a lower priority and are not excluded.
- **Donor and recipient streams.** All donor rows have read the image rows of the named run, and the recipient has those of the generic run. The mismatch does not block the transfer after blocks 3 and 7. It stays an open explanation for each negative result and for the difference between depths.
- **No statement about the unmodified model.** The names supply the choice in every arm that works. The result does not show where the model chooses a plant for a generic prompt, and it supports no adapter.

## Limits

- 8 images per arm are 4 plants with 2 seeds. Moth orchid with seed 17 fails in every arm, also with complete named text.
- One category, Turbo only, one labeler.
- Name rows were tested after block 7 only.

## Next decisive step

The name rows have read the generic words and the image of their own run in blocks 0 to 7. The [context test](../experiments/krea2-swaps.md#context-of-the-name-rows) asks whether their effect depends on that, and whether the mismatch of the image rows explains the zeros for the prompt's own tokens: 32 images.
