# Krea 2 Turbo: what the name rows depend on

Evidence class: exploratory, four plants, two seeds, labels blind to the arm and the plant. Arms, seeds, readings and the counting rule were fixed before the first image ([protocol](../experiments/krea2-swaps.md#context-of-the-name-rows)). It continues the [token test](krea2-place-tokens.md).

**Results:**

1. **Name rows work outside the context that they were read in.** Read after `a quiet library`, they give the plant in 4 of 8 images with the library image and in 5 of 8 with the image of the recipient. Read after `tropical plants` they give 5 of 8 with either image. No dependence on context is shown at this size.
2. **No library content reaches the image.** The blind score finds no room, furniture or books in any image.
3. **The prompt's own tokens still give 0 of 8 when the donor reads the image of the recipient.** The mismatch of the image rows does not explain the earlier zeros. This does not show that added tokens are required.
4. **The words still shape the kind.** `a moth orchid` after the library gives other orchids in both images with the image of the recipient, and no moth orchid.

Every count is the same with probable plants, because no target is probable.

## Setup

- Plan `experiments/place-context.json`, code at `ef186fb`: 32 images, seeds 16 and 17, rows after block 7, steps 2 to 7, batch size 2, no failed samples. Model and settings are those of the earlier place tests.
- 10.8 s per image on average.
- Every swap was applied: the next module read exactly the written state in every planned step.
- One vision model labeled 58 shuffled images: the 32 new ones, 8 of the named prompts, 2 of the plain prompt, and 16 earlier images of two control arms. A second pass compared 56 pairs with the plain image. The 26 earlier images are identical files with carried-over plant labels and no independent repeat. A person has checked only a few labels of this project ([human check](human-label-check.md)).
- Data: `results/krea2-swaps/place-context/`, `results/krea2-place/`.

## Identity

`C` confirmed, `a` ambiguous, `–` absent. A star marks a target with partly wrong morphology.

| Rows, donor text, donor image | Cacao 16 | 17 | Papaya 16 | 17 | Moth orchid 16 | 17 | Lantana 16 | 17 | Confirmed | Confirmed or probable | Reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Name, `tropical plants`, own (earlier images) | – | C | C | C | – | – | C | C | 5 of 8 | 5 of 8 | Partial |
| Name, `tropical plants`, recipient | – | C | C | C | – | – | C | C | **5 of 8** | 5 of 8 | Partial |
| Name, `a quiet library`, own | a | – | C | C* | – | – | C | C | **4 of 8** | 4 of 8 | Partial |
| Name, `a quiet library`, recipient | a | C | C | C* | – | – | C | C | **5 of 8** | 5 of 8 | Partial |
| Category and suffix, `tropical plants`, recipient | – | – | – | – | – | – | – | – | **0 of 8** | 0 of 8 | No transfer shown |

- The name arms differ in one pair at most. Such a difference means nothing at this size.
- Category and suffix against the name rows of the same prompt and image: 5 pairs against 0, one-sided p = 0.03.
- Where a target is missing, the image still changes. In the two library images of cacao with seed 16, small red-brown clusters sit on a trunk, as cacao flowers do. In the library arm with its own image and seed 17, a tree looks like cacao and shows no pod.

## Morphology, contamination and scene

| Rows, donor text, donor image | Target correct / partly wrong | Hybrids | Library content: none / possible / clear | Wall kept / in part | Forest kept / in part | Arrangement kept / in part | Layout: with the plain image |
|---|---|---|---|---|---|---|---|
| Name, `tropical plants`, recipient | 5 / 0 | 0 | 8 / 0 / 0 | 4 / 0 | 2 / 2 | 5 / 3 | 0.92 |
| Name, `a quiet library`, own | 3 / 1 | 0 | 7 / 1 / 0 | 4 / 0 | 2 / 2 | 3 / 5 | 0.91 |
| Name, `a quiet library`, recipient | 4 / 1 | 0 | 7 / 1 / 0 | 4 / 0 | 2 / 2 | 3 / 5 | 0.91 |
| Category and suffix, `tropical plants`, recipient | – | 0 | 8 / 0 / 0 | 4 / 0 | 4 / 0 | 6 / 2 | 0.97 |

- Both possible cases are papaya with seed 17: faint beams or a pale panelled structure that can be a greenhouse. An earlier image of this plant and seed without any library text has the same mark, so it is no sign of the library.
- No background is replaced in the 32 new images.
- Orchids with the library text and the image of the recipient: three slipper orchids with seed 16, and one flower close to Zygopetalum with seed 17. They fit the category and not the name. Alone, `moth orchid` gives slipper-like orchids as well ([name space](krea2-name-space.md)). The words `tropical plants` before the name probably help to fix the kind.

## What is separated

| Factor | Result |
|---|---|
| Semantic content | The plants match the names in every name arm |
| Words before the name | Not needed for the transfer in general. They can change the kind of orchid |
| Image that the donor has read | No effect shown, for the name rows and for the prompt's own tokens |
| Position, number of rows, text mask | Equal in all name arms. Their share in the effect is not measured |
| Magnitude | Not separated. The copied change of the prompt's own tokens is 5% to 12% of the state. For the name rows the recipient has only padding, so their relative change is no measure of strength |
| Attention from the image rows | Not measured |

## Interpretation

- **Name states after block 7 are portable** between two contexts and between images, for these plants. This makes a representation of single kinds that does not depend on the prompt a possible building block. It is still a lookup: each state comes from a name, and nothing here chooses a name for a generic prompt.
- **The prompt's own tokens fail by copying.** Three explanations stay open: the copied change is too small, the image rows take too little from these tokens, or the change holds no plant that the later blocks can use.
- **No adapter follows from this.** The test does not show where the unmodified model chooses a plant.

## Limits

- 8 images per arm are 4 plants with 2 seeds. Moth orchid never transfers after block 7.
- Two contexts, one category, Turbo only, one labeler.

## Next decisive step

The [strength test](../experiments/krea2-swaps.md#strength-and-content-of-the-prompts-own-tokens) enlarges the copied change, writes name states over existing tokens, and measures the attention: 32 images.
