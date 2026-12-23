# Krea 2 Turbo: the same places in later steps

Evidence class: exploratory, four plants, two seeds, labels blind to the place, the steps and the plant. Arms, rules and scores were fixed before the first image ([protocol](../experiments/krea2-swaps.md#late-steps)). It continues the [first place test](krea2-place.md).

**Results:**

1. **Text rows inside the model can carry a named plant, but only in part.** Named text rows after block 7 in steps 2 to 7 give the plant in 5 of 8 images and mostly keep the plain scene. The limit for a transfer was 6. After block 14 they give 0 of 8.
2. **Position and number of steps are not separated.** Named text in steps 2 to 3 gives the plant in 2 of 8 images (4 with probable ones), in steps 0 to 1 in 1 of 8. The 7 of 8 for steps 2 to 7 needs more than either short window.
3. **Image rows after block 14 give 8 of 8, but with the whole named image.** This moves a picture and does not isolate a plant.
4. **Natural differences between seeds do not point to plants in particular in the later steps.** An unrelated object overlaps with them as much as plant names do.

## Setup

- Plan `experiments/place-late.json`, code at `fb8f3be`: 40 images, seeds 16 and 17, batch size 2, no failed samples. Model, settings and donor are those of the first place test.
- 11.0 s per image (median), because swaps inside the model also run the donor. The measurement of states took 4 minutes.
- Every swap was applied: the next module read exactly the donor state in every planned step.
- One vision model labeled 66 shuffled images: the 40 new ones, 8 of the named prompts, 2 of the plain prompt, and the 16 images with named text in steps 0 to 1 and 2 to 7. A second pass compared 64 pairs with the plain image. The hashes of all keys were sent first. The labeler recognized many repeated images. All 26 repeated images got the same confirmed plants, and all 24 repeated pairs the same levels. This agreement is therefore not independent. A person has checked only a few labels of this project ([human check](human-label-check.md)).
- Data: `results/krea2-swaps/place-late/`, `results/krea2-place/`.

## Identity

`C` confirmed, `p` probable, `a` ambiguous, `–` absent. A star marks a target with partly wrong morphology.

| Place, steps | Cacao 16 | 17 | Papaya 16 | 17 | Moth orchid 16 | 17 | Lantana 16 | 17 | Confirmed | Reading |
|---|---|---|---|---|---|---|---|---|---|---|
| Named prompt | C | C | C | C | C | C | C | C | 8 of 8 | control |
| `taps`, 2 to 7 | C* | C | C | C* | C | – | C | C | 7 of 8 | positive control |
| `taps`, 0 to 1 | – | – | – | – | – | – | – | C | 1 of 8 | earlier run |
| `taps`, 2 to 3 | – | – | a | p* | C* | – | C | p* | **2 of 8** | Partial |
| `taps`, 4 to 7 | – | – | – | p* | – | – | C | – | **1 of 8** | No transfer shown |
| `block.07.text`, 2 to 7 | – | C | C | C | – | – | C | C | **5 of 8** | Partial |
| `block.14.text`, 2 to 7 | – | – | – | – | – | – | – | – | **0 of 8** | No transfer shown |
| `block.14.image`, 2 to 7 | C | C | C | C | C | C | C | C | **8 of 8** | Transfer, with the donor's picture |

Confirmed or probable targets, as the second main count: `taps` in steps 2 to 3 gives **4 of 8**, in steps 4 to 7 **2 of 8**. All other arms stay the same. A [human check of 30 labels](human-label-check.md) contradicts no confirmed label and reads all 4 checked probable labels as present.

Steps 2 to 3 against 0 to 1, over 8 pairs of plant and seed: confirmed, 2 pairs only in the later window and 1 only in the earlier one, one-sided p = 0.50. With probable targets, 3 against 0, p = 0.13. Position is not shown to matter in either count.

## Morphology, hybrids and scene

| Place, steps | Target present and correct / partly wrong | Hybrids | Layout: with the plain image | With the named image | Background kept / in part / replaced | Arrangement kept / in part / replaced |
|---|---|---|---|---|---|---|
| Named prompt | 8 / 0 | 0 | 0.44 | 1.00 | 0 / 0 / 8 | 0 / 4 / 4 |
| `taps`, 0 to 1 | 1 / 0 | 1 | 0.51 | 0.84 | 0 / 1 / 7 | 0 / 4 / 4 |
| `taps`, 2 to 3 | 1 / 3 | 2 | 0.90 | 0.46 | 5 / 3 / 0 | 4 / 4 / 0 |
| `taps`, 4 to 7 | 1 / 1 | 1 | 0.99 | 0.44 | 8 / 0 / 0 | 8 / 0 / 0 |
| `taps`, 2 to 7 | 5 / 2 | 0 | 0.89 | 0.46 | 5 / 3 / 0 | 4 / 4 / 0 |
| `block.07.text`, 2 to 7 | 5 / 0 | 0 | 0.91 | 0.45 | 5 / 3 / 0 | 3 / 5 / 0 |
| `block.14.text`, 2 to 7 | 0 / 0 | 0 | 0.96 | 0.45 | 6 / 2 / 0 | 7 / 1 / 0 |
| `block.14.image`, 2 to 7 | 8 / 0 | 0 | 0.53 | 0.96 | 0 / 0 / 8 | 0 / 4 / 4 |

- `Target present` counts confirmed and probable targets.
- All images have good technical quality and stay tropical plants.
- By eye, by a reader who knew the arms: with named text in steps 2 to 3 only, a new object usually stands where the longer window puts the plant, but the blind labels find wrong parts: Monstera-like leaves on a papaya trunk, or lantana flowers like a daisy.
- The two plain images are a wall and a forest. With the wall, late text swaps keep the background in 14 of 16 images over the arms `taps` 2 to 3, `taps` 2 to 7 and both text places. With the forest they keep it in 7 of 16.

## Text rows and image rows

- **Text rows after block 7** still give the image a plant. What the image needs from the named text is therefore partly read in blocks 8 to 27. Moth orchid fails for both seeds, and the text before the model gives it for one of them.
- **Text rows after block 14** change the state by 30% to 83% and the image very little. In these steps this is far less effect than the same change of text rows after block 7. The model has probably read the kind of plant from the text rows before block 15. The swap also leaves image rows from a generic run, so a mismatch of the two streams is not excluded.
- **Image rows after block 14** hold the picture of the donor so far, and the result is nearly the donor image (0.96). This shows that the image rows are enough to determine the output. It does not show a separate representation of the plant.

## Geometry of the text states

Share of the squared change that lies in the space of 12 generic seeds, over the 8 tokens that both prompts share. The space has 11 dimensions of 49,152. Its effective rank (participation ratio) is 3.1 to 6.0, so a few directions dominate. Values are for raw states. Scaling each token to its mean length changes the plant shares by at most 0.05.

| Place | Step | Plant names | Unrelated object | Other generic seeds | Random, matched | Length: plant change | Natural |
|---|---|---|---|---|---|---|---|
| `block.07.text` | 0 | 0.13 | 0.07 | 0.58 | 0.0002 | 13% | 3% |
| `block.07.text` | 1 | 0.24 | 0.11 | 0.54 | 0.0002 | 12% | 5% |
| `block.07.text` | 2 | 0.25 | 0.15 | 0.50 | 0.0003 | 13% | 5% |
| `block.07.text` | 3 | 0.28 | 0.21 | 0.49 | 0.0003 | 12% | 5% |
| `block.07.text` | 5 | 0.29 | 0.30 | 0.49 | 0.0003 | 11% | 5% |
| `block.07.text` | 7 | 0.30 | 0.31 | 0.44 | 0.0003 | 10% | 5% |
| `block.14.text` | 0 | 0.17 | 0.08 | 0.68 | 0.0003 | 22% | 6% |
| `block.14.text` | 1 | 0.28 | 0.16 | 0.60 | 0.0003 | 22% | 11% |
| `block.14.text` | 2 | 0.29 | 0.20 | 0.61 | 0.0003 | 23% | 14% |
| `block.14.text` | 3 | 0.31 | 0.23 | 0.51 | 0.0003 | 23% | 13% |
| `block.14.text` | 5 | 0.39 | 0.36 | 0.58 | 0.0004 | 23% | 14% |
| `block.14.text` | 7 | 0.33 | 0.37 | 0.56 | 0.0004 | 17% | 10% |

- Plant names and the unrelated object both lie far above random directions of the same dimension (0.0002 to 0.0004). Activations share a few strong directions, so the random baseline is too weak to show a relation to plants.
- In steps 0 to 2, plant names overlap more than the unrelated object (0.13 to 0.29 against 0.07 to 0.20). From step 5 on, both are about equal. One unrelated object is a small control.
- From step 1 on, the images of the two runs differ as well, so part of the change shows another scene and not another plant.
- **This is descriptive.** The overlap does not show that the model selects a plant through these directions. Most of a named change, 61% or more, lies outside the space.
- The measure leaves out the name tokens, which exist only in the named run.

## Interpretation

- **An order of change, as far as interventions show it:** steps 0 to 1 change the scene, steps 2 to 3 place an object in it, and named text over all of steps 2 to 7 makes it a correct plant most often. This describes what an intervention can still do. It does not show when the unchanged model settles on a plant.
- **The first place test read too much into the timing.** Its difference between steps 0 to 1 and 2 to 7 also contains the number of steps.
- **The seed hypothesis is weaker, and not refuted.** Block 7 can carry identity in later steps, so amplification there would act at a place with partial control. The geometry gives no sign that natural differences there prefer plants over other content. A push along them is therefore not the best next test.
- **No mechanism follows from this.** The names supply the choice in every arm that works. Nothing here supports training an adapter.

## Limits

- 8 images per arm are 4 plants with 2 seeds. Differences of 1 or 2 images between arms mean nothing. `block.07.text` (5) and the positive control (7) are not distinguishable.
- Full swaps of all text rows were used, so the token that carries the plant is not known.
- One category, Turbo only, one labeler that knew many of the repeated images.

## Next decisive step

Find the smallest sufficient change inside the model: the [token test](../experiments/krea2-swaps.md#tokens-inside-the-model), 40 images. Its main question is whether the generic prompt's own tokens can carry a plant after some blocks. If they can, a mechanism does not need additional tokens. If only the name tokens can, it has to add tokens or act on the image rows.
