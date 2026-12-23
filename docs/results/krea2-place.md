# Krea 2 Turbo: where and when the plant can still change

Evidence class: exploratory, four plants, two seeds, labels blind to the place and the plant. Arms and rules were fixed before the first image ([protocol](../experiments/krea2-swaps.md#place-where-and-when-the-plant-can-still-change)).

**Result: named text in steps 2 to 7 of 8 gives the named plant in 7 of 8 images and mostly keeps the plain scene. Named text in steps 0 and 1 gives the scene of the named image, and the named plant in only 1 of 8.** No tested place inside the model reaches the limit for a transfer in steps 0 and 1. The [amplification test](krea2-amplify.md) acted only in these two steps, so it does not test the steps in which the plant is easiest to change.

## Setup

- Plan `experiments/place.json`, code at `ab18fda`: 40 images, seeds 16 and 17, batch size 2, no failed samples.
- Krea 2 Turbo in BF16, 1024×1024, 8 steps, guidance 0, `mu` 1.15. The weight files are those of the [pilot](krea2-pilot.md). Deviation: scaled FP8 text encoder, expanded to bfloat16.
- Donor: `tropical plants, <name>` with the same seed. Recipient: `tropical plants`. All rows of one stream are replaced.
- torch 2.16.0+cu132, diffusers 0.43.0, transformers 5.27.1, NVIDIA RTX PRO 6000 Blackwell. 6.89 s per image (median).
- Noise levels: steps 0 and 1 go from 1.00 to 0.90, steps 2 to 7 from 0.90 to 0.

One vision model labeled 50 shuffled 768 px copies: 40 new images, 8 images of the named prompts and 2 of the plain prompt. A second blind pass compared 48 images with the plain image of their seed. The hashes of both keys were sent before the labels. The labeler knew the general question of the test, but no arm, protocol or outcome. A person has checked only a few labels of this project ([human check](human-label-check.md)). Data: `results/krea2-swaps/place/`, `results/krea2-place/`.

## The writes were applied

| Place | Steps | Distance between recipient and donor before the write | After it, read by the next module |
|---|---|---|---|
| `taps` | 0 to 1, 2 to 7 | 46% to 49% | 0 |
| `block.07.text` | 0 to 1 | 43% to 48% | 0 |
| `block.14.text` | 0 to 1 | 50% to 76% | 0 |
| `block.14.image` | 0 to 1 | 27% to 33% | 0 |

Every planned step is present for every image. The tool check passed, with an exact result for replaced image rows after the last block. A missing plant is therefore not a failed write.

## Named identity

`C` is a confirmed target plant, `–` an absent one. No target is probable or ambiguous, so the count with probable plants is the same. The plain image shows none of the four plants. The named image shows its plant in 8 of 8.

| Place, steps | Cacao 16 | 17 | Papaya 16 | 17 | Moth orchid 16 | 17 | Lantana 16 | 17 | Sum | Reading |
|---|---|---|---|---|---|---|---|---|---|---|
| Named prompt | C | C | C | C | C | C | C | C | 8 of 8 | control |
| `taps`, 0 to 1 | – | – | – | – | – | – | – | C | **1 of 8** | No transfer shown |
| `block.07.text`, 0 to 1 | – | – | – | – | C | C | – | – | **2 of 8** | Partial |
| `block.14.text`, 0 to 1 | – | – | – | – | – | – | – | – | **0 of 8** | No transfer shown |
| `block.14.image`, 0 to 1 | – | – | – | – | – | – | – | – | **0 of 8** | No transfer shown |
| `taps`, 2 to 7 | C | C | C | C | C | – | C | C | **7 of 8** | Transfer |

## Unrelated content

Compared with the plain image of the same seed. The layout values are mean correlations of 16×16 luminance maps.

| Place, steps | Layout: with the plain image | With the named image | Background kept / in part / replaced | Arrangement kept / in part / replaced |
|---|---|---|---|---|
| Named prompt | 0.44 | 1.00 | 0 / 0 / 8 | 0 / 4 / 4 |
| `taps`, 0 to 1 | 0.51 | 0.84 | 0 / 1 / 7 | 0 / 4 / 4 |
| `block.07.text`, 0 to 1 | 0.52 | 0.66 | 0 / 3 / 5 | 0 / 4 / 4 |
| `block.14.text`, 0 to 1 | 0.70 | 0.51 | 0 / 5 / 3 | 1 / 6 / 1 |
| `block.14.image`, 0 to 1 | 0.58 | 0.80 | 0 / 1 / 7 | 1 / 3 / 4 |
| `taps`, 2 to 7 | 0.89 | 0.46 | 5 / 3 / 0 | 4 / 4 / 0 |

- **Late named text adds the plant to the plain scene.** Only 3 of 8 images change the background, and only in part. No arrangement is replaced.
- **Early named text brings the scene of the named image without its plant.** Something else stands in the place of the named plant: palms for papaya, a bird of paradise or an unreal flower for moth orchid, a shrub with a single flower for lantana, a forked tree without pods for cacao.
- A replaced background in the early arms is the scene of the donor and not damage. All images have good technical quality and stay tropical plants. Two are labeled as hybrids: `taps`, 0 to 1, moth orchid 17, and `block.14.text`, lantana 16.
- There are only two plain images, so these counts describe two scenes. No pair measures how much an ordinary change of the prompt alters a scene, except the 8 named images, which all replace the background.

## What the failures mean

| Case | Evidence |
|---|---|
| Hook or write failed | Excluded |
| Named identity transferred | `taps` in steps 2 to 7. For moth orchid also `block.07.text` in steps 0 to 1 |
| Applied without effect | Excluded for every arm. All of them change the scene |
| Two steps are too few | Fits best. Even complete named text in steps 0 and 1, which equals text and image rows together at any block, gives the plant once |
| The transplant method failed at blocks 7 and 14 | Cannot be judged. The complete swap does not work in these steps either, so the early arms inside the model **give no information** about whether these places can carry a plant |

Moth orchid after block 7 is an exception: 2 of 2, while the complete swap gives 0 of 2. Two images are too few to explain it.

## Interpretation

- **Composition first, plant later, for the two windows tested.** In the first two steps the text sets the scene, the size and the position of the main objects. The kind of plant follows mainly from the text in the later steps. This is shown for four plants in one category, with names, on Turbo.
- **The amplification test used the wrong steps for the choice of plant.** It changed the layout and not the kinds, which fits this order. The seed-dependent hypothesis is therefore not refuted. It has not been tested in steps 2 to 7.
- **Size of the push.** The named change after blocks 7 and 14 is 43% to 76% of the state. The natural difference between seeds is 3% to 10%, and gain 8 made it 18% to 70%. The length of the push was therefore close to that of a named change. Its direction was not compared with that of a name, because the states of this run were not stored.
- **A slot can be filled in several ways (hypothesis).** Generic text placed palms, a bird of paradise and flowering plants where early named text had left a position. If a varied composition in the first steps makes the generic text choose more kinds, no name would be needed later. Here the composition came from names, so this run does not show it. Refuted if varied compositions without names keep the same few kinds.

Sufficiency under these conditions does not show that the unchanged model makes its choice in steps 2 to 7. Nothing here is a mechanism, and nothing supports training an adapter.

## Limits

- 8 images per arm are 4 plants with 2 seeds, not 8 independent samples.
- Steps 2 to 7 are six steps and steps 0 to 1 are two, so "later" and "more steps" are not separated. The follow-up has an arm with only steps 2 to 3 for this.
- From step 1 on, a swap of one stream meets latents that differ from those of the donor run.
- One category, Turbo only. Raw has 52 steps and can divide them differently.

## Follow-up

The [late steps](krea2-place-late.md) tested the same places in steps 2 to 7, and shorter windows. Steps 2 to 3 give 2 of 8, so position and number of steps stay unseparated. Text rows after block 7 can carry a plant in part.
