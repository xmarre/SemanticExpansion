# Krea 2 Turbo: name states added to a generic prompt

Evidence class: exploratory, four plants, labels blind to the arm. The question, arms and decision rules were fixed before generation ([protocol](../experiments/krea2-swaps.md#added-tokens-portable-name-states-and-their-average)).

**Result: all name tokens together work, one averaged token fails.** The states of a plant name, read after `a quiet library`, bring that plant into `tropical plants` in 15 of 16 images. One averaged token per name does so in 0 of 16.

## Setup

- Plan `experiments/added-tokens.json`, code at `eb4c194`: 56 images, seeds from 16, batch size 4, no failed samples.
- Krea 2 Turbo in BF16, 1024×1024, 8 steps, guidance 0, `mu` 1.15. The weight files are those of the [pilot](krea2-pilot.md). Deviation: scaled FP8 text encoder, expanded to bfloat16.
- Site `taps`: the hidden states of the text encoder before the model fuses its layers. The states are appended, and the tokens of the generic prompt stay unchanged.
- torch 2.16.0+cu132, diffusers 0.43.0, transformers 5.27.1, NVIDIA RTX PRO 6000 Blackwell. 6.2 s per image (median).
- The tool check passed, with exact identity swaps and exact full replacement at `taps`.

## Observations

One vision model labeled shuffled 768 px copies without arms, prompts or key. The hash of the key was sent before labeling. The labeler knew the name of the test and the outcomes of the earlier swap tests, but no outcome of this one. A person has checked only a few labels of this project ([human check](human-label-check.md)). Labels, key and verdicts: `results/krea2-swaps/added-tokens/`.

| Added states | Images | Added plant confirmed | Banana-like plant |
|---|---|---|---|
| None | 8 | 0 | 8 |
| Cacao, all tokens | 4 | 4 | 4 |
| Papaya, all tokens | 4 | 4 | 4 |
| Moth orchid, all tokens | 4 | 3, and 1 probable | 4 |
| Lantana, all tokens | 4 | 4 | 0 |
| One averaged token, four plants × 4 images | 16 | 0 | 14 |
| The four averaged tokens together | 8 | 0 | 5 |
| One average of all four plants | 8 | 0 | 8 |

With probable plants counted, all name tokens give 16 of 16 and one averaged token stays at 0 of 16. A [human check of 30 labels](human-label-check.md) contradicts no confirmed label and reads all 4 checked probable labels as present. Both verdicts are the same in both counts.

By the fixed rules, `tokens` works and `compact` fails. The average over plants is **not read**, because its rule needs working single tokens.

- **Judge:** it names every confirmed cacao, papaya, lantana and moth orchid. It also names moth orchid in the probable image and in one image with an orchid of another genus (four averaged tokens together).
- No added plant appears in the arm of another plant, so each effect is specific to its name.
- No image shows a library object. The context of the donor does not leak visibly.
- One image has a hybrid: orchid flowers on a thick bract spike, from the averaged orchid token. One cacao image has shapes between leaf and pod.

**Not planned, found after the fact:** averaged tokens gave other plants. Of the 24 images with one or four averaged tokens, 8 confirm a listed plant that no unchanged image shows:

| Averaged token of | Other plants confirmed |
|---|---|
| Moth orchid | Heliconia in 3 of 4 |
| Papaya | Traveller's palm in 2 of 4 |
| All four together | Heliconia in 2 of 8, ti plant in 1 of 8 |
| Cacao, lantana | None in 8 |

Heliconia is unmistakable in these images, and the calibrated judge names it in all 5. The two traveller's palms rest on the label alone: they look like the tall banana-like plant of the default scene with a clearer stalk base, so they are the weaker cases. Without them, 6 of 24 remain.

The 8 unchanged images here and the 24 of the [gap check](krea2-gap-check.md) confirm only Monstera. With probable plants, ti plant is in 4 of these 8 unchanged images and philodendron in 1, so ti plant is not a new kind at that level. Heliconia stays new. The same kind recurs over seeds, so each token acts more like a new fixed preference than like variety.

## Interpretation

- **A plant identity is a portable state.** It does not depend on being read next to `tropical plants`. This shows sufficiency and nothing about how the model chooses plants for the generic prompt.
- **It is a lookup so far.** The donors use the names of the plants.
- **Averaging loses the requested identity, but not every effect.** One averaged token never gave its own plant, and a token found by optimization was not tested. Two of the four averages still moved the image to other valid plants. Averaging is therefore not only destructive compression.
- **The cause of these other plants is open.** Five explanations fit so far:

| Explanation | Evidence here |
|---|---|
| A shared space that gives access to further plants | Possible. Three new kinds appear, but mostly one |
| Suppression of the default scene | Not required: the tall default plant is still present in 4 of the 8 images |
| Interpolation between known plants | Possible. One hybrid of an orchid with a bract spike |
| Another dominant plant | Fits best for the orchid average, with Heliconia in 3 of 4 seeds |
| Unspecific disturbance | Not excluded, because this test has no random token of equal length |

- **Repeated Heliconia is not wider coverage.** It can be one preference in place of another. The average over all four plants gave no new plant in 8 images.

## Limits

Four seeds per plant. The four plants were chosen because Turbo draws them by name. Named concepts were added to one generic prompt in one category. Explicit constraints in the prompt were not tested.

## Follow-up

The [name-space test](krea2-name-space.md) used fixed rules and matched controls. Sampled plant states gave no new listed plant. Heliconia also appeared with random directions and with states of unrelated names, so the unplanned finding above is probably a common reaction to a disturbance.
