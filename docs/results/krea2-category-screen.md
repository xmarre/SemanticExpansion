# Krea 2 Turbo: rewriting existing prompt tokens

Evidence class: exploratory, two plants, 8 seeds, labels blind to the arm. The question, arms and decision rule were fixed before generation ([protocol](../experiments/krea2-swaps.md#category-screen-rewriting-existing-tokens)).

**Result: `not_shown` for both plants and both rewriting arms.** States copied from a prompt that names the plant first, written into the existing tokens of `tropical plants`, did not bring out Alocasia or traveller's palm.

## Setup

- Plan `experiments/category-screen.json`, code at `3ab01b5`: 80 images, seeds 0 to 7, batch size 4, no failed samples.
- Krea 2 Turbo in BF16, 1024×1024, 8 steps, guidance 0, `mu` 1.15. The weight files are those of the [pilot](krea2-pilot.md). Deviation: scaled FP8 text encoder, expanded to bfloat16.
- Site `taps`: the hidden states of the text encoder before the model fuses its layers.
- torch 2.16.0+cu132, diffusers 0.43.0, transformers 5.27.1, NVIDIA RTX PRO 6000 Blackwell. 6.8 s per image (median), about 60 GiB of VRAM.
- The tool check passed for both plants, with exact identity swaps and exact full replacement at `taps`.

## Observations

Labels: one vision model labeled 768 px copies of both swap tests, 120 distinct images shuffled under random names, without arms, prompts or key. The hash of the key was sent before labeling. During part of the work the labeler could see a summary of the expected outcome, so the labels are blind to the arm and not to the general claim. Only confirmed plants count. No person has checked the labels. Labels, key and verdicts: `results/krea2-swaps/labels/`.

Images of 8 in which the target plant is confirmed. No other arm contains even a probable case:

| Text states | Alocasia | Traveller's palm |
|---|---|---|
| Generic prompt | 0 | 0 |
| Name-first prompt | 8 | 8 |
| Generic, 3 category tokens from the name-first prompt | 0 | 0 |
| Generic, category and suffix tokens from the name-first prompt | 0 | 0 |
| Generic, category tokens changed at random by the same length | 0 | 0 |

- Neither plant is confirmed or probable in the arms of the other plant.
- **Default scene:** the banana-like plant is in 8 of 8 images of every rewriting arm and of the generic prompt. With the name first it is in 1 of 8 images for Alocasia and in 7 of 8 for traveller's palm.
- **Monstera** is confirmed in 4 of 8 generic images and in 2 to 5 of 8 in the rewriting arms. These differences are within chance at this sample size.
- **Layout, by eye by a reader who knew the arms:** the category swap changed the scene clearly in 4 of 8 Alocasia seeds and less for traveller's palm. The random change and the combined swap mostly kept it.
- By the same reader, two images may be hybrids, both in the category arms. The blind labels mark none, but did not check for hybrids systematically: a bird of paradise flower on a plant with patterned leaves, and a red flower head on a bare stem.

**Raw judge scores** of the target plant, as supporting evidence ([data](krea2-swap-labels.md)). The table gives the median change against the generic image with the same seed, and the number of seeds with a higher score:

| Arm | Alocasia | Traveller's palm |
|---|---|---|
| Name-first prompt | +7.1, 8 of 8 | +7.1, 8 of 8 |
| Category tokens | −1.3, 2 of 8 | +0.2, 5 of 8 |
| Category and suffix tokens | −0.8, 2 of 8 | +0.9, 7 of 8 |
| Random change | −0.4, 3 of 8 | +0.2, 6 of 8 |

The scores agree with the labels. The small rise for traveller's palm in the combined arm is about 12% of the effect of the name and does not pass the test used here (two-sided p = 0.07). A weak trace of that name in the later tokens is possible. Alocasia shows none.

## Interpretation

- **The plant enters through the name tokens.** The combined arm contains every token of the name-first prompt except the name tokens. Removing those rows removed the plant in all images, although the remaining tokens had read the name. For these prompts and this site, the name tokens are therefore necessary, and the encoder does not pass enough plant identity on to the later tokens to make the plant appear.
- **The rows themselves are not excluded as carriers.** The failure can come from the donor states, which may hold little of the name, and not from the rows. States of the name tokens, or a learned change, were not written into the category rows.
- The changed scenes show that these tokens influence the image, but not with the name's identity.
- Zero of 8 still allows a rate of up to 31% per plant (one-sided 95% bound).
- The result does not show whether the generic states contain the plant in a form that this test cannot read.

## Next decisive step

Test whether name states taken from an unrelated context work as added tokens, whether one token is enough, and what an average over several plants gives. The design and the reasons for this order are in the [protocol](../experiments/krea2-swaps.md#added-tokens-portable-name-states-and-their-average).
