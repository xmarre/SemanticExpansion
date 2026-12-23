# Krea 2 Turbo: rewriting existing prompt tokens

Evidence class: exploratory, two plants, 8 seeds. The counts below were made by eye by one reader who knew the arms. Blind labels are not included yet. The question, arms and decision rule were fixed before generation ([protocol](../experiments/krea2-swaps.md#category-screen-rewriting-existing-tokens)).

**Result: not shown.** States copied from a prompt that names the plant first, written into the existing tokens of `tropical plants`, did not bring out Alocasia or traveller's palm.

## Setup

- Plan `experiments/category-screen.json`, code at `3ab01b5`: 80 images, seeds 0 to 7, batch size 4, no failed samples.
- Krea 2 Turbo in BF16, 1024×1024, 8 steps, guidance 0, `mu` 1.15. The weight files are those of the [pilot](krea2-pilot.md). Deviation: scaled FP8 text encoder, expanded to bfloat16.
- Site `taps`: the hidden states of the text encoder before the model fuses its layers.
- torch 2.16.0+cu132, diffusers 0.43.0, transformers 5.27.1, NVIDIA RTX PRO 6000 Blackwell. 6.8 s per image (median), about 60 GiB of VRAM.
- The tool check passed for both plants, with exact identity swaps and exact full replacement at `taps`.

## Observations

Images of 8 that show the target plant:

| Text states | Alocasia | Traveller's palm |
|---|---|---|
| Generic prompt | 0 | 0 |
| Name-first prompt | 8 | 8 |
| Generic, 3 category tokens from the name-first prompt | 0 | 0 |
| Generic, category and suffix tokens from the name-first prompt | 0 | 0 |
| Generic, category tokens changed at random by the same length | 0 | 0 |

- Neither plant is recognizable in the arms of the other plant.
- **Layout:** the category swap changed the scene clearly in 4 of 8 Alocasia seeds and less for traveller's palm. The random change and the combined swap mostly kept it.
- Two images may be hybrids, both in the category arms: a bird of paradise flower on a plant with patterned leaves, and a red flower head on a bare stem.

## Interpretation

- **The plant enters through the name tokens.** The combined arm contains every token of the name-first prompt except the name tokens. Removing those rows removed the plant in all images, although the remaining tokens had read the name. For these prompts and this site, the name tokens are therefore necessary, and the encoder does not pass a usable plant identity on to the later tokens.
- **The rows themselves are not excluded as carriers.** The failure can come from the donor states, which may hold little of the name, and not from the rows. States of the name tokens, or a learned change, were not written into the category rows.
- The changed scenes show that these tokens influence the image, but not with the name's identity.
- Zero of 8 still allows a rate of up to 31% per plant (one-sided 95% bound).
- The result does not show whether the generic states contain the plant in a form that this test cannot read.

## Next decisive step

Separate the content from the number of rows. Compare two ways to supply the same compact name state to the generic prompt: added to an existing category token, which keeps the token count, and as one additional token. If the first works, a mechanism can rewrite tokens with suitable content. If only the second works, it needs additional tokens. If neither works, one vector is too small for a plant identity. Suitable targets are Alocasia and one plant with a large score distance in the [gap check](krea2-gap-check-judge.md), such as cacao or papaya.
