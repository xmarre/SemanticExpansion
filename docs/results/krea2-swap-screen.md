# Krea 2 Turbo: screen of name and suffix tokens

Evidence class: exploratory, one informative plant, 8 seeds, labels blind to the arm. The design and the decision rule are in [krea2-swaps.md](../experiments/krea2-swaps.md).

## Setup

- Plan `experiments/swaps-screen.json`, code at `5de84eb`: 64 images, seeds 0 to 7, batch size 4, no failed samples.
- Krea 2 Turbo in BF16, 1024×1024, 8 steps, guidance 0, `mu` 1.15. The weight files are those of the [pilot](krea2-pilot.md).
- Deviation: the text encoder was scaled FP8, expanded to bfloat16.
- Site `taps`: the hidden states of the text encoder before the model fuses its layers.
- torch 2.16.0+cu132, diffusers 0.43.0, transformers 5.27.1, NVIDIA RTX PRO 6000 Blackwell.
- Speed 6.7 s per image (median), about 59 GiB of VRAM.

## Tool check on the real weights

The check passed for both plants. Records: `results/krea2-swaps/checks/`.

| Check | Result |
|---|---|
| Session without edits, identity swap at every tested site | No change, not even by one bit |
| Full replacement before block 0 | Exactly the output of the named prompt |
| Category tokens of the generic and the named prompt | Exactly equal. The causal property of the encoder holds on the real weights |
| Text tokens in reversed order | 2% of the effect of the name, within the limit for rounding |
| Full replacement of the text rows at block 7 | Differs from the named output by 27% (Alocasia) and 79% (bird of paradise) of the effect. The image rows have then already read the generic text. Measured in one transformer call at sigma 1 |

## Observations

Labels: one vision model labeled 768 px copies of both swap tests, 120 distinct images shuffled under random names, without arms, prompts or key. The hash of the key was sent before labeling. During part of the work the labeler could see a summary of the expected outcome, so the labels are blind to the arm and not to the general claim. Only confirmed plants count. A person has checked only a few labels of this project ([human check](human-label-check.md)). Labels, key and verdicts: `results/krea2-swaps/labels/`.

Images of 8 in which the plant is confirmed:

| Text states | Alocasia | Bird of paradise |
|---|---|---|
| Generic prompt, unchanged | 0 | 0 |
| Named prompt, unchanged | 8 | 0 |
| Generic prompt with the name tokens of the named prompt | 8 | 0 |
| Generic prompt with the 5 suffix tokens of the named prompt | 0 | 0 |

- **Alocasia:** the name tokens gave the plant in every image, and the suffix tokens in none. In the arms with the states of bird of paradise, Alocasia appeared in 0 of 8.
- **Bird of paradise:** `not_tested`, because the unchanged named prompt never shows it beyond doubt. No image shows a flower, and the leaves cannot be told from the banana-like plant that is in every generic image.
- **Default scene:** the banana-like plant is in 7 of 8 named images and in 8 of 8 images of every other cell. The name adds Alocasia to the default scene and does not replace all of it.
- **Layout, by eye by a reader who knew the arms:** the name swap replaced the main plant by one central plant, close to the named prompt, and kept the setting only in part. The suffix swap mostly kept the layout, but 3 of 8 seeds changed from a forest to a wall.

## Interpretation

- **Informative result:** the suffix states of the named prompt did not produce Alocasia. Zero of 8 still allows a rate of up to 31% (one-sided 95% bound).
- **Close to a positive control:** the encoder is causal, so the category tokens are equal in both prompts. The name arm therefore nearly restores the named prompt and differs from it only in the 5 suffix states. Its 8 of 8 is expected. It adds only that the suffix states of the named prompt are not needed, and it is not evidence for a mechanism.
- The suffix states are not without effect, because they changed the scene in some seeds.
- The result does not show that the generic representation lacks the concept. It shows which rows can carry the concept into the image model.
- A direction needs the same result for a second plant. Traveller's palm is a better second plant than bird of paradise, because it is distinct from the generic scenes in the pilot.

## Next decisive step

The suffix alone is an unlikely target at this site. The open question is whether the existing category tokens can carry the concept at a constant token count, or whether it needs additional text rows. The first case allows a mechanism that rewrites rows, the second needs one that adds them. The category screen in [krea2-swaps.md](../experiments/krea2-swaps.md) tests this.
