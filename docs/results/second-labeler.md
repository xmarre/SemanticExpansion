# Can Qwen3-VL-4B serve as a second image labeler?

Evidence class: empirical result on 60 fixed images from Krea 2 Turbo. Questions, images and pass criteria were committed before the first answer ([protocol](../second-labeler.md)). The answers were committed before the comparison.

**Result.** No. The model fails the fixed criteria in all three groups. It finds every concept that the existing labels call confirmed, but it also reports many concepts that those labels call absent. Its answers cannot be used as a second count.

| Group | Images | Kappa, at least 0.60 | Confirmed cells found, at least 70% | Absent cells called present, at most 3% | Passed |
|---|---|---|---|---|---|
| Named | 18 | 0.58 (0.49 to 0.68) | 20 of 20 | 7% (5 to 9) | no |
| Generic | 26 | 0.32 (0.23 to 0.40) | 9 of 9 | 12% (9 to 14) | no |
| Intervention | 16 | 0.39 (0.31 to 0.47) | 11 of 11 | 15% (11 to 19) | no |

Ranges are 95% bootstrap intervals over images. Every group is better than the baseline that ignores the image, and the model reports no concept in the plain gray images. Data: `results/second-labeler/`.

## What the failure means

- **The disagreement goes almost only one way.** The model calls 144 absent cells present. In the other direction it calls one probable cell absent and no confirmed cell absent. The model also calls all 40 confirmed cells present. Because it accepts lookalikes easily, this is only weak support for those labels. The test leaves open whether the labels miss some concepts.
- **Most of the excess is at the weaker level.** Of the 144 cells, the model calls 110 probable and 34 confirmed. The most frequent are bird's-nest fern (25) and Alocasia (15), all probable.
- **The first labeler looked again at 16 of the 24 images with such a confirmed answer**, not blind. It would raise none to confirmed. Ambiguous would have been defensible in place of absent for croton in one image and bromeliad in another. The labels stay as they are, and no confirmed count depends on them.
- **The model often accepts a lookalike.** One heliconia plant is confirmed as torch ginger and as bromeliad in the same image, a single red-leaved plant as ti plant, croton and caladium, and an isolated hill as canyon. This comes from a look at 8 disagreements after the comparison, chosen for strong disagreement, by the same kind of model that made the existing labels. It is an explanation and not a proof.
- **The order of the options matters.** With the options in reverse order, the model picks another level in 15% of the cells, and changes between present and not present in 7%.
- **Its ranking is good where it can be measured.** A confirmed image scores above an absent one with a chance of 0.97 to 1.00 for Monstera, ti plant and badlands. Only these three have enough confirmed images. By the protocol this cannot turn the failure into a pass. A threshold would need other images with trusted labels.

## Consequences

- The coverage results still rest on one labeler. The independent evidence is a [check by a person](human-label-check.md) on 30 images.
- No count from this model is reported next to the existing labels, and no earlier verdict changes.

## Limits

The existing labels are the reference here, and a person checked only 30 images of the project. Krea 2 is conditioned by the text part of the same model, so the two are only partly independent. The text part ran from FP8 weights, which can cost accuracy. This was not tested. The model saw 60 images from one generator and two categories.

## Run

174 s on an RTX PRO 6000 Blackwell, 98 questions, 1.6 s per question for all images, about 14 GB of VRAM. No error, no change to the code. The four option letters hold practically all probability in every answer, so the model followed the answer format.
