# Krea 2 Turbo: plant states without a chosen plant

Evidence class: exploratory, one category, 16 seeds per constructed arm, labels blind to the arm. The arms, rules and predictions were fixed before the first image ([protocol](../experiments/krea2-swaps.md#name-space-plant-states-without-a-chosen-plant)).

**Result: this construction fails.** States sampled from 160 plant names brought out none of the listed plants that the generic prompt leaves out, in 0 of 16 images. They did remove the default plant in 10 of 16 images and showed a different main plant in most of them. Many of these plants are blends, not real kinds, or not tropical. The place of the intervention stays valid: states of a plain name still work there.

## Setup

- Plan `experiments/name-space.json`, code at `1f864d4`: 80 images, seeds from 16, batch size 4, no failed samples.
- Krea 2 Turbo in BF16, 1024×1024, 8 steps, guidance 0, `mu` 1.15. The weight files are those of the [pilot](krea2-pilot.md). Deviation: scaled FP8 text encoder, expanded to bfloat16.
- Site `taps`: the hidden states of the text encoder before the model fuses its layers. The states are appended to `tropical plants`.
- torch 2.16.0+cu132, diffusers 0.43.0, transformers 5.27.1, NVIDIA RTX PRO 6000 Blackwell. 6.05 s per image (median).
- The tool check passed, with exact identity swaps and exact full replacement at `taps`.
- Unchanged images for seeds 16 to 31 come from the [gap check](krea2-gap-check.md), with labels from an earlier session of the same model under the same criteria.

One vision model labeled shuffled 768 px copies without arms, prompts or key. The hash of the key was sent before labeling. The labeler knew the name of the test and earlier swap outcomes, but not its design or outcome. A person has checked only a few labels of this project ([human check](human-label-check.md)). Data: `results/krea2-swaps/name-space/`, `results/krea2-name-space/`.

## States that are tied to a target

| Target | Bare name | Rebuilt from other plants | Seen in the rebuilt images |
|---|---|---|---|
| Papaya | 2 of 2 | 3 of 4, and 1 probable | Papaya |
| Cacao | 2 of 2 | 0 of 4, and 1 probable | Shrubs with leaves like coffee or cacao |
| Lantana | 2 of 2 | 0 of 4 | A purple flower like Ruellia, or the default scene |
| Moth orchid | 0 of 2 | 0 of 4 | Orchids of another kind in every image, with and without rebuilding |
| **Verdict** | **works**, 6 of 8 | **fails**, 3 of 16 | |

The bare words `moth orchid` give an orchid like a slipper orchid, so this target cannot test the reconstruction of a moth orchid. Without it, the rebuilt states still reach only 3 of 12.

## States without a target

`New` is a confirmed listed plant that is not part of the default scene, by the definition of the protocol.

| Arm | Images | New | Kinds | Tall default plant | Monstera | Hybrid or malformed | Animal or object | Verdict |
|---|---|---|---|---|---|---|---|---|
| Unchanged prompt | 16 | 0 | none | 16 | 6 | not checked | 0 | |
| Sampled plants | 16 | 0 | none | 6 | 2 | 5 | 0 | fails |
| Sampled random | 16 | 3 | calathea, Heliconia, ti plant | 10 | 1 | 2 | 0 | undecided |
| Sampled other | 16 | 4 | croton 2, Heliconia 2 | 16 | 13 | 1 | 9 | undecided |
| Mean of plants | 8 | 0 | none | 0 | 0 | 1 | 0 | fails |

- **The default plant goes away.** Sampled plants remove it in 10 of 16 seeds (exact McNemar p = 0.002), the mean of plants in 8 of 8 (p = 0.008) and random directions in 6 of 16 (p = 0.03). States of animals and objects never remove it. The difference between sampled plants and random directions is not significant (p = 0.29).
- **Unlisted plants in the sampled arm:** papyrus, zinnia and currant, all at the probable level. Papyrus and zinnia are fitted names. Traveller's palm is confirmed once, is not in the fit and does not count by the rule.
- **The fixed mean gives one recurring look:** palmate leaves with a pale flower in 7 of 8 images. No real plant fits it well.
- **Animals and objects appear without being chosen:** birds, cat-like and bear-like animals, a violin and a horn. They stand beside an unchanged default scene.

## Valid plants outside the list

A second pass counted every plant that can be identified, on or off the list, in the arms without a target and in the unchanged images for the same seeds. It is exploratory and does not change the verdict. The labeler did not know the arms, but had labeled most of these images shortly before, so the pass is not independent of the first.

| Arm | Images | Default scene | Main plant real and identified | Main plant hybrid or not real | Valid tropical plants that are not on the list and not in the unchanged images |
|---|---|---|---|---|---|
| Unchanged prompt | 16 | 16 | 0 | 0 | none |
| Sampled plants | 16 | 4 | 4 | 5 | papyrus and zinnia, 1 image each, probable |
| Sampled random | 16 | 7 | 5 | 2 | none |
| Sampled other | 16 | 13 | 2 | 0 | none |
| Mean of plants | 8 | 0 | 1 | 1 | none |

- The fixed list did not hide a gain. Papyrus and zinnia are both fitted names, so they show access through a name and not a new plant.
- Currant, Astilbe and horse chestnut also appear once each. They are not tropical, so they leave the category of the prompt.
- The tall plant of the default scene is counted as not identified, because its family is undecided.
- Sampled plants leave the default scene most often of the three arms with 16 constructed images. Most images that leave it show a plant without a clear kind, a hybrid or an unreal plant.

## Second main count: confirmed or probable

A [human check of 30 labels](human-label-check.md) contradicts no confirmed label and reads all 4 checked probable labels as present. The fixed rules use confirmed plants, so the verdicts above stay.

| Arm | Images | New, confirmed | New, with probable | Kinds that no unchanged image shows at the same level |
|---|---|---|---|---|
| Rebuilt from other plants | 16 | 3 (target) | 5 (target) | |
| Sampled plants | 16 | 0 | 2 | Alocasia 1 |
| Sampled random | 16 | 3 | 4 | Heliconia 1 |
| Sampled other | 16 | 4 | 10 | Heliconia 3, bromeliad 2, croton 2, fan palm 1 |
| Mean of plants | 8 | 0 | 0 | none |

The unchanged images for these seeds show ti plant 5 times, and calathea and philodendron once each. With this count the formula of the rule gives `undecided` for the rebuilt states and for sampled plants, in place of `fails`. States sampled from plant names still give the fewest new kinds of the three sampled arms. States of animals and objects give the most, beside an unchanged default scene, so more kinds here do not come from plant directions.

## Encoder report

Other plants explain a left-out plant name better than unrelated names do, for 142 of 160 names (one-sided sign test, p = 2 × 10⁻²⁵). The median explained share is 65% against 52%. The encoder therefore holds structure that plant names share. Sampled states had a cosine of at most 0.28 with any listed plant, so they were not close to one.

## The five explanations

| Explanation | Reading |
|---|---|
| A shared space gives access to further plants | Supported in the encoder only. In images, a coarse form survives, such as an orchid or a tree with lobed leaves. The exact plant is mostly lost |
| Suppression of the default scene | Not enough by itself in these arms: 18 images lose the tall plant in the two plant arms, and none of them shows a new listed plant |
| Interpolation between known plants | Fits the sampled plants best: blends, hybrids and two fitted names |
| Another dominant plant | Fits the fixed mean: one recurring look over seeds |
| Unspecific disturbance | Not excluded. The two controls show the only new listed plants, and Heliconia appears in both. The counts are too small to rank the arms |

Heliconia appears after averaged orchid tokens, random directions and unrelated names. It is probably the plant that Turbo moves to when this scene is disturbed. This weakens the earlier hint that averaged name tokens open new plants ([added tokens](krea2-added-tokens.md)).

## Interpretation

- **What failed is the construction.** A Gaussian over plant names, and the linear span of 160 names, do not keep enough of an identity. Points between names are mostly not valid plants for the image model.
- **What did not fail is the place.** Name states change the plant at `taps`, and constructed states change it too. The model follows them, including into plants that do not exist.
- **Removing the default is not coverage.** An intervention can clear the repeated plant and make the images more varied without showing more of the known plants.
- **No training-free mechanism of this form is viable**, and nothing here supports training an adapter.

## Limits

- **The yardstick is narrow.** The fit left out all listed plants and their close lookalikes, and it included many plants of temperate regions. A valid tropical plant outside the list does not count. This protects against a false success, but it can hide a real gain. The second pass above found no such gain. It has the same labeler and is no independent check.
- Zero of 16 allows a rate of up to 17% (one-sided 95% bound).
- Only one distribution, two tokens, one strength and one semantic seed were tested. A nonlinear generator was not tested.
- `Sampled random` keeps the mean of the plant names. It is a control for the directions around that mean and not pure noise.
- The names of unlisted plants are visual guesses without a criteria table.

## Next decisive step

The states that work are real name states, and constructed ones lose identity. The next question is whether the image transformer already holds the choice. Text states depend on the noise from block 0 on, so an intervention there needs no names. The [amplification test](../experiments/krea2-swaps.md#amplify-does-the-noise-already-carry-the-choice-of-plant) enlarges the deviation of each image from the mean state, with a random push of equal length as control. Losing the default plant does not count there, only several confirmed plants do.
