# Krea 2 Turbo: enlarged differences between seeds

Evidence class: exploratory, one category, 8 seeds per arm, labels blind to the arm. Arms and rules were fixed before the first image ([protocol](../experiments/krea2-swaps.md#amplify-does-the-noise-already-carry-the-choice-of-plant)).

**Result: undecided by the rule, with no sign of a gain.** Larger seed-dependent differences in the text states gave a new listed plant in 2 of 32 images. A random push of equal length gave one in 4 of 32. All new plants are kinds that earlier disturbances already showed. The default plant stays in all 64 images.

At most 1 of 32 would have been `fails`, so the count is one image above that limit.

## Setup

- Plan `experiments/amplify.json`, code at `84b14bd`: 64 images, seeds 16 to 23, batch size 4, no failed samples.
- Krea 2 Turbo in BF16, 1024×1024, 8 steps, guidance 0, `mu` 1.15. The weight files are those of the [pilot](krea2-pilot.md). Deviation: scaled FP8 text encoder, expanded to bfloat16.
- Change: text states after block 7 or 14, in steps 0 and 1 of 8. `Amplified` enlarges the deviation of an image from the mean over 16 other seeds by the gain. `Random` pushes each token by the same length in a random direction.
- torch 2.16.0+cu132, diffusers 0.43.0, transformers 5.27.1, NVIDIA RTX PRO 6000 Blackwell. 5.67 s per image (median).
- The tool check passed, with exact identity swaps at both sites.

One vision model labeled 72 shuffled 768 px copies, 64 new and 8 unchanged, without arms, prompts or key. The hash of the key was sent before labeling. The labeler knew the folder name `amplify` and part of the earlier swap outcomes. A person has checked only a few of the labels ([human check](human-label-check.md)). Data: `results/krea2-swaps/amplify/`, `results/krea2-amplify/`.

## Natural differences between seeds

| Text states after | Step | Deviation relative to the length of the state | Mean cosine between seeds |
|---|---|---|---|
| Block 7 | 0 | 2.6% | 0.9994 |
| Block 7 | 1 | 3.9% | 0.9987 |
| Block 14 | 0 | 4.7% | 0.9975 |
| Block 14 | 1 | 10.0% | 0.9895 |

The text states hardly differ between seeds. Gain 8 adds 7 times this deviation, so the push is between 18% and 70% of the length of the state.

## Five outcomes

| Outcome | Amplified, 32 images | Random, 32 images | Unchanged, 8 images |
|---|---|---|---|
| Missing concepts, confirmed | **2** (croton; calathea with Heliconia) | **4** (croton 2, calathea 2) | 0 |
| Valid tropical plants outside the list that the unchanged images do not show | 0 | 0 | |
| Default tall plant kept | 32 | 32 | 8 |
| Hybrid or malformed plants | 0 | 0 | 0 |
| Good technical quality, category `yes` | 32 | 32 | 8 |

Paired test for missing concepts: 2 pairs with only the amplified image, 4 with only the random image, one-sided p = 0.89. No arm was excluded and no image was `unclear`, so the result with all arms and the result with `unclear` as a failure are the same.

| Place and gain | Amplified: new | Random: new |
|---|---|---|
| Block 7, gain 3 | 0 of 8 | 1 of 8 |
| Block 7, gain 8 | 1 of 8 | 2 of 8 |
| Block 14, gain 3 | 1 of 8 | 0 of 8 |
| Block 14, gain 8 | 0 of 8 | 1 of 8 |

### Second main count: confirmed or probable

A [human check of 30 labels](human-label-check.md) contradicts no confirmed label and reads all 4 checked probable labels as present. Counts with probable plants therefore stand beside the confirmed counts. The fixed rule uses confirmed plants, so its verdict stays.

| Listed plants other than the usual ones | Amplified | Random | Unchanged |
|---|---|---|---|
| Images with any | 20 of 32 | 15 of 32 | 4 of 8 |
| Ti plant | 16 | 11 | 3 |
| Calathea | 6 | 6 | 0 |
| Croton | 2 | 4 | 2 |
| Heliconia | 1 | 1 | 0 |
| Bromeliad | 1 | 0 | 0 |
| Images with a kind that unchanged images do not show | **7 of 32** | **7 of 32** | |

- Any such plant: 7 against 2 pairs, one-sided p = 0.09. Ti plant drives the difference (6 against 1 pairs, p = 0.06). It is already in 3 of 8 unchanged images, so more of it is no new coverage. At this level croton is not new either.
- Kinds that the unchanged images do not show: 5 against 5 pairs, p = 0.62. Amplification has no advantage in this reading.
- The formula of the rule, applied to these counts, gives `mode replacement` for both forms.

### Other counts

These counts were chosen after the labels were known. They do not change the verdict.

- **Red foliage as one group** (croton or ti plant, which are hard to separate): 17 against 14 (5 against 2 pairs, p = 0.23).
- **Bromeliad** is probable once, with amplification after block 14 at gain 8. It is the only plant in the set that no earlier disturbance showed, and it is one image.
- **Dieffenbachia**, off the list, is probable in 6 amplified, 1 random and 2 of 8 unchanged images.

## Layout

Correlation of 16×16 luminance maps:

| Arm | With the unchanged image, equal seed: amplified | Random | Between seeds: amplified | Random |
|---|---|---|---|---|
| Block 7, gain 3 | 0.91 | 0.88 | 0.50 | 0.53 |
| Block 7, gain 8 | 0.77 | 0.78 | 0.48 | 0.50 |
| Block 14, gain 3 | 0.91 | 0.92 | 0.49 | 0.56 |
| Block 14, gain 8 | 0.80 | 0.81 | 0.49 | 0.54 |

Unchanged images reach 0.53 between seeds. Both pushes change the layout by a similar amount, and more at the higher gain. Images with amplification differ slightly more between seeds. This is a descriptive layout effect and no evidence for coverage.

## Interpretation

| Reading | Evidence |
|---|---|
| Semantic information is amplified | Not supported. No new kind beyond the known ones, and not more than with the random push |
| Layout or framing | Present in both forms |
| General variation | Fits: the pictures change and the kinds of plants stay |
| Nonspecific disturbance | Remains a competing explanation for the few new plants. Both forms give similar, small numbers |

- The differences between seeds in these text states are small, and enlarging them mainly changes the layout.
- The push did not damage the images, so quality does not explain the null result. A larger push was not tested.
- **The place itself is not validated.** Name states work before the fusion of the encoder layers. No image test has shown yet that text states after block 7 or 14 can still set the plant in steps 0 and 1. If they cannot, no signal there could have helped.

## Limits

- The result holds **for text tokens after blocks 7 and 14, in steps 0 and 1, at gains 3 and 8**. It does not show that useful variation is absent from other blocks, other steps or the image tokens.
- 2 of 32 allows a rate of up to 18% (one-sided 95% bound). Images with one seed are near-copies, so the effective sample is smaller. With 32 pairs, a rise from 10% to 20% would usually be missed.
- Small companion plants decide the counts, and the labels of croton, ti plant and calathea are uncertain at this image size.
- One category, one wording, Turbo only.

## Follow-up

The [place test](krea2-place.md) shows that steps 0 and 1 mostly set the scene, and that named text sets the plant in steps 2 to 7. This test therefore did not reach the steps in which the plant is easiest to change. The places after blocks 7 and 14 are still not validated.
