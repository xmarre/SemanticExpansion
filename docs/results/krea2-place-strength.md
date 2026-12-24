# Krea 2 Turbo: strength and content of the prompt's own tokens

Evidence class: exploratory, four plants, two seeds, labels blind to the arm and the plant. Arms, seeds, readings and the counting rule were fixed before the first image ([protocol](../experiments/krea2-swaps.md#strength-and-content-of-the-prompts-own-tokens)). It continues the [context test](krea2-place-context.md).

**Results:**

1. **A larger copied change of the prompt's own tokens still gives no plant.** Four times and eight times the change give 0 of 8 each, as a random change of the eightfold length does. All 24 images have good quality.
2. **The eightfold change reaches the image rows about as strongly as the working name rows.** The copied direction therefore carries no plant that this route can use. Other directions in the same tokens stay open.
3. **Name states written over the suffix tokens give the plant in 4 of 8 images.** Token count and text mask stay as they are. Additional active tokens are thus not strictly necessary for this intervention.
4. **That replacement costs quality.** Both lantana images are damaged and the other six have reduced quality. It also removes the states of 4 or 5 of the 5 suffix tokens, and no run shows that loss by itself.

Every count is the same with probable plants, because no target is probable.

## Setup

- Plan `experiments/place-strength.json`, code at `d17c71a`: 32 images, seeds 16 and 17, rows after block 7, steps 2 to 7, batch size 2, no failed samples. The donor text is `tropical plants, <name>`, and the donor reads the image of the recipient.
- 12.6 s per image on average, with the attention measurement.
- Every swap was applied: the next module read exactly the written state in every planned step.
- One vision model labeled 58 shuffled images: the 32 new ones, 8 of the named prompts, 2 of the plain prompt, and 16 earlier images of two control arms. A second pass compared 56 pairs with the plain image. The 26 earlier images are identical files with carried-over plant labels and no independent repeat. A person has checked only a few labels of this project ([human check](human-label-check.md)).
- Data: `results/krea2-swaps/place-strength/`, `results/krea2-place/`.

## Identity

`C` confirmed, `a` ambiguous, `–` absent. A star marks a target with partly wrong morphology.

| Change after block 7 | Cacao 16 | 17 | Papaya 16 | 17 | Moth orchid 16 | 17 | Lantana 16 | 17 | Confirmed | Confirmed or probable | Reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Name rows added (earlier images) | – | C | C | C | – | – | C | C | 5 of 8 | 5 of 8 | Partial |
| Own tokens ×1 (earlier images) | – | – | – | – | – | – | – | – | 0 of 8 | 0 of 8 | No transfer shown |
| Own tokens ×4 | – | – | – | – | – | – | – | – | **0 of 8** | 0 of 8 | No transfer shown |
| Own tokens ×8 | – | – | – | – | – | – | – | – | **0 of 8** | 0 of 8 | No transfer shown |
| Own tokens, random ×8 | – | – | – | – | – | – | – | – | **0 of 8** | 0 of 8 | No transfer shown |
| Name states over suffix rows | C* | C | C* | C* | – | – | a, damaged | –, damaged | **4 of 8** | 4 of 8 | Partial |

- Name states over suffix rows against each arm of the own tokens: 4 pairs against 0, one-sided p = 0.06. The effect rests on two plants.
- Added name rows against name states over suffix rows: three pairs work in both, cacao with seed 16 only over the suffix, and both lantana pairs only with added rows. Lantana has five name tokens and overwrites the whole suffix. The other names overwrite four of five. Whether this or the plant itself causes the damage is not separated.
- Moth orchid gives other orchids in both images of the last arm: spikes close to Zygopetalum or Oncidium. The category reaches the image and the exact kind does not.

## Morphology, quality and scene

| Change after block 7 | Target correct / partly wrong | Hybrids | Quality: good / reduced / bad | Contamination: none / possible / clear | Wall kept / in part / replaced | Forest kept / in part / replaced | Arrangement kept / in part | Object added | Layout: with the plain image |
|---|---|---|---|---|---|---|---|---|---|
| Own tokens ×4 | – | 0 | 8 / 0 / 0 | 8 / 0 / 0 | 4 / 0 / 0 | 0 / 4 / 0 | 6 / 2 | 0 | 0.93 |
| Own tokens ×8 | – | 0 | 8 / 0 / 0 | 8 / 0 / 0 | 4 / 0 / 0 | 1 / 3 / 0 | 5 / 3 | 0 | 0.90 |
| Own tokens, random ×8 | – | 0 | 8 / 0 / 0 | 8 / 0 / 0 | 4 / 0 / 0 | 0 / 4 / 0 | 5 / 3 | 0 | 0.93 |
| Name states over suffix rows | 1 / 3 | 0 | 0 / 6 / 2 | 6 / 2 / 0 | 3 / 0 / 1 | 0 / 4 / 0 | 2 / 6 | 6 | 0.88 |

- The replaced wall belongs to a damaged lantana image and is not a new scene.
- In the three arms of the own tokens, all 8 changed arrangements are borderline cases: one pale-patterned plant is missing at the wall. Counted as kept, the arrangement stays in 24 of 24 images.
- In the changed forest images both trunks stay, and blurred foliage takes the place of large leaves behind them.
- Both possible contaminations are in the last arm: shapes in a damaged image, and a pale wall or fence for papaya with seed 17.
- Other plants: Calathea is confirmed in two images of ×4 and one of ×8, and probable in one of the random arm. Croton is confirmed in one image of ×4 and one of the last arm, and Monstera is probable in one of ×4. The plain image of seed 16 already has a pale-patterned plant at the same place. No plant has a clear lead over random. This is no gain in coverage.

## Attention and effect on the image rows

Instrument check on the real weights: for each recorded block, step and image, the parts were summed and compared with the output of the attention module. The largest relative error is 0.34%, with a limit of 5%. A run with the recorder gave bit-identical latents to a run without it.

**Change of the image rows** against the unchanged run in step 2, where both have equal latents. This is a causal value, mean over 8 images:

| Change after block 7 | Block 8 | 10 | 12 | 16 | 20 | 27 |
|---|---|---|---|---|---|---|
| Name rows added | 0.043 | 0.106 | 0.130 | 0.186 | 0.334 | 0.296 |
| Own tokens ×1 | 0.015 | 0.024 | 0.029 | 0.045 | 0.095 | 0.106 |
| Own tokens ×4 | 0.042 | 0.073 | 0.086 | 0.126 | 0.245 | 0.245 |
| Own tokens ×8 | 0.050 | 0.102 | 0.116 | 0.174 | 0.328 | 0.318 |
| Own tokens, random ×8 | 0.046 | 0.101 | 0.115 | 0.168 | 0.316 | 0.286 |
| Name states over suffix rows | 0.050 | 0.126 | 0.159 | 0.224 | 0.407 | 0.383 |

The ×8 change reaches 0.89 to 1.18 times the value of the name rows, and ×4 0.66 to 0.98 times. The random change is as large as ×8. The size of this value therefore says nothing about identity.

**Part of the attention output that comes from a token group**, as its length relative to the whole output, mean over steps 2 to 7. The parts are vectors, so their lengths do not add up to 1. The share of the attention weight is in brackets for block 8:

| Run | Group | Block 8 | 10 | 12 | 16 | 20 | 27 |
|---|---|---|---|---|---|---|---|
| Unchanged | Category | 0.14 (0.058) | 0.10 | 0.02 | 0.03 | 0.04 | 0.01 |
| Unchanged | Suffix | 0.12 (0.136) | 0.27 | 0.11 | 0.11 | 0.16 | 0.32 |
| Name rows added | Name | 0.17 (0.036) | 0.24 | 0.02 | 0.02 | 0.03 | 0.01 |
| Own tokens ×4 | Category | 0.13 (0.030) | 0.13 | 0.03 | 0.04 | 0.09 | 0.02 |
| Own tokens ×8 | Category | 0.11 (0.016) | 0.10 | 0.03 | 0.05 | 0.08 | 0.03 |
| Own tokens, random ×8 | Category | 0.04 (0.004) | 0.07 | 0.01 | 0.02 | 0.07 | 0.02 |
| Name states over suffix rows | Suffix rows, now with the name | 0.18 | 0.28 | 0.06 | 0.03 | 0.08 | 0.16 |

- The name rows give most of their output in blocks 8 and 10 and little from block 12 on. This agrees with the token test, where text rows after block 10 give 1 of 8. It is descriptive and does not show that later blocks do not need them.
- Attention weight and contribution differ. In block 8 the name rows get 4% of the weight, and their part has 17% of the length of the output.
- A larger change of the category tokens does not raise their weight. It falls from 0.058 to 0.016 at ×8.

## Natural range

The length of each written token is compared with the range of that token over the generic and the copied states ×1 of all plants, seeds and steps.

| Change | Mean length (unchanged about 2434) | Token states outside the range | Largest length against the upper limit |
|---|---|---|---|
| Own tokens ×4 | 2724 | 42% | 1.8 times |
| Own tokens ×8 | 3175 | 58% | 3.1 times |
| Own tokens, random ×8 | 3035 | 47% | 2.8 times |

Both strengths are possibly out of distribution. The third suffix token leaves its range the most. The good image quality shows that the model tolerates the change, and not that the state is natural.

## Interpretation

- **Strength is not the cause of the zeros for the copied direction**, at least up to eight times. The fixed reading for ×8 is that this direction holds no usable plant although it reaches the image. ×4 alone would leave strength open, because its effect on the image rows stays below that of the name rows.
- **The content matters more than the number of rows.** With the states of a name, four existing rows can transmit a plant. This shows capacity and controllability of these rows. It does not show that their generic states already hold a plant, because the states come from a name.
- **The suffix is a poor place for it.** Its part has up to a third of the length of the output of late blocks, and overwriting it costs quality. The added name rows keep good quality and stay the positive reference.
- **Nothing here selects a plant for a generic prompt**, and no adapter follows from it.

## Limits

- 8 images per arm are 4 plants with 2 seeds. One category, Turbo only, one labeler.
- Only one direction per plant was enlarged, together in category and suffix tokens. Optimized states were not tested.
- No arm removes the suffix states without writing a name.
- The random control exists at ×8 only.

## Next step

The added name rows serve as the positive reference. The next question is whether a generic prompt can bring out valid plants without supplied names. The [minimum test](../experiments/krea2-swaps.md#smallest-sufficient-name-intervention) of the name route has a fixed protocol and has not run. It is reopened when the mechanism that chooses a plant is established, or when token count, runtime cost or conditioning compatibility becomes a demonstrated bottleneck.
