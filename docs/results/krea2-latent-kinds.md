# Krea 2 Turbo: the Monstera readout does not predict Monstera

Evidence class: exploratory and correlational. One category, 24 existing images, no new images. The primary value, the stop rules and the secondary analysis were fixed before the measurement ([protocol](../experiments/krea2-latent-kinds.md)).

**Result: stage 1 stops with `not detectable with these data`.** The component along the Monstera direction does not separate generic images that show Monstera from those that do not. The area under the curve is 0.35 (95% interval 0.13 to 0.60), where 0.5 is chance and at least about 0.71 was needed. All six control directions separate at least as well: five have a higher area and cacao has the same.

**Scope:** this ends the linear projection after blocks 8, 10 and 12 in steps 1 to 3. It is no evidence that information about subordinate kinds is missing elsewhere in the model, or here in another form.

## Setup

- Krea 2 Turbo, code at `494afba` ([PR 3](https://github.com/xmarre/SemanticExpansion/pull/3)). The 24 generic runs of the [gap check](krea2-gap-check.md), seeds 16 to 39, were replayed. All 24 image hashes are equal to the stored ones.
- Directions come from separate seeds 40 to 47: the change that a name causes on equal latents, minus the mean change of the other names.
- Labels: 14 images show Monstera, 9 do not, 1 is probable and left out.

## Primary value: after block 10, step 2, mean over positions

| Direction | Area | 95% interval | One-sided p | Standardized difference | Monstera minus this, area |
|---|---|---|---|---|---|
| **Monstera** | **0.35** | 0.13 to 0.60 | 0.89 | -0.45 | |
| Cacao | 0.35 | 0.14 to 0.60 | 0.89 | -0.51 | 0.00 (-0.18 to 0.18) |
| Papaya | 0.44 | 0.21 to 0.70 | 0.68 | -0.13 | -0.10 (-0.48 to 0.30) |
| Lantana | 0.60 | 0.33 to 0.86 | 0.22 | 0.61 | -0.25 (-0.70 to 0.24) |
| Tulip | 0.58 | 0.31 to 0.83 | 0.28 | 0.24 | -0.23 (-0.67 to 0.26) |
| Pine tree | 0.67 | 0.41 to 0.89 | 0.10 | 0.58 | -0.32 (-0.74 to 0.16) |
| Bicycle | 0.70 | 0.45 to 0.91 | 0.06 | 0.64 | -0.35 (-0.76 to 0.13) |

| Stop rule | Outcome |
|---|---|
| 1. Direction unstable (cosine between halves below 0.5) | Not met: the cosine is 0.96 |
| 2a. No separation, p of 0.05 or more | **Met**, p = 0.89 |
| 2b. A control separates at least as well | **Met**, all six |

- The direction itself is stable, so an unstable direction is not the reason for the failure. The stable direction describes what the *name* does.
- The interval excludes a strong separation in the expected direction. It does not exclude a weak one: the rank test alone finds an area below about 0.79 with less than 80% probability.
- The directions are not independent, because the mean of the others is subtracted from each. The bicycle has a cosine of -0.37 with Monstera, so its high area is partly the mirror of the low one. No meaning is given to it.

## Is the readout associated with the scene?

Yes, more than with the plant.

| Correlation over 24 images | Monstera component | Monstera shown |
|---|---|---|
| First axis of the scene distances | **0.61** | 0.07 |
| Brightness of the upper image | **-0.57** | -0.11 |
| Area of the tall default plant | -0.44 | 0.18 |
| Second axis of the scene distances | -0.03 | -0.56 |
| Area of Monstera | -0.07 | 0.87 |

- The tulip and bicycle directions follow the same first axis as strongly (-0.70 and -0.68). A general property of the picture, such as light, is a better description of these components than a kind.
- The scene does not hide a separation. Within equal marked scenes the area is 0.33 (60 pairs, p = 0.88), and within images with equal red foliage 0.30 (60 pairs, p = 0.93).
- These correlations are descriptive. Many were computed and none is corrected for that.

## Does it point to the visible plant?

Projection inside minus outside the marked Monstera leaves, centered over seeds, in standard units, for the 15 images with marked leaves. The last column takes the same places in images without Monstera.

| Direction | Inside minus outside | Standard error | Positive images | Same places, no Monstera |
|---|---|---|---|---|
| **Monstera** | 0.17 | 0.08 | 10 of 15 | -0.04 |
| Papaya | 0.24 | 0.07 | 12 of 15 | -0.11 |
| Pine tree | 0.06 | 0.06 | 8 of 15 | -0.04 |
| Bicycle | -0.12 | 0.08 | 5 of 15 | 0.04 |
| Cacao | -0.13 | 0.04 | 2 of 15 | 0.05 |
| Tulip | -0.23 | 0.08 | 3 of 15 | 0.14 |
| Lantana | -0.31 | 0.12 | 4 of 15 | 0.14 |

The Monstera direction is slightly higher at Monstera leaves, about two standard errors. **The papaya direction is higher there still**, so this is no specific sign of Monstera. Large, lobed leaves would explain both, but this was not tested. At the tall default plant the Monstera direction shows no difference (-0.01).

## Other blocks and steps

17 secondary values were read (three blocks, three steps, mean or highest 5% of positions). They do not decide.

- 16 of 17 have p above 0.15 for Monstera.
- **One exception:** after block 12 in step 3, highest 5% of positions, the area is 0.77 (p = 0.016) and Monstera is the best of the seven directions (next: lantana, 0.63). One value below 0.05 is about what 17 tries give by chance, although the values are not independent. The mean over positions at the same place gives 0.60 (p = 0.24).
- This is the latest place that was read, and there the plant may already be drawn. Even a real effect could then be the visible plant and not an early trace. It is a value found by searching, not a pass.

## Size of the natural variation

Spread of the component over seeds, divided by the change that the name causes:

| Missing plants | | Outside the category | |
|---|---|---|---|
| Cacao | 0.48 | Tulip | 0.74 |
| Papaya | 0.09 | Pine tree | 0.90 |
| Lantana | 0.77 | Bicycle | 1.02 |

Monstera has 0.31. The missing plants do not vary more than unrelated things, so this comparison gives no sign that they are weakly present. The divisor differs strongly between names, so the ratios are rough.

## What follows

| Statement | Status |
|---|---|
| This linear projection detects a plant that does appear, at the primary place | Not supported |
| Other kinds are weakly present in generic runs (explanation A) | Open. The instrument failed its calibration, so it cannot test this |
| Other kinds need added computation (B), or the default is a dominant mode of the distribution (C) | Open. Nothing here favors either |
| Stage 2 and stage 3 of the protocol | Not permitted by the rule. No causal test is proposed |

The missing plants must not be read with this instrument, because it does not work for the one plant where the answer is known.

## Data

`results/krea2-latent-kinds/`: components for all blocks and steps, labels, marked regions, the analysis, and the values at every position for the primary place. The position values of the other eight places are not in the repository because of their size, and no result here uses them.

```
python -m semantic_expansion.latent_kinds results/krea2-latent-kinds/components.turbo.json results/krea2-latent-kinds/monstera_labels.json --regions results/krea2-latent-kinds/regions.jsonl --positions results/krea2-latent-kinds/positions.block10-step2.npz --scenes results/krea2-scene-repetition --output analysis.json
```
