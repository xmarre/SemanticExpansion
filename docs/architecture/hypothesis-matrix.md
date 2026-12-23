# Architectural hypothesis matrix

Which explanation of the coverage gap, and which place for a mechanism, the evidence supports so far. All results are for Krea 2 Turbo, mostly for `tropical plants`, with blind labels by one vision model and a scaled FP8 text encoder. They are exploratory. A status never means proof.

| Status | Meaning |
|---|---|
| Supported | A test that could have failed did not fail |
| Not shown | A test found no effect under its conditions. The hypothesis is not refuted in general |
| Open | No test yet, or the test could not decide |

## Where named identity can enter

| Hypothesis | Status | Evidence | Next observation that would change it |
|---|---|---|---|
| Name tokens before fusion are sufficient | Supported | Alocasia in 8 of 8 ([screen](../results/krea2-swap-screen.md)). Four plants with states from another context in 15 of 16 ([added tokens](../results/krea2-added-tokens.md)) | – |
| Suffix tokens alone are sufficient | Not shown | 0 of 8 | – |
| The existing category tokens can carry a plant | Not shown for copied states | 0 of 8 for two plants ([category screen](../results/krea2-category-screen.md)) | Optimized states in these tokens |
| One averaged token per name is sufficient | Not shown | 0 of 16 | – |
| Text rows after block 7 or 14 can set the plant in steps 0 and 1 | Open | [Place test](../experiments/krea2-swaps.md#place-where-and-when-the-plant-can-still-change) | Named states at these places |
| Image rows after block 14 carry the plant by step 1 | Open | The same test | The same |
| The plant can still change after step 1 | Open | The same test | The same |

## Where a mechanism without names could get its choice

| Hypothesis | Status | Evidence | Next observation that would change it |
|---|---|---|---|
| A linear or Gaussian space of plant names holds usable new points | Not shown | A missing listed plant in 0 of 16. Blends and unreal plants ([name space](../results/krea2-name-space.md)) | A nonlinear generator that keeps identity |
| Differences between seeds in the text rows hold a choice that is only too weak | Not shown for blocks 7 and 14, steps 0 and 1, gains 3 and 8 | 2 of 32 against 4 of 32 with a random push ([amplification](../results/krea2-amplify.md)). The place had no positive control | A positive place test, then a comparison of the named change with the natural deviation |
| Differences between seeds in the image rows hold a choice | Open | – | Image rows that predict or transfer identity |
| Removing the default plant frees other known plants | Not shown | 18 images lose the tall plant in the two plant arms, and none shows a new listed plant | – |
| A nonspecific disturbance explains the few new plants | Open, competing | Heliconia, croton and calathea also appear with random directions | An intervention that beats its matched random control |

## Consequence

No hypothesis in the second table is supported. Nothing here justifies an adapter or a parameter sweep.
