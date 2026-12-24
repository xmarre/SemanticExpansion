# Architectural hypothesis matrix

Which explanation of the coverage gap, and which place for a mechanism, the evidence supports so far. All results are for Krea 2 Turbo, mostly for `tropical plants`, with blind labels by one vision model and a scaled FP8 text encoder. They are exploratory. Counts are confirmed plants unless noted. A status never means proof.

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
| Text in steps 0 and 1 sets the plant | Not shown | 1 of 8 with complete named text. These steps change the scene instead ([place test](../results/krea2-place.md)) | – |
| Text in steps 2 to 7 can still set the plant | Supported | 7 of 8, and the plain scene mostly stays | Other categories, Raw |
| The position of the steps matters, and not only their number | Open for identity | 2 of 8 in steps 2 to 3 against 1 of 8 in steps 0 to 1, or 4 against 1 with probable plants ([late steps](../results/krea2-place-late.md)) | More plants and seeds |
| Text rows after block 3 can set the plant | Supported | 6 of 8 in steps 2 to 7, in the plain scene ([token test](../results/krea2-place-tokens.md)) | More plants and seeds |
| Text rows after block 7 can set the plant | Partial | 5 of 8 in steps 2 to 7 | More plants and seeds |
| Added name rows after block 7 are enough for this effect | Supported at this size | 5 of 8, the same pairs as all rows | – |
| Name states after block 7 are portable between contexts and images | Supported at this size | 4 and 5 of 8 with states read after `a quiet library`, against 5 of 8, without library content. The kind of orchid changes ([context test](../results/krea2-place-context.md)) | More contexts, plants and categories |
| Existing rows can transmit a plant without added rows, when they hold name states | Partial | 4 of 8 over 4 or 5 suffix rows, with reduced or bad quality. The states come from names ([strength test](../results/krea2-place-strength.md)) | Name states over the category rows with good quality (protocol fixed, not run: [minimum test](../experiments/krea2-swaps.md#smallest-sufficient-name-intervention)) |
| Text rows after block 10 can set the plant | Not shown | 1 of 8 in steps 2 to 7 | A donor that reads the image of the recipient |
| Text rows after block 14 can set the plant | Not shown | 0 of 8 in steps 2 to 7 | – |
| Image rows after block 14 can set the plant | Supported, but not separated from the picture | 8 of 8 in steps 2 to 7, with the scene of the donor | A change of image rows that keeps the plain scene |
| The generic prompt's own tokens can carry a plant inside the model | Not shown for copied states | 0 of 8 after block 3 and 0 of 8 after block 7. Also 0 of 8 after block 7 with a donor on the image of the recipient, so that mismatch is not the cause. A change of four or eight times also gives 0 of 8, and at eight times it moves the image rows about as much as working name rows ([strength test](../results/krea2-place-strength.md)) | Other directions in these tokens, such as optimized states |
| Image rows take the name from the text mainly in blocks 8 to 11 | Open | The part of the attention output from name rows has 17% and 24% of the length of the whole output in blocks 8 and 10, and 2% in block 12 (descriptive). Text rows after block 10 give 1 of 8 | Name rows that are closed after block 11 |

## Where a mechanism without names could get its choice

| Hypothesis | Status | Evidence | Next observation that would change it |
|---|---|---|---|
| A linear or Gaussian space of plant names holds usable new points | Not shown | A missing listed plant in 0 of 16. Blends and unreal plants ([name space](../results/krea2-name-space.md)) | A nonlinear generator that keeps identity |
| Differences between seeds in the text rows hold a choice that is only too weak | Not shown for blocks 7 and 14, steps 0 and 1. Weaker for later steps | 2 of 32 against 4 of 32 with a random push. With probable plants, 7 of 32 in both forms for kinds that unchanged images do not show ([amplification](../results/krea2-amplify.md)). In later steps, natural differences overlap with an unrelated object as much as with plant names (descriptive) | Amplification after block 7 in steps 2 to 7 that beats a random push |
| Differences between seeds in the image rows hold a choice | Open | One linear readout of the image rows failed its calibration on Monstera (see below) | Image rows that predict or transfer identity |
| Closing the generic text in steps 2 to 7 frees other known plants | Open, low diagnostic value | Not run. It also removes the conditioning that sets the botanical identity, so neither a failure nor the loss of the default plant would show whether other concepts are present. It is an exploratory diagnostic, and not the last source without names inside the image model | – |
| Removing the default plant frees other known plants | Not shown | 18 images lose the tall plant in the two plant arms, and none shows a new listed plant | – |
| A varied composition in the first steps lets the generic text choose more kinds | Not shown for scene texts | Scene texts without plants in steps 0 to 1 give a new listed plant in 0 of 16 images, a weak random control in 5 of 16. The generic text in steps 2 to 7 still brings the default plant into 14 of 16 scenes (`docs/results/krea2-early-composition.md` in #4). Other interventions in these steps stay open | Another intervention in steps 0 to 1 that beats its matched control |
| A nonspecific disturbance explains the few new plants | Open, competing | Heliconia, croton and calathea also appear with random directions | An intervention that beats its matched random control |

### Why the generic prompt shows few kinds

The generic text stays in place for tests of these explanations. They can hold together, and no run separates them so far.

| Explanation | Status | What would support it | What does not support it |
|---|---|---|---|
| Other kinds are already present, but weak, in a generic trajectory | Open. One readout failed its calibration, so it could not test this | A change of a kind's own natural component decides whether it appears, more in seeds where that component is high, and more than matched controls | Similar embeddings, a linear probe alone, or a direction from named runs that works at equal strength in every seed. The last one supplies the identity |
| Other kinds need more semantic computation or conditioning | Open | Name rows supply them (shown). A route without a name that adds a computation would have to supply them as well | Failure of the first explanation alone |
| The generic text selects a dominant mode of the learned conditional distribution | Open | The same few kinds over seeds, scenes and disturbances (observed). It is a statement about the distribution over seeds, so it does not exclude the first explanation | The default plant in later steps alone. That shows where the text can act, and not where a kind is selected |

**First measurement for the first explanation** (`docs/results/krea2-latent-kinds.md` in #4): the change that a name gives to the image rows, averaged over positions, was used as a direction and read in 24 known generic runs. Monstera, the only listed plant that varies there, served as calibration. After block 10 in step 2 its component does not separate the 14 images with Monstera from the 9 without it (area under the curve 0.35, interval 0.13 to 0.60), although the direction is stable over seeds (cosine 0.96). The component follows the scene more than the plant. This ends only this linear readout after blocks 8, 10 and 12 in steps 1 to 3. It says nothing about whether other kinds are present elsewhere or in another form. No causal test follows from it.

## Consequence

No hypothesis in the second table is supported. Nothing here justifies an adapter or a parameter sweep.
