# Krea 2 Turbo: the exact named image rows behind one block mostly do not set the kind

Evidence class: exploratory diagnosis with supplied names, 8 kinds, one diffusion seed per category. Arms, site rule and limits were fixed before the run ([protocol](../experiments/krea2-known-difference.md)). Labels were committed before the key was opened. 24 images, 333 s of GPU time with loading.

**Results:**

1. **All three arms fail by the fixed rule.** Block 7: 0 of 8 kinds. Block 10: 1 of 8. Fixed step-2 difference behind block 10: 1 of 8. The one hit is lantana both times. Complete named prompts give 8 of 8.
2. **For plants the steps are not the cause.** Late named *text* in the same steps 2 to 7 gives 4 of 4 at the same noise. The image rows behind one block give 0, 1 and 1 of 4.
3. **The earlier [PCA test](krea2-transformer-variation.md) acted at a place where even the exact named state sets no kind.** Its failure therefore says little about its directions.
4. **This counts against these two sites, this strength and these steps.** It does not show that changes of image rows cannot work.

![Sheet of all images](../../results/krea2-known-difference/sheet.jpg)

## What the arms prove

- Named and generic states come from the same current latent, timestep and model. The text rows stay generic. Only the image rows behind one block change.
- At full strength, generic + (named − generic) *is* the named state. **Arms a and b are transplants, a causal control. They are not a compact or reusable direction.** Arm c is one fixed tensor for one kind and one noise.
- Checks passed: own rows written back change nothing, text rows at the site stay equal, image rows at the site equal the named ones.
- Site of arm c: at step 2, a median of 14% of the named velocity change remains behind block 7. The rule asked for 50%, so arm c acts behind **block 10**. In step 2 it is the same as arm b.

## Images

All 8 named references are recognizable and no generic image shows its target. The absolute rate and the rate given a successful reference are therefore the same. Both label sets give the same verdicts. Where they differ, the second value is in brackets.

| | Generic | Named | Late named text (plants) | a: block 7 | b: block 10 | c: fixed, block 10 |
|---|---|---|---|---|---|---|
| **Target recognizable** | 0/8 | 8/8 | 4/4 | **0/8** | **1/8** | **1/8** |
| Only partly | 0 | 0 | 0 | 0 | 2 (papaya, sand dunes) | 0 |
| Plants only | 0/4 | 4/4 | 4/4 | 0/4 | 1/4 | 1/4 |
| Default object still present | 8 | 3 (1) | 4 | 8 | 8 | 8 |
| Hybrid | 0 | 1 | 1 | 0 | 2 (1) | 0 |
| Good quality | 8 | 6 (7) | 2 | 8 | 8 | 8 |

**Unrelated changes, against the generic image of the same noise:**

| Kept / partly / changed | Named | Late named text | a | b | c |
|---|---|---|---|---|---|
| Composition | 0 / 1 / 7 | 4 / 0 / 0 | 6 / 2 / 0 | 6 / 2 / 0 | 6 / 2 / 0 |
| Background | 1 / 1 / 6 | 4 / 0 / 0 | 7 / 1 / 0 | 6 / 2 / 0 | 7 / 1 / 0 |
| Style | 0 / 5 / 3 | 4 / 0 / 0 | 7 / 1 / 0 | 7 / 1 / 0 | 7 / 1 / 0 |
| Object count same / other | 4 / 4 | 1 / 3 | 8 / 0 | 7 / 1 | 7 / 1 |

- The two images with a partly changed composition are the landforms in each arm. All three arms preserve the scene because they change little of it.
- By eye, by a reader who knew the arms: b gives leaves in the manner of papaya or cacao, a rocky pool edge for the canyon, and other colors or badges on the hats.
- Late named text adds the plant beside the default plants. It does not replace them.

## Does the change persist?

Medians over the 8 kinds, steps 2 to 7.

| | a: block 7 | b: block 10 | c: fixed, block 10 |
|---|---|---|---|
| Velocity change, relative | .15 .10 .06 .04 .03 .02 | .24 .17 .11 .08 .06 .03 | .24 .16 .11 .08 .08 .06 |
| Part along the named velocity change | .14 .14 .20 .20 .22 .27 | .53 .74 .75 .81 .79 .72 | .53 .48 .43 .45 .44 .49 |
| Cosine to the named velocity change | .30 .35 .40 .44 .45 .51 | .74 .88 .88 .92 .90 .85 | .74 .62 .52 .49 .37 .25 |

The complete named text changes the velocity by 0.32 at step 2 and about 0.03 at step 7.

**Part of the current named change that remains behind later blocks, lowest and highest step median:**

| Behind block | a | b | c |
|---|---|---|---|
| 7 | 1 | – | – |
| 10 | .25–.35 | 1 | .48–1 |
| 13 | .29–.38 | .98–.99 | .48–.98 |
| 17 | .35–.46 | .94–.98 | .43–.94 |
| 21 | .33–.46 | .87–.95 | .43–.87 |
| 27 | .20–.33 | .67–.86 | .42–.67 |

- **Behind block 7, about two thirds of the change is gone by block 10.** Generic text is read there in place of named text. This fits the hypothesis that generic text restores the dominant kind.
- **Behind block 10, the change is not strongly reversed within a pass.** It stays at 87% or more up to block 21 and falls only near the end. Named text that would act directly in blocks 11 to 27 is missing here by design, so loss and missing supply are not separated.
- **Renewal in each step still does not suffice.** The change never becomes unnecessary: the named difference stays present in each step, although smaller. Whether the latent takes the kind over between steps was not isolated. The restoring hypothesis is supported from block 7 to 10, and open for block 10.
- The share of the velocity does not predict success. Cacao reaches .60 to .83 without a cacao, lantana .56 to .88 with a lantana.

**Both halves of the reading seem to be needed.** At the same seed, an [earlier test](krea2-place-tokens.md) gave named *text* rows only behind block 10. It also set only lantana. So the reading up to block 10 (arm b) and the reading after it each set 1 of 4, and the same one. The whole gives 4 of 4. This compares two experiments with different donors, on four plants. A threshold in total strength explains it as well as different contents.

## Geometry of the difference

Medians, step 2 to step 7.

| | Block 7 | Block 10 |
|---|---|---|
| Size against the states | 7.4% to 1.9% | 14% to 4.1% |
| Size against step 2 | 1 to .25 | 1 to .23 |
| Cosine to the previous step | .68 to .81 | .56 to .71 |
| Cosine to step 2 | .77 after one step, .23 at the end | .62 after one step, .12 at the end |
| Share of the spatial mean | .25 to .17 | .21 to .15 |
| Share in the strongest tenth of the positions | .38 to .40, highest .43 | .43 to .62, highest .65 |
| Effective rank of the varying part | 3.9 to 5.8 | 7.4 to 5.7, lowest 5.3 |

**The direction turns, and most of it varies over the image.** It is no constant shift of all positions. Behind block 10 it concentrates on fewer positions in later steps. Values of b and a come from their own paths, so a turn contains the changed latent as well.

### Did the PCA test act in these directions?

Share of the squared norm in the first directions of the generic states, step 2:

| Directions | 4 | 16 | 64 | 256 | 1024 | Agreement of covariances |
|---|---|---|---|---|---|---|
| **Named difference, block 7** | .11 | .45 | .59 | .73 | .83 | .14 |
| Change of the PCA test, block 7 | .12 | .33 | .94 | 1.0 | 1.0 | – |
| Named difference, block 10 | .23 | .26 | .29 | .59 | .76 | .32 |
| Random directions | .00 | .00 | .01 | .04 | .16 | .002 |

**In part.** Behind block 7, 59% of the real difference lies in the 64 directions that held 94% of the PCA change. That is far above random. The energy is distributed differently inside them (agreement .14), and 17% lies outside all 1024 directions. A shared space does not mean that a random draw in it meets a kind. The overlap also cannot explain the failure, because the exact difference fails there too.

## Interpretation

- **Image rows behind one block are not a sufficient lever here.** In the tests so far, kinds appear most often in the kept scene when the image rows read a changed *text* in steps 2 to 7. An [earlier transplant](krea2-place-late.md) of image rows behind block 14 gave 8 of 8, but its rows came from the path of the named run and moved the whole named picture.
- **That lever is fixed and simple.** The named text is one constant input in all steps. The transformer itself turns it into differences that change with step and position. A controller that follows the image state is therefore not shown to be necessary. The fixed *image* tensor fails because it cannot do this turn, or because the site is too weak. Arm b fails too, so this run does not separate the two.
- **Projection on directions shared between categories has no basis for image rows yet.** It was kept for the case that fixed differences transfer. They do not.
- **A learned controller stays unsupported.** Successful transfer would only have been a diagnosis. How a seed chooses a kind is unresolved.

## Recommendation

**Stop changes of image rows alone. Put the seeded choice into a few additional text rows, which all blocks read, and take its directions from the frozen image transformer.** No name, list or trained network supplies the choice.

Reasons: added rows are the tested place that sets kinds most often without replacing the scene ([name rows alone](krea2-place-tokens.md) reach the 5 of 8 of all text rows behind block 7, a stronger copied change of the prompt's own tokens [gives none](krea2-place-strength.md)). Earlier selectors for such rows had to *supply* kinds from their training and failed on unseen categories. The transformer's own response has not been tested as the source.

**Done: [result](krea2-response-directions.md). The scene and small plants change, the main kind does not.** The plan as proposed: extra rows start as copies of the category rows. For two categories, find the 8 directions of these rows that change the velocity most at step 2, by gradients through the frozen model. The semantic seed draws a mixture and keeps it fixed in steps 2 to 7.

| Part | Decides |
|---|---|
| Measure first: how much of known *name* rows lies in these directions, against random and against directions of highest variance | Whether the response of the model points to kinds at all |
| 8 images: four semantic seeds, two categories | Whether other valid kinds appear |
| 8 images: random directions with an equal velocity change | Whether the directions matter, or only the strength |

16 Turbo images, estimate 5 to 6 GPU minutes. Cost and memory of the gradients are not measured and must be timed first. No training.

| Outcome | Next |
|---|---|
| Other valid kinds, more than with random directions | The first choice without names. Then fresh categories |
| Other pictures of the same kind | Strong directions are color and view. The transformer's response is not a selector, and the choice must come from the encoder |
| No overlap with names, no kinds | Same, and further undirected search inside the transformer stops |

Main risk: the strongest directions can be appearance and not identity, as with the PCA test.

## Limits

- 8 kinds, one noise per category, one model. Four plants share one noise. No rate for other prompts follows.
- For hats and landforms no late-text control exists. Their failure can come from the steps.
- Raters are language models. The deciding rater knew the project background and, during the open pass, the target names, but not the arms of the images. The author wrote the second set after a summary of the first.
- References were drawn in batches, the new images singly.
- All measures are exploratory. Only the counts have fixed limits.

Files: [`results/krea2-known-difference/`](../../results/krea2-known-difference/) with labels, key, both scores, `measures.json`, `checks.json`, `timing.json`.
