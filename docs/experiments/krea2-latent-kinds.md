# Are other plants already weakly present in a generic run?

Status: stage 1 was run without new images and stopped by its rule: [not detectable with these data](../results/krea2-latent-kinds.md). The later stages are not permitted by that result. The text below is the protocol as fixed before the measurement.

**Result of the analysis: no inexpensive experiment separates the three explanations below.** A narrow form of the first one can be tested in stages. Its first stage needs no new image and can only stop the line or permit the next stage.

`tropical plants` stays in the text of every step and every arm.

**Later reassessment:** the three explanations are kept below as they were. They mix several questions, and none of them has to be decided before a mechanism is built. See the [model of semantic selection](../architecture/semantic-selection-model.md).

## Three explanations

| | Explanation | It is a statement about |
|---|---|---|
| A | Other kinds are already represented in the generic trajectory, but weakly | The state inside one run |
| B | Other kinds need additional semantic computation or conditioning | What has to be added to a run |
| C | Generic text selects one dominant mode, because of the learned conditional distribution | The distribution over seeds |

### What each one predicts alone

| | Prediction that the others do not make | What does not count as evidence |
|---|---|---|
| A | A change that adds no identity, only enlarges what a seed already holds, brings out a kind, and the seed's own state predicts which one | A kind that appears after a push along its direction. Any seed gives that with enough push |
| B | Only a change that adds identity works, equally for all seeds, however sensitive the method is | A failure of A. This is absence of evidence |
| C | More seeds without a change show other kinds only at the low rate of the distribution, and a model with another distribution shows another dominant kind | The repeated plant itself, which A and B allow as well |

### Which pairs can be separated

| Pair | Separable? |
|---|---|
| A and B | Only in one direction. A success of A is positive evidence. A failure supports B only as far as the method is known to detect weak kinds |
| A and C | No, they are compatible. A dominant mode can exist while other kinds are weakly present |
| B and C | No, they are compatible. C describes the result, B what a change needs |
| C in the base model, or introduced between Raw and Turbo | Yes, with Raw. Post-training and distillation stay mixed |

Existing evidence on C, 8 seeds each, not a new test: the tall default plant is in 8 of 8 Turbo images and in 2 of 8 Raw images. So this *default* is much stronger in Turbo. The two differ in post-training, distillation, steps, guidance and schedule, so no single cause is shown. Raw shows no more of the missing plants, so nothing here suggests that the *absence* of the others was introduced after Raw. 24 Raw images for a firmer statement cost about 31 minutes, and they would not say whether A or B holds.

## Why the obvious dose test does not decide

The idea: find a direction for each plant from paired generic and named runs, measure how strongly each seed holds it, and test if seeds with more of it need a smaller push.

1. **Arithmetic looks like meaning.** A seed that has a larger component by chance needs a smaller push to reach the same total. A and pure noise predict the same result. A comparison with a wrong plant does not remove this, because its component follows the same arithmetic.
2. **The informative quantity is relative.** The natural component has to be compared with the push that the plant needs, and with the same ratio for kinds that do not belong to the category, such as a tulip or a bicycle.
3. **Named runs change the scene.** This can be solved: run generic and named text on the same latents, so that the image rows differ only by the text, and subtract the mean over several names.
4. **Presence can be constant.** If every seed holds the same weak trace of a plant, a comparison between seeds finds nothing.
5. **A direction may not exist.** Image rows are tied to positions. One direction for all seeds and places is an assumption.
6. **Directions from names are a diagnostic tool.** They supply an identity and are never a mechanism.

## What can be tested: a narrow form of A

> Does the component of a kind that a seed already holds decide whether the kind appears?

Only Monstera can calibrate this. In the 24 generic images of the [gap check](../results/krea2-gap-check.md) it is confirmed in 14, probable in 1 and not shown in 9. The missing plants never appear, so they offer nothing to compare with.

| Stage | Content | Images | Time | A failure means |
|---|---|---|---|---|
| 1. Measure | Replay the 24 generic runs and check that the images are identical. On the same latents, read the image rows after blocks 8, 10 and 12 in steps 1 to 3 with generic and with named text | 0 new | About 10 minutes | The measure does not detect even a plant that does appear. Stop. Says nothing about A |
| 2. Cause | Remove the Monstera component in 8 seeds that show it and enlarge it in 8 that do not, each against a control of equal size | 32 | About 8 minutes | The component does not decide whether Monstera appears. Weak, because later blocks can restore it |
| 3. Missing plants | Enlarge each seed's own components in the space of the missing plants, without choosing a plant, against non-members and a random space of equal size | 64 to 80 | About 12 to 15 minutes | No support for A at this place |

**Cost of the full path: about 100 to 110 images, 30 to 35 minutes of GPU time and two rounds of blind labels.** These are estimates. Even a full success supports only A, for one category, one place and Turbo. It leaves C open.

### Stage 1, rules

Fixed here, before any measurement:

- **Kinds:** Monstera (calibration), cacao, papaya and lantana (missing, and their added names work after block 7), tulip and pine tree (plants outside the category), bicycle (object). Changed before any measurement: the first version had saguaro, which is on a held-out list and must not enter the mean that is subtracted from the directions.
- **Separate seeds:** directions come from seeds 40 to 47, without images. The 24 seeds 16 to 39 are only measured.
- **Replay:** the same batches as the gap check (4 images, from seed 16) and the same environment. If the images do not match the stored hashes, nothing is measured.
- **Direction:** for each kind, block and step, the change of the image rows by the name on equal latents, averaged over all image positions and the 8 direction seeds, minus the mean of the same value over the other names.
- **Component of a seed:** the image rows of the generic run, averaged over all positions and centered over the 24 seeds, projected on the direction at length 1. No named pass is needed for these seeds. A plant that fills a small part of the picture is diluted by this average, so the mean of the highest 5% of positions is a secondary value.
- **Primary value:** after block 10 in step 2. Everything else is secondary and does not decide.
- **Stop 1:** the direction of Monstera differs between two halves of the direction seeds (cosine below 0.5).
- **Stop 2:** the Monstera component does not separate the 14 images from the 9 better than chance (one-sided rank test, p < 0.05), or one of the six other directions separates them at least as well **in the same direction**. The opposite direction does not count, because subtracting the mean over the other names puts a negative share of Monstera into each of them. The probable image is left out.
- **Power:** 14 against 9 needs an area under the curve of about 0.71 for p < 0.05, and more to beat the best of six directions. A real but moderate signal will often fail. A stop means `not detectable with these data`.
- **Beside it, without a decision:** the spread of the component over seeds divided by the change that the name causes, for each missing plant against the three non-members.
- **A pass is a correlation.** It permits stage 2 and supports no explanation. Overlap or a probe is never evidence of its own.

### Stage 1, secondary analysis

Fixed before the first measurement. Nothing here changes the primary value or the stop rules.

- **Effect sizes:** area under the curve and standardized difference for Monstera and each of the six other directions, with bootstrap intervals over images. The difference to each control and to the best control has its own interval, and the best one is chosen again in every draw. Values are listed for each seed.
- **What could be missed:** with 14 against 9 images, an area below about 0.79 is found with less than 80% probability by the rank test alone. The comparison with the best control needs more.
- **Scene:** correlation of the component with the brightness of the upper image, the first two axes of the scene distances, the area of Monstera and the area of the tall default plant. The separation is repeated within images of the same marked scene (wall, forest, open sky), with labels shuffled inside each scene. If few pairs remain, the result says so. The marked scenes give 9 images with Monstera against 6 without in forests, 2 against 3 at walls, and 3 against 0 under open sky.
- **Other plants:** the separation is repeated within images with and without red foliage.
- **Position:** Monstera and the tall default plant are marked in the images without knowledge of any model value. The projection at each position, centered over seeds, is compared inside and outside the marked region, for Monstera and for each control direction at the same places. The same region in images without Monstera shows what the place alone gives. The region of the tall plant shows if the direction follows leaves in general. Leaves that are uncertain and places shared by both plants belong to neither side. Nearly all Monstera leaves stand in the lower half, so the comparison with equal places in images without Monstera decides how to read the difference.

| Pattern | Reading |
|---|---|
| Separation stays within equal scenes, and the projection is higher in the Monstera region than for the controls | Fits a readout of the plant. Still a correlation |
| Separation disappears within equal scenes | The readout may follow the scene |
| Separation without a difference between places | The readout does not point to the visible plant |

**A failure ends this linear projection at blocks 8, 10 and 12 in steps 1 to 3.** It is no evidence that information about kinds is missing elsewhere in the model. **A pass permits only a proposal** for the smallest independently controlled causal test, and neither the later stages nor an adapter.

### Later stages

Stage 2 and stage 3 each need their own approval and a protocol that is fixed after the stage before. The seeds for removing and enlarging are chosen from stage 1 before an image exists. The missing plants of stage 3 influence its space, so other missing plants have to be held out to test transfer.

## Alternatives that were considered

| Alternative | Why it is not proposed |
|---|---|
| Hand over from named to generic text at a later step | Tests if a started plant survives. Partly known: named text in steps 2 to 3 only gives 2 of 8. It says nothing about A |
| Enlarge differences between seeds in the text rows after block 7, steps 2 to 7 | Adds no identity, so a success would support A directly. The differences overlap with an unrelated object as much as with plants, so a failure is likely and hard to read |
| Look at the predicted image of each step for passing kinds | Cheap, but blurred predictions cannot be labeled reliably, and it is no causal test |
| [Remove the category in later steps](krea2-late-reading.md) | Removes the botanical text as well, so a failure is hard to read |

## Recommendation

Before the measurement: do not start another image campaign for this question, and run stage 1 alone as the cheapest step that can end the line.

After it: stage 1 failed its calibration, so this line of linear projection ends here.
