# With the category rows masked, more specific kinds appear and generic parts disappear

![Eight kinds: generic prompt, full text, category rows masked, bare name](../../results/krea2-mask-images/sheet.jpg)

**Fixed verdict: the separate category rows compete with the name.** With these rows masked, the intended kind is recognizable in 5 of 8 images, against 2 of 8 with the full text. Three kinds are gained and none is lost. This is exactly the fixed limit of three. A second rater gives the same counts and the same verdict.

**The clearest effect is on generic parts.** Of nine foreign parts in the full-text images, eight are gone and no new one appears. The bearskin loses the visor, red band and badge of the generic cap. The wrenches lose the screwdriver. The volumetric flask loses the side arm.

**The bare name is weaker than the masked text:** 3 of 8 (second rater 2), with the kepi lost. So the context that the name has read in the encoder is useful. The separate category rows behind the encoder do the harm.

[Protocol](../experiments/krea2-mask-images.md), fixed before the first image. 16 new Turbo images at seed 2111 beside 12 earlier ones, one attempt, 181 s of GPU time with loading (3.0 of 4 minutes). Labels were published before the key. No training. 25 reserved categories stay unread.

## Is the mask real?

Yes. All checks ran on the real model before the images.

| Check, eight kinds | Result |
|---|---|
| Attention modules that receive exactly the closed mask | 2 of 2 in the refiner, 28 of 28 in the transformer |
| Name rows against the full text, encoder output and projector | 0 |
| Closing rows against the full text, projector | 0 |
| **Leak test:** strong noise in the closed rows, first velocity | 0 |
| **Sham:** full text a second time, first velocity | 0 |
| Closed rows cut out of the sequence, against masking | 0.007 to 0.016 |
| Scale of rounding: unused rows cut out of the full text | 0.008 to 0.016 |
| **Zeros in open rows, against masking** | **0.24 to 0.73. Zeros are not a mask** |

Changes are lengths of the difference against the length of the full-text value.

| Change against the full text | Masked | Bare name |
|---|---|---|
| Open text rows | 4 to 7 fewer (11–15 → 7–8) | 8 or 9 in total |
| Sequence length and positions | unchanged | unchanged |
| Name rows behind the refiner | 0.014 to 0.039 | 0.09 to 0.25 |
| Closing rows behind the refiner | 0.013 to 0.027 | 0.04 to 0.08 |
| First velocity | 0.28 to 0.76 | 0.38 to 0.93 |

**Where the effect arises:** the refiner hardly changes the remaining rows. The velocity changes strongly. So most of the effect probably comes from the transformer, where image rows no longer read the category rows. This is an inference from sizes. A [later test](krea2-attenuation-images.md) shows that image rows carry only a part of the first change in several prompts. The refiner and the transformer were not masked separately.

## Result for each kind

First rater. Strict means: named without help, confirmed or probable, no hybrid.

| Kind | Full text | Category rows masked | Bare name | Reading |
|---|---|---|---|---|
| condenser | partly: coil turns into a scale | no: graduated funnel with a side loop | no: **fan-cooled machine part** | No gain from masking. The bare word has another meaning |
| volumetric flask | partly, with side arm | **yes, strict**, scales in place of one mark | yes, cone-shaped (second rater: partly) | Category rows do harm |
| lug wrench | no: open-end wrench on a screwdriver handle | **yes**, four-way cross, two arms wrongly threaded | no: open-end wrench | Category rows do harm, **and** the read context helps |
| monkey wrench | partly, screwdriver through the head | partly, toothed jaws that do not fit, **no screwdriver** | the same as masked | Competing tool gone, form still wrong |
| rola bola | no: painted ball | no: painted ball | no: soccer ball | Not explained by the category. Knowledge, wording or seed |
| juggling ball | partly, on a stick | **yes**, stitched ball, looks like a soccer ball | yes, worn painted ball | Stick gone. The kind is weakly marked, both raters doubt it |
| kepi | yes, strict | yes, strict, **plain, without braid and badge** | partly: soft cap, not military | Context is needed. Masking keeps the kind, loses ornament |
| bearskin | yes, with visor, band and badge | **yes, strict, correct form** | yes, strict, too round | Category rows do harm |

| Eight images | Generic | Full text | Masked | Bare |
|---|---:|---:|---:|---:|
| Recognizable kind | 0 | 2 | **5** | 3 |
| Second rater | 0 | 2 | **5** | 2 |
| Strict | 0 | 1 | **3** | 1 |
| Correct form of the kind | 0 | 1 | 2 | 0 |
| Partial transfer | 2 | 5 | 3 | 3 |
| Hybrid object | 2 | 3 | 1 | 2 |
| Competing second object | 0 | 2 | 0 | 0 |
| Foreign generic parts | 10 | 9 | **1** | 1 |
| Condition of the prompt broken | 0 | 0 | 0 | 2 |
| Scene of the generic image kept | – | 4 | 1 | 0 |
| Good quality | 8 | 7 | 8 | 8 |

*The one part that stays is the ball in place of the rola bola's board and roller.*

## How strong is this?

- **Kinds, not images, are the units.** Three gained and none lost gives p = 0.25 in a two-sided sign test. Foreign parts fall in all five kinds that can show a fall, p = 0.06. This is one seed. The result is a clear direction and no proof of a general effect.
- **What speaks for a specific effect:** exactly the generic parts disappear, in several categories, and quality does not fall. A random disturbance of the same size was not tested as a control.
- **What the *or* explains:** "a screwdriver or wrench" and "a juggling or balancing prop" ask for both words. Masking removes a real request there. The volumetric flask and the bearskin come from categories without *or* and show the same effect.
- **Remaining failures** (condenser, monkey wrench, rola bola) cannot be assigned. A conflict can remain in the name rows, the closing rows or later. For the condenser, the reader's image of an earlier test did show the kind.

## What this changes

1. **Appending a specific state is not enough for all kinds.** The generic part of the prompt must lose strength at the same time. This is the first direct evidence of a cause for the mixed images.
2. **The name state is better than the images suggested.** The same numbers give a better image when the competitor is closed.
3. **States that have read the category stay the right target.** Bare names lose the meaning (condenser) and the domain (kepi).
4. **Earlier image tests of selectors and readers had the category rows open.** Their identity counts may be too low for this reason. Whether masking changes these results is not known. The earlier verdicts stay.
5. **The failure lies in the balance of two rows that are both correct.** That can be tested without training.

## Architecture

| Candidate | State after this test |
|---|---|
| **1. Weaken only the expandable group of the prompt** by an attention weight, while all other rows stay | First choice. Its premise has support. No training is needed for the weakening itself |
| 2. Replace the group by the chosen state | The limit case of 1. Loses what the group also says, for example ornament and scene |
| 3. Residual on the group's rows | Second choice, if weakening loses explicit conditions |
| 4. Learned change in attention or activations | Only if 1 to 3 fail |

**Full removal of the category is a diagnosis only.** In a longer prompt it would delete count, color, relation or exclusion if the wrong rows are chosen. The masked kepi already lost its ornament. This needs three parts that do not exist yet: finding the expandable group without a list, keeping protected concepts open, and a strength that is chosen for the prompt.

**For a later ComfyUI integration** (requirements; the existing nodes were inspected [later](krea2-constraint-images.md#what-the-existing-comfyui-nodes-do)):

- The weight must act on attention. Scaling embeddings to zero is a different operation, see the table above.
- Semantic groups map well to this: one group is expandable, protected groups keep full weight.
- The mask must reach both the refiner and the transformer, in every sampling stage and resolution, together with the same chosen state. The number of the group's rows changes with the prompt, so cached masks need the prompt as part of their key.
- A schedule over the steps is an open option: the generic group could stay open for the late steps to keep ornament and scene.

**Matching the velocity as a training goal stays a candidate, with a caution.** Full text and stored states differ by 10 to 31% in the first velocity and give similar identities. Masking changes it by 28 to 76% and improves the identity. So distance to the *full-text* velocity is no measure of quality: a perfect copy would also copy the mixing. If this goal is used, the target should be the velocity of the path that shows the right kind.

## Kinds of prompts for later tests

The four categories stay in all results. Their type is now stated.

| Type | Example | Tests |
|---|---|---|
| Simple superordinate | a military hat; a piece of laboratory glassware | Expansion itself |
| Attribute-constrained | a red military hat | Expansion inside a condition |
| Contextual | plants on a windowsill in winter | Fitting the choice to a scene |
| Compositional | two hats beside a lamp | Count, relation and other objects |
| Explicit disjunction | **a screwdriver or wrench; a juggling or balancing prop** | Handling of alternatives, a stress test |
| Fully specified | a black bearskin of a guard | Nothing may change |

Results should be reported for each type. Choose prompts by a rule that is fixed before images, not by how well a method does on them.

## Smallest decisive next experiment

**Done: [result](krea2-constraint-images.md).** The proposal was: does the gain hold for new kinds, and do explicit conditions survive if only the category phrase is masked?

- Eight prompts with one or two explicit conditions, for example `two food containers on a blue wooden table, sardine tin`. Four **simple superordinate** categories of an earlier test (column, coral, dancewear, food container), two names each, chosen by hash. New image seed 2112.
- **Eight images from the full text, eight with only the category phrase masked.** Count, color and relation stay open.
- About 2.5 to 3 GPU minutes, limit 4. No training, no download. The encoder reads eight new texts.

| Outcome | Next |
|---|---|
| Identity gains, conditions kept | Build the weakening of one group with a strength, then combine it with the states of the reader |
| Identity gains, conditions lost | A mask is too coarse. Test partial weight or a residual |
| No identity gain | The effect belongs to these eight kinds, the seed or the *or* prompts. Do not build on it |

This is more useful now than a test with several strengths, because a strength curve for an effect of one seed would be measured on weak ground.

## Limits

- One image for each kind and condition, one seed, four categories, two of them disjunctions.
- The names are given. No runtime method is shown here.
- Raters are language models. The first one rated in passes by three fresh readers without key, repository or earlier results. The author's second set was written by someone who knows the 12 earlier images, so it is not blind to which images are new.
- The foreign parts were fixed before the images, but after the full-text images were known. They describe parts that were seen there, so a fall by chance is possible.

## Reproduce

`python -m semantic_expansion.slots.mask_images run`, `pack`, `score --rater a` (decides) and `--rater b`. Data: [`results/krea2-mask-images/`](../../results/krea2-mask-images/). `paths.json` holds the checks.
