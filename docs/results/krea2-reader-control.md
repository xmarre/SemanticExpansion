# The reader keeps exact kinds, and the flow pictures do not follow their nearest trained kind

**The reader passes its control: 5 of 6 usable exact kinds stay the same specific kind. A match between the flow pictures and the trained kind nearest to their state is not shown: 9 of 24, 11.3 expected by chance.** A wrong kind in the flow arm therefore has its most likely source before the reader.

**Status: exploratory, one run, 18 images, 2.5 of 5 GPU minutes with loading.** Protocol, fixed before the first image: [krea2-reader-control.md](../experiments/krea2-reader-control.md). Data: [`results/krea2-reader-control`](../../results/krea2-reader-control).

![Exact kinds, the same kinds through the reader, the nearest trained kinds and the flow codes under one image seed](../../results/krea2-reader-control/sheet.jpg)

*The name above a flow picture is the nearest kind of its state after the reader, not a label of the picture.*

## Reader

| Exact kind | Same specific kind as its exact picture | Nearest kind of the state after the reader (ratio) |
|---|---|---|
| corn snake | yes | corn snake (0.44) |
| milk snake | yes | milk snake (0.42) |
| muppet | yes | muppet (0.36) |
| bunraku doll | yes | bunraku doll (0.71) |
| bumblebee box | yes | bumblebee box (0.63) |
| hay loader | partly | hay loader (0.43) |
| *grain truck* (exact picture does not show it) | partly | grain truck (0.40) |
| *flow hive* (exact picture does not show it) | no | flow hive (0.56) |

- **Verdict by the fixed rule: the reader keeps exact kinds.** 5 of 6, 5 needed.
- All eight states keep their own name as the nearest kind. The names were never trained.
- The flow hive appears as a clear box hive through the reader, while its exact state gives an invented bird house. One pair of pictures shows no general advantage.
- **This does not cover unclear codes.** The 12 flow codes are not farther from the trained codes than new names usually are: cosine distance 0.29 to 0.64, against 0.24 to 0.65 for the middle 90% of new names. But they lie between kinds, which this distance does not see. Over all saved flow codes, the median is 0.62, close to the upper end of this range.

## Nearest trained kind

| Kind that lies nearest | Pictures assigned to it | Expected | p, one-sided |
|---|---:|---:|---:|
| After the reader (fixed) | **9 of 24** | 11.3 | 0.85 |
| Before the reader (descriptive, 7 of 12 codes have a neighbor picture) | 5 of 24 | 6.0 | 0.63 |
| After the reader, graded similarity (exploratory) | 26 points | 26.3 | 0.51 |

- **Verdict by the fixed rule: not shown.** This does not refute a relation. There are 12 codes with two or three candidates each, and neighbors of one category look alike.
- The two spaces name the same nearest kind for 5 of the 12 codes. Over all saved flow answers it is 44% (near) and 47% (far). The nearest kind after the reader is no reliable name for what the flow selected.
- The earlier impression that single pictures fit their neighbor ([hypothesis](krea2-flow-images.md#do-the-state-measures-forecast-the-picture)) came from looking with the key. The blind assignment does not support it.

## Associated concepts instead of kinds

Blind reading of the main thing in the 24 flow pictures: valid kind 13, category only 3, sibling or related object 3, occupant 4, attachment 1.

| Category | What the flow pictures add | Generic pictures |
|---|---|---|
| a tractor or field vehicle | A field implement in **6 of 6** | 0 of 5 |
| a bee dwelling | Bees or wasps dominate in 6 of 6 | The same in 5 of 5 |
| a puppet | A second doll in 2 of 6 (one code) | 0 of 5 |
| a harmless snake | A lizard foot in 1 of 6 | None |

- **The flow moves to a related region, not to one trained kind.** For tractors this is clear. For bees, the generic prompt has the same fault, so it is no effect of the flow.
- This was found after the fact in four categories. The [reading of 100 unseen categories](../architecture/relation-supervision.md) gives the frequencies before the reader: 24% valid kinds, 45% siblings from other categories, 15% associations (component, accessory, occupant, attribute), 8% contradictions, 8% unrelated.
- A second reading of 80 categories, made without knowledge of the first one, agrees in the order: 28% valid, 51% siblings or related objects (contradictions included), 8% associations, 14% unrelated. The reader knew the hypothesis ([data](../../results/krea2-reader-control/relations.jsonl)).

## A wrong kind can still give a valid picture

The ten neighbor states name kinds that do **not** belong to the category. Yet 5 of 10 pictures show a valid specific kind by the same counting rule: three tractors with an implement, a ventriloquist dummy that holds a porcelain doll, and a nest hole. The prompt still shapes the picture, and the placed state often adds to it.

**Consequence for the [earlier images](krea2-flow-images.md):** 14 of 24 valid flow pictures are not evidence of 14 valid choices. The two rates come from different raters and cannot be compared exactly. Later tests of a selector need this control: valid pictures from states of deliberately wrong related kinds.

## Agreement for the same code, in separate parts

The fixed verdict of the earlier test stays: the same code repeats its valid kind in 6 of 12 cases, p = 0.012. The statistic joins repeated validity and repeated identity. Separate readings, all exploratory, with the same shuffling:

| What repeats under two image seeds | Codes | Expected | p, one-sided |
|---|---:|---:|---:|
| Coarse look | 11 of 12 | 5.7 | 0.006 |
| Valid or not valid | 12 of 12 | 6.7 | 0.012 |
| Same valid kind (fixed statistic) | 6 of 12 | 3.0 | 0.012 |
| – category fully right | 4 of 12 | 1.7 | 0.037 |
| – without the puppets | 4 of 9 | 2.3 | 0.074 |
| – confirmed kinds only | 1 of 12 | 0.3 | 0.33 |
| Same kind, only codes that are valid under both seeds | 6 of 7 | 5.0 | 0.50 |

- **Shown:** the code fixes the coarse look and whether the output is valid.
- **Not shown:** that the code fixes *which* valid kind appears. The last row has 7 codes, and it selects them by an observed result, so it can miss an effect.
- **Choice between several valid kinds:** two different kinds, each repeated, appear in one category only (marionette and felt mouth puppet).
- **Diversity against the generic prompt:** more distinct kinds in one category of four, as before.

## Which bottleneck remains?

| Candidate | Evidence | Reading |
|---|---|---|
| Reader fidelity | 5 of 6 exact kinds kept | Not the main limit for exact codes. Open for unclear codes |
| **Generalization beyond the training lists** | 76% of the nearest kinds are not valid. The flow has the same profile as a copy of a near training list. Training knows bees only as species and tractors only near farm machines | **Strongest** |
| Association instead of subordination | 15% of all answers, 22% of the related wrong ones | A consequence of the first, not a separate cause |
| Identity commitment | Codes lie between kinds, also in trained categories | Second, unsolved. Images do not settle it |
| Diffusion | The coarse look repeats | Not the limit |

**Not separated:** whether the frozen encoder's expectation holds the relation between prompt and kind and the flow loses it, or whether the expectation holds only the topic.

## Recommended next experiment

**Done: [result](krea2-relation-test.md).** The encoder's own output holds part of the relation, and the linear map to the code space loses it. The proposal was:

**One test on stored states, CPU only, at most 10 minutes. No GPU, images, training or new text.** Design and outcomes: [relation-supervision.md](../architecture/relation-supervision.md#what-to-do-next). Inside each of 100 unseen categories, a closed-form map from the expectation ranks valid kinds against siblings, contradictions and associated things.

| Result | Next |
|---|---|
| Valid kinds rank above related wrong ones | The relation is there. Change the selector and its objective |
| Contrast fitted on training categories improves unseen ones | Negatives from the present text are worth a training |
| Only associations are separated, or nothing is | New training text with one topic in several relations, or another wording of the prompt place |

## Limits

- **The rater was only partly blind.** It is a separate language model that worked without key and without the origin of any picture. Its start context held background on the experiment: the hypothesis, names of kinds and earlier scores. It reported this itself (`context` in `blind_answers.json`).
- One image for each new state, one image seed, four categories that informed the design.
- Tractor implements and snakes are hard to tell apart by eye.
- Neighbor states were read after other prompts, for example *a farm machine*. Read again, they differ by 0.4 to 0.8% from the stored states.

## Reproduce

```
python -m semantic_expansion.slots.reader_images score --answers results/krea2-reader-control
python -m semantic_expansion.slots.agreement results/krea2-flow-images
```

- Blind answers were published in `f6ac62c`, the key in `4bd647d`. The hash of the key was published with the images. `blind_task.md` holds the instruction of the rater.
- 151.6 s with loading, 56.4 GB peak allocation. The graded reading uses the `scores` of the rater with the same null distribution.
