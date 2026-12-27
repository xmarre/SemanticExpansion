# Protocol: do the separate category words mix generic parts into a specific kind?

**Status: done, [result](../results/krea2-mask-images.md). Fixed before the first image.** Plan: [`mask-images.json`](../../experiments/mask-images.json). Code: `semantic_expansion/slots/mask_images.py`. One run, 16 Turbo images, at most 4 GPU minutes with loading (the runner stops at 3.7). No training. 25 reserved categories stay unread. The supplied names are an oracle control and no part of a runtime method. Complete removal of the category is a diagnosis only.

## Question

The full text `<prompt>, <name>` showed a recognizable kind in 2 of 8 images, often mixed with parts of the generic image ([result](../results/krea2-control-images.md)). **Do the separate rows of the category cause this?**

## Conditions, same eight kinds, image seed 2111, same settings

| | Full text (`named`, images exist) | Category masked (`masked`) | Bare name (`bare`) |
|---|---|---|---|
| Text that is encoded | `<prompt>, <name>` | the same | `a <name>` |
| Prompt and comma rows | open | **closed behind the encoder** | do not exist |
| Name rows at the projector | have read the category | the same numbers | have not read it |
| Closing rows at the projector | have read category and name | the same numbers | have read the name only |

The mask is the key mask that the model uses for padding. Closed rows are no key for any other row. Their own values are still computed, but no open row and no image row reads them.

## Where text rows are read

| Consumer | Mixes rows? | Effect of the mask |
|---|---|---|
| Text encoder | yes, only forward | none, on purpose: the text is encoded as a whole |
| 2 layerwise blocks and projector of the text fusion | no, each token alone | none needed |
| 2 refiner blocks | yes | closed rows are no keys |
| `txt_in` | no | none needed |
| All transformer blocks | yes, text and image rows | closed rows are no keys |
| Output layer | image rows only | none needed |
| Time modulation, rotary positions | no text content. All text rows have position 0 | none, so nothing shifts |

## Checks before the images (`paths.json`)

1. Every attention module of the refiner and the transformer receives exactly the closed mask.
2. Name rows are identical to the full text at the encoder output and behind the projector.
3. **Leak test:** noise ten times as large in the closed rows changes the first velocity by nothing.
4. **Sham:** the full text a second time gives the same first velocity.
5. **Row removal:** the closed rows are cut out of the sequence. Compared with it: the same number of unused rows cut out of the full text, as a scale of rounding.
6. **Zeros are not a mask:** open rows with zeros are compared with closed rows.

The run stops before the images if 1, 2, 3 or 4 fails. 5 and 6 are only reported. Recorded for each kind: open rows, sequence length, name rows and closing rows behind projector and refiner, first velocity.

## Labels

28 images are shuffled and renamed: 16 new ones, the eight full-text images and the four generic images. The full-text images are labeled again, so all conditions have the same raters. The labels are committed before the key is opened.

| Pass | Question |
|---|---|
| 1 | Each image alone: description, identity, level, valid, hybrid, invented, competing object, broken condition, form, quality. The rater knows neither names nor hypotheses |
| 2 | Both names of the category: `recognizable`, `morphology`, `partial`, as before |
| 3 | A list of parts for each category, `present`, `partly` or `absent`, without knowing why |
| 4 | Beside the generic image: persisting object features and scene |

Pass 3 asks for every image of a category: glassware: side arm, flask body. Tools: screwdriver handle, separate screwdriver or blade. Props: ball, stick or stand. Hats: visor, red band, front badge.

**Foreign parts**, fixed now: parts of this list that the intended kind does not have. Condenser: flask body. Volumetric flask: side arm. Both wrenches: screwdriver handle, screwdriver. Rola bola: ball, stick. Juggling ball: stick. Bearskin: visor, red band, front badge. Kepi: none, it is the control for harm.

An independent language model labels from the files alone, and **its labels decide**. The author writes a second set.

## Reading, fixed

A condition **helps** if at least three kinds become recognizable (`yes`) that the full text does not show, and at most one is lost.

1. Masking helps: the separate category rows compete with the name.
2. Only the bare name helps: the category context limits the kinds, but this is not shown for its separate rows.
3. Neither helps: removing the category is not shown to help.

**Second value:** foreign parts that are present in the full text and gone in the other condition, and new ones. This can show less mixing even if the verdict is 3. It is reported and does not change the verdict. Strict identity, partial identity, form, hybrids and foreign parts stay separate.

| Bare | Masked | Reading for one kind, against its full-text image |
|---|---|---|
| yes | yes | If the full text fails: separate rows do harm |
| yes | no | Conflict may remain in the name rows, the closing rows or later. **It does not show that the separate rows are harmless** |
| no | yes | The context helps the name, the separate rows do harm |
| no | no | Undecided: missing knowledge, ambiguous word, unsuitable wording or unfavorable noise |

**Limits:** one image for each kind and condition. Four categories. The masked text is also shorter. Two of the prompts hold an *or*, so both words are asked for, and masking removes a real request.
