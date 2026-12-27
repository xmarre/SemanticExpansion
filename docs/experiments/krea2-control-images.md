# Protocol: where does an exact kind get lost between its name and the image?

**Status: done, [result](../results/krea2-control-images.md). Fixed before the first image.** Plan: [`control-images.json`](../../experiments/control-images.json). Code: `semantic_expansion/slots/control_images.py`. One run, 16 Turbo images, at most 4 GPU minutes with loading (the runner stops at 3.7). No training, no new text beyond the eight known names. 25 reserved categories stay unread. The supplied names are an oracle control and no part of a runtime method.

## Question

Exact codes passed through the reader showed their own kind in 2 of 8 images ([result](../results/krea2-clean-images.md)). The loss can lie in the reader, in the placement of states, or already in the prompt with the name. Which one is it, **for each kind**?

## Three paths, same eight kinds, image seed 2111, same settings

| | Full text (`named`) | Exact stored states (`stored`) | Reader (`reader`, images exist) |
|---|---|---|---|
| Text that is encoded | `<prompt>, <name>` | `<prompt>,` | `<prompt>,` |
| Prompt and comma rows | from the full text | the same, because the encoder is causal | the same |
| Name rows | from the encoder, one per token | stored projector states of the same text, one per token | four rows, written from a 512-value code |
| Closing rows of the template | **have read the name** | **have read only the prompt** | have read only the prompt |
| Place in the text fusion | all rows pass the projector | states replace the projector output | states replace the projector output |
| Refiner, `txt_in`, transformer | unchanged | unchanged | unchanged |
| Mask | prompt, comma, name, closing rows | the same | opens four rows, whatever the name length |
| Positions | text rows have no rotary order | the same | the same |

So `named` against `stored` tests the closing rows, plus a small error of storage. `stored` against `reader` tests the content and number of the rows. The run measures these differences on the real tensors before the images (`paths.json`): tokens, masks, encoder states, rows behind the projector and behind the refiner, and the first velocity. The run stops if a stored state differs from a new reading by more than 5%.

## Labels

28 images are shuffled and renamed: 16 new ones, the eight reader images, and the four generic images of the same seed. The labels are committed before the key is opened. A rater sees the category and no path.

**Pass 1, each image alone.** Same fields and rule as before: `identity`, `level`, `valid`, `hybrid`, `invented`, `violation` (a condition of the prompt is broken), `quality`. New: `competing` (a second object or concept competes with the main one). **Strict value:** own kind named without help, confirmed or probable, valid, neither hybrid nor invented.

**Pass 2, both names of the category for every image.** So the question does not show which name belongs to an image.

| Field | Values |
|---|---|
| `recognizable` | `yes`: a person who knows the kind would recognize it here as the intended kind, even if parts are wrong. `partly`: only some marks of the kind. `no` |
| `morphology` | form of this kind: `correct`, `partly_wrong`, `wrong`, `none` |
| `partial` | marks of this kind stand on or beside another kind |

**Pass 3, beside the generic image of the category.** `generic_features`: dominant marks of the generic image persist (`strong`, `some`, `none`), judged on objects and not on background. `scene`: `kept`, `partly`, `replaced`.

An independent language model labels from the files alone, and **its labels decide**. The author, also a language model, writes a second set. Both know that several conditions exist. The author has seen the 12 earlier images and can recognize them.

## Reading, fixed

The table for each kind comes first. Each path either carries the kind (`recognizable` = `yes`) or not. The strict value is reported beside it.

| Full text | Stored | Reader | Reading for this kind |
|---|---|---|---|
| yes | yes | yes | no loss |
| yes | yes | no | lost by the reader |
| yes | no | no | lost by the placed states: closing rows, missing context or interference |
| yes | no | yes | lost with the exact states only. The reader is no explanation |
| no | any yes | | placed states work better than the text |
| no | no | no | no path works **behind this prompt**. This does not show that Krea 2 lacks the kind |

Summary over eight kinds, first line that fits: (1) full text at 3 or fewer: prompts or kinds limit all paths; (2) full text minus stored at least 3: the placed states lose kinds; (3) stored minus reader at least 3: the reader loses kinds; (4) otherwise no single place of loss.

**Interference** stays a hypothesis. It gains support if the full text itself gives recognizable but not strict images (hybrids, partial marks) *and* strong generic features stay in them. It loses support if the full text is clean and only placed states fail.

**Limits:** one image for each kind and path. A single difference can be chance. Eight kinds in four categories are not independent.
