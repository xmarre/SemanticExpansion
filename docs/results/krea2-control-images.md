# The full text with the name fails as often as the reader, so the reader is not the main loss

![Eight kinds: generic prompt, full text with the name, exact stored states, reader](../../results/krea2-control-images/sheet.jpg)

**Fixed verdict: the full text mostly fails, so the prompts or the kinds limit all paths.** The intended kind is recognizable in 2 of 8 images from the full text, 3 of 8 from the exact stored states and 3 of 8 from the reader. A second rater counts the same: 2, 3 and 3. No path is shown to be better than another. With eight kinds, only a large difference could show.

**The strongest pattern:** the three paths mostly make the same mistake for the same kind. A bearskin gets the visor and the red band of the generic peaked cap in all three. A monkey wrench stays mixed with a screwdriver in all three.

[Protocol](../experiments/krea2-control-images.md), fixed before the first image. 16 new Turbo images at seed 2111 beside 12 earlier ones, one attempt, 153 s of GPU time with loading (2.5 of 4 minutes). Labels were published before the key. No training. 25 reserved categories stay unread.

## Are the three paths what they should be?

Yes. The run compared the real tensors before the images. Values are the length of the difference against the length of the full-text rows, as a range over eight kinds.

| Part | Stored states against full text | Reader against full text |
|---|---|---|
| Tokens before the name; name tokens | identical | prompt identical; four rows in place of 2 or 3 name tokens |
| Mask | identical | 1 or 2 more open rows |
| Prompt and comma rows, encoder and projector | 0 | 0 |
| Name rows behind the projector | 0.005 to 0.008 | see below |
| Name rows behind the refiner | 0.012 to 0.061 | |
| Closing rows, encoder states | 0.26 to 0.53 | the same |
| Closing rows behind the projector / refiner | 0.06 to 0.10 / 0.05 to 0.08 | the same |
| First velocity | 0.10 to 0.31 | 0.14 to 0.52 |

- **The full text and the stored states differ only in the closing rows**, apart from the small storage error. The closing rows of the full text have read the name. Those of the other two paths have read only the prompt.
- **The reader is a coarse copy.** Its rows have the right length (0.94 to 1.09). Three of its four rows mostly resemble the last name token (cosine 0.82 to 0.87 for its best row in seven kinds, 0.76 for the condenser). The first name token is matched at 0.46 to 0.71 only, and the middle token of the three-token names at 0.48 to 0.54.
- Template, positions, normalization and all later layers are the same code for all paths. Text rows have no rotary order.

## Result for each kind

First rater. *Recognizable*: a person who knows the kind would recognize it, even with wrong parts.

| Kind | Generic image | Full text | Stored states | Reader | Failure of this kind |
|---|---|---|---|---|---|
| condenser | distillation flask | partly: jacket and joint, the coil turns into a scale | no: graduated tube | **yes**, coil condenser | Unstable. Krea 2 can draw it. A scale competes with the coil |
| volumetric flask | distillation flask | partly: round body, long neck, side arm | **yes**, wrong scale, cone-shaped body | partly: cone-shaped body, side arm | Long neck arrives. The side arm of the generic flask stays in two paths |
| lug wrench | adjustable wrench on a screwdriver handle | no: open-end wrench on the same handle | no: the same with a cross bar | partly: bent bar with socket ends beside a screwdriver | Generic tools dominate. The full text is the weakest path |
| monkey wrench | the same | partly: toothed jaws, screwdriver through the head | partly: the same, blade in the jaw | partly: toothed jaws on a screwdriver handle | Partial marks in all paths. The screwdriver stays |
| rola bola | ball on a stand | no: painted ball | no: painted ball with a hole | no: painted ball | Wrong kind everywhere. The scene changes, the identity does not arrive |
| juggling ball | ball on a stand | partly: panelled ball on a stick | the same | the same | Panels arrive. The stick of the generic image stays |
| kepi | peaked cap | **yes, correct** | **yes, correct** | **yes, correct** | None |
| bearskin | peaked cap | **yes**, with visor, band and badge | **the same** | **the same** | Identity arrives, form is mixed with the generic cap in all paths |

| Eight images for each path | Generic | Full text | Stored | Reader |
|---|---:|---:|---:|---:|
| Recognizable kind | 0 | 2 | 3 | 3 |
| Recognizable or partly | 2 | 6 | 5 | 7 |
| Correct form of the kind | 0 | 1 | 1 | 2 |
| Strict old value: named without help, no hybrid | 0 | 1 | 1 | 1 (2) |
| Partial transfer | 2 | 5 | 3 | 5 |
| Hybrid object | 2 | 4 | 4 | 3 |
| Second object competes | 0 | 2 | 2 | 2 |
| Prompt condition broken | 0 | 0 | 0 | 0 |
| Good quality | 8 | 6 | 5 | 8 |

- The generic column counts each of the four generic images twice, once for each kind.
- **Strict value of the reader:** the rater wrote *graham condenser* without the second name *condenser*, so the fixed rule scores 1. With this spelling repaired it is 2, as in the earlier test. The file `score.json` keeps the fixed value.
- Second rater, strict: 1, 2 and 2. Same verdict.
- Constraint preservation is hardly tested: the prompts hold only a category.

## What this changes

**Not supported as the main cause:**

- **The reader.** It does not lose more kinds than the exact states, although its rows are a coarse copy.
- **The closing rows.** Closing rows that have read the name bring no visible gain in identity (2 against 3).
- **The placement of the states.** The full text needs no placement and fails in the same way.

These are eight pairs. A small loss in any of these places stays possible. An exact state is not a proof of a good image: the condenser appears from the coarse copy and not from the exact text. A change of 10 to 30% in the first velocity can flip a single image, so one image for each kind is a noisy measure.

**Still open for the failures:** any path shows a recognizable kind for 4 of 8. So Krea 2 can draw the condenser, the volumetric flask, the kepi and the bearskin. For the other four, this test cannot separate missing knowledge from the prompt. It does not show that Krea 2 lacks them.

**Correction of the earlier test:** its failure of the exact codes was no failure of the reader. These eight kinds under these prompts are a poor measuring device for a selector. The four categories stay unsuited for it, and the open question on the selector stays open.

## Do generic and specific meanings compete?

**Hypothesis: the category words stay active beside the name, and Krea 2 draws both.** The evidence is consistent with it, but does not separate it from two alternatives.

| Observation | Speaks for |
|---|---|
| The bearskin keeps visor, band and badge of the peaked cap, in all paths | competition |
| The screwdriver stays beside or in the wrench, in all paths | competition, **or obedience**: *a screwdriver or wrench* asks for both words |
| The side arm of the generic flask and the stick of the generic ball stay | competition, or the same start noise that fixes the layout |
| The generic prompt alone already gives a hybrid of the two tools | a conflict inside the prompt, before any name |
| The kepi is clean, although it shares visor, strap and red cloth with the generic cap | against a general conflict. Shared parts do no harm if the kind really has them |
| The rola bola loses the generic stand and still shows no rola bola | weak knowledge or a misread name, not only competition |

By the wording of the protocol, support needs recognizable but mixed full-text images *with strong generic marks*. Only the bearskin is recognizable and mixed, and its generic marks were rated *some*. Partial transfers with strong generic marks are three more (volumetric flask, monkey wrench, juggling ball). **So this stays a hypothesis with weak support.**

## Architecture after this result

The assumption that **appending** a specific state is enough is now doubtful for a part of the kinds. It is not refuted: in an earlier test of 20 names, exact states showed the target in 11 confirmed cases ([result](krea2-rebuilt-states-wide.md)).

| Candidate | What it does | State of evidence |
|---|---|---|
| 1. Selective weakening of category rows | The generic kind loses strength, the name rows stay | Untested. The next experiment tests its premise |
| 2. Replacement of only the category part | Specific meaning takes the place of the category noun, all other prompt rows stay | Untested. Needs a way to find the category part without a name list |
| 3. Residual on the prompt rows, dependent on context | Turns *hat* toward *bearskin* in place | Untested |
| 4. Change in attention | Image rows read the name rows more than the category rows | Untested, close to 1 |
| 5. Generated change of activations | Direct change inside the transformer | Untested, highest risk for other prompt content |

**None of them is the earlier overwriting of closing rows.** That test wrote name states over the template's closing rows, kept every category row in place and reduced the quality. It removed useful context and left the possible competitor. Candidates 1 to 3 do the reverse. None is to be built before the premise is tested.

**Lower priority now:** a more exact constructor, rows of exact name length, and closing rows that know the choice.

## Smallest decisive next experiment

**Done, [result](krea2-mask-images.md):** with the category rows masked, 5 of 8 kinds are recognizable against 2, and most generic parts disappear.

**16 images, not authorized.** Same eight kinds, seed 2111 and settings, about 2.5 GPU minutes, limit 4. No training, no download.

- **Eight images from the bare name**, `a <name>`, without the category phrase. They show whether Krea 2 draws the kind here at all.
- **Eight images from the present full text with the prompt and comma rows masked** behind the encoder. The name rows are the same numbers as now and still carry the context of the category. Only the separate category rows are gone, for the refiner and the transformer.

The full-text images exist. For each kind:

| Bare name | Category rows masked | Reading |
|---|---|---|
| works | works | The category rows compete. Build toward weakening or replacing them |
| works | fails | The name rows already carry the conflict. A selector must build a state that does not depend on the category context |
| fails | works | The context helps the name, the separate rows do harm |
| fails | fails | Knowledge, name or seed limits this kind. Remove it from selector tests |

If the full text already works, as for the kepi, the row serves as a control against harm. The verdict should need a gain in at least 3 of the 6 kinds that the full text did not show. Limits: masking also removes real context and shortens the text, and it is a diagnosis, no runtime method, because it would delete explicit conditions of a longer prompt. *Condenser* alone has other meanings.

## Limits

- One image for each kind and path, one image seed, four categories. Kinds of one category are not independent.
- Both raters are language models. The first one rated in three separate passes by three fresh readers. They had seen a description of the project, but no key, repository or earlier result file. The second set is by the author, who had seen the 12 earlier images and can have recognized them.
- Pass 2 offers two names for each image, so agreement is easier than in open naming.

## Reproduce

`python -m semantic_expansion.slots.control_images run`, `pack`, `score --rater a` (decides) and `--rater b`. Data: [`results/krea2-control-images/`](../../results/krea2-control-images/). `paths.json` holds the tensor comparison.
