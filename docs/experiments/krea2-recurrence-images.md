# Protocol: does the encoder's own seeded choice reach a Turbo image?

**Status: done, see the [result](../results/krea2-recurrence-images.md). Fixed before the run.** Code: `semantic_expansion/slots/recurrence_images.py`. Plan: `experiments/recurrence-images.json`. One run, at most 30 Turbo images and five GPU minutes with loading (the runner stops at 4.75). No training, no downloads. The 25 reserved categories are not read.

**Question.** [In the encoder](../results/krea2-encoder-recurrence.md) the strongest-token loop carries the encoder's seeded choice into the conditioning. Does Krea 2 draw it? Is it as good as the same name in the prompt? Do mixed rows (T = 1.5) act differently in an image?

**The strongest-token loop is discrete token selection inside the encoder**, even though no text is written. This test decides nothing about the final architecture.

## Arms

| Arm | Conditioning |
|---|---|
| `generic` | The prompt alone |
| `strongest` | Prompt, `, `, one embedding row for each strongest token, until the encoder ends by itself, at most four |
| `text` | `<prompt>, <the same answer>` as ordinary text. Control. A cut answer stays cut |
| `mixed` | Prompt, `, `, weighted means of all embeddings at T = 1.5, own end |

All arms run through the complete encoder pass of the image model, with its template, padding, positions and closing rows. So the closing rows have read the choice in every arm. No stored code and no reader is used.

## Categories and seeds

- **Categories:** the 132 unseen ones in the order of a hash with a fixed salt, one for each domain, the first five. A test repeats the draw.
- **Semantic seeds:** the first two, everywhere. **Diffusion seed:** 2111, the same for all arms of a category.
- Nothing about answers, codes or drawability enters. No choice is replaced or repeated.

**What is known about this draw.** The encoder's answers for these seeds exist already. They became visible after the draw and before the run:

| Category | Strongest token, seeds 1 and 2 | T = 1.5, seeds 1 and 2 |
|---|---|---|
| a protective face covering | Surgical face mask; Face mask | the same |
| a heel or shoe shape | Heel (too general); Bootie | He heel (broken); Boot heel (too general) |
| an emblem | Crest; Shield (too general) | C emblem (broken); Shield emblem (too general) |
| a flat cooking pan | Frying pan; Frying pan | the same |
| a burial place | Cemetery; Cemetery | the same |

**Change after the run and before the labels.** For the shoe category, the run chose other answers at near ties (*High* 0.19 against *Boot* 0.17 for seed 2): strongest *Heel; High heel*, T = 1.5 *Heel; High heel*. The judgment uses the answers of the run, with the letters of the encoder test (all too general). The names for the second label pass are heel, high heel, boot heel and loafer. So 7 of the 10 strongest answers are valid specific kinds.

**So the draw can show little new coverage.** Two categories repeat one answer, and several answers are what a generic image may show already. This is a property of the present choice, not a reason for another draw.

## First: are `strongest` and `text` the same thing?

Measured for all ten requests before any image: tokens and their borders, masks, closing rows, the 12 encoder layers, the rows behind projector and refiner, and the first velocity.

- **Floor:** the largest difference among the same text read again and the same text given as token ids.
- **Equivalent** only if all ten requests have the same tokens *and* no difference is above twice the floor. Everything else counts as different.
- A third comparison shows whether the lookup of a row changes anything: the strongest rows against their own token ids.

| Result | Images |
|---|---|
| **Different** | 5 generic, 10 strongest, 10 text, 5 mixed (first semantic seed), one diffusion seed |
| **Equivalent** | 10 generic, 10 strongest, 10 mixed. The second semantic seed uses diffusion seed 2112, together with its own generic image |

If both semantic seeds of a category give *exactly* one conditioning in an arm, the image is drawn once and **counts for both requests**. Images that become free go to the mixed rows of the second semantic seed, in the order of the categories. The runner decides all of this by itself and writes it down before the first image.

## Labels

Shuffled copies with new names. The labels are published before the key is opened. A rater sees the category prompt and no arm. An independent language model labels, and its labels decide. The author, also a language model, writes a second set.

1. **Alone:** `kind` of the main object, `level` (confirmed, probable, ambiguous, absent), `valid` in the category, `in_category`, `hybrid`, `invented`, `morphology` (correct, partly_wrong, wrong), `quality`, `others` (secondary objects), `background`.
2. **Every name of the category for every image:** `recognizable` (yes, partly, no) and `morphology`. The names are all answers of the category and one or two that nobody chose. The generic images are asked too, so chance is known.
3. **Beside the generic image:** main object (`same`, `variant`, `other`), scene, composition, color, light, style, secondary objects (`same`, `changed`).

## Values

Selection, transmission and rendering stay apart. The letter of each answer was given blind in the encoder test. Mixed answers were judged by the author before the run.

- **Selection:** valid answers, different answers.
- **Transmission:** the comparison above, and nearest name and clearness from the encoder test.
- **Rendering:** the answer is recognizable, for all requests and for valid answers. **Informative** are valid answers that the generic image does not show.
- **Coverage:** new valid kinds against the generic image, number of categories with one, dominant object kept, secondary objects and background. Also for the first semantic seed alone, because it has equal numbers of images.
- **Damage:** hybrids, invented forms, morphology, quality, category left.

## Verdicts, fixed

| Question | Rule |
|---|---|
| **Transmission** | Fewer than 4 informative requests: *not testable*. The control shows fewer than half of them: *the control fails, no statement*. Otherwise *arrives as well as the text* if at most one fewer than the control, else *the rows lose the choice* |
| **Coverage**, strongest | New kinds in at least 3 of 5 categories: *wider*. In 1 or 2: *partly wider*. None: *not wider* |
| **Mixed rows** against strongest, same requests | At least 2 more new kinds and not fewer valid ones: *better*. At least 2 fewer: *worse*. Otherwise *no difference shown* |

Without text images (equivalent paths), transmission is judged from the strongest arm alone, with half of the informative requests as the limit.

## Reading

- A poor result in both `strongest` and `text` does not prove competition with the category words. Weak knowledge, the noise seed, an ambiguous name or a bad choice explain it too.
- A difference between mixed and strongest rows belongs to the mixture only where both loops chose the same tokens and ended at the same row. The run records both.
- Ten requests in five categories show large differences only.
