# The encoder's own choice reaches the image like prompt text does. Now the choice itself is too narrow

![Five categories: generic prompt, strongest-token rows, the same answer as text, T = 1.5, for two semantic seeds](../../results/krea2-recurrence-images/sheet.jpg)

**Fixed verdicts.**

| Question | Verdict |
|---|---|
| Transmission | **Not testable by the rule:** only 3 informative requests, 4 were needed. The generic image shows the other valid answers already |
| Coverage of the strongest-token loop | **Partly wider:** new kinds in 2 of 5 categories |
| T = 1.5 against the strongest token | No difference shown |

Both label sets give the same verdicts.

- **What was chosen was drawn.** The answer is recognizable in 10 of 10 requests for the strongest-token loop, and in 10 of 10 for the same answer as text. In the 3 informative ones it is 3 of 3 for both.
- **The two images of a pair look alike in all ten pairs**, in kind and mostly in scene.
- **The choice is the limit.** Two of five categories gave the same answer for both semantic seeds. In two others, two different answers became the same visual kind or nearly so.
- **Mixed rows add nothing useful here.** With a narrow first row they give the image of the strongest token. With a very wide one they fall back towards the generic image.

[Protocol](../experiments/krea2-recurrence-images.md), fixed before the run. 30 Turbo images, one start, 240 s of 300 s with loading. No training, no downloads. The 25 reserved categories stay unread. Labels were published before the key.

**Main limits.** Five categories, ten requests, one diffusion seed. The easy answers of this draw (frying pan, face mask, cemetery) say little about rare kinds, which failed in [earlier tests](krea2-control-images.md) also as text. The deciding rater, an independent language model, had seen a general description of the arms, but no answers and no key. The second rater is the author, who knew the answers.

## 1. Is the text control redundant?

**By the fixed rule no, so the original 30-image design ran.** In practice almost yes.

| Comparison | Result |
|---|---|
| Same text read again; same text as token ids | Difference exactly 0 everywhere |
| Strongest rows against their own token ids (checked once) | Exactly 0: looking up a row is the same as writing its token |
| Strongest rows against ordinary text, ten requests | **Other tokens in 10 of 10.** The encoder starts an answer without a space: `, ` + `Crest`. Text joins the space to the word |
| Mask | One more open row for the strongest token in six requests, two more in four |
| Last row of the answer behind the refiner | 0.02 to 0.06 |
| Closing rows behind the refiner | 0.01 to 0.02 |
| 12 encoder layers, last answer row | 0.03 to 0.71. Large only in the first layers and for words whose tokens differ (*Crest*, *Cemetery*) |
| First velocity | 0.05 to 0.39. Each against the generic prompt: 0.34 to 0.89 |

Values are the length of the difference against the length of the second state. The differences are spelling and not another path. They change details of an image and no kind. **Future tests of the strongest-token loop do not need a text control for transmission.**

## 2. Selection, transmission, rendering

| Request | Strongest-token answer | Letter | Drawn | Generic image shows it | New valid kind |
|---|---|---|---|---|---|
| face covering 1 | Surgical face mask | valid | yes | yes | – |
| face covering 2 | Face mask | valid | yes, as a surgical mask | yes | – |
| shoe shape 1 | Heel | too general | yes | yes | – |
| shoe shape 2 | High heel | too general | yes | yes | – |
| **emblem 1** | Crest | valid | yes | partly | **coat of arms** |
| **emblem 2** | Shield | too general | yes | partly | **shield badge** |
| pan 1, 2 | Frying pan (one image) | valid | yes | yes | – |
| **burial place 1, 2** | Cemetery (one image) | valid | yes | no | **cemetery grave** |

| | Strongest token | Same answer as text | T = 1.5 (9 requests) |
|---|---:|---:|---:|
| Valid encoder answers | 7 of 10 | the same | 5 of 9 |
| **Answer recognizable, all requests** | **10 of 10** | **10 of 10** | 7 of 9, one not asked |
| **Answer recognizable, given a valid choice** | **7 of 7** | **7 of 7** | 5 of 5 |
| of these not in the generic image | 3 of 3 | 3 of 3 | 1 of 1 |
| **New valid kind, all requests** | **4 of 10** | 4 of 10 | 2 of 9 |
| Different valid kinds, both seeds | 6 | 6 | 6 |
| Different valid kinds, first seed only (generic: 5) | 5 | 5 | 5 |
| Category left, hybrid or invented | 0 | 0 | 0 |
| Correct form, first / second rater | 8 / 10 | 7 / 8 | 6 / 8 |
| Good quality, first / second rater | 9 / 10 | 9 / 9 | 8 / 9 |

- **No valid choice failed in rendering**, and no invalid choice caused damage. The three general answers gave correct images of the category.
- **In the encoder, codes hid this.** *Cemetery* had the nearest name *funeral* with a clearness of 0.99, and *Frying pan* had *saute pan*. The images show the right thing. The 512-value code and its reference list underestimate what the complete rows carry.
- **The category stays in all images.** The prompts hold no other condition, so constraint preservation is not tested.

## 3. Diversity

- **Replacement.** In emblem and burial place, the dominant generic object is replaced. The open grave with an unclear form becomes a clear cemetery grave.
- **Addition.** Only the emblem gives a new kind for *each* semantic seed.
- **Different answers, one prototype:** *Face mask* and *Surgical face mask* are both the blue pleated mask. *Heel* and *High heel* are both a black stiletto pump.
- **Same answer:** pan and burial place. No image can differ there.
- **Secondary content changes too.** *Surgical face mask* brings cap, scrubs and a dark ground in place of goggles. *Heel* turns the photo into a silhouette. This follows from the words and appears with text as well.

**The draw is typical for the encoder.** Over all 132 unseen categories and 32 saved seeds (exploratory):

| | Mean [95%] |
|---|---:|
| **Seeds that repeat the answer of the unchanged request** | **48%** [44, 53] (here 5 of 10) |
| Seeds with another valid answer | 34% [30, 38] |
| Two seeds give two different valid answers | 35% [31, 39] |
| Effective number of different valid answers, 32 seeds | 3.1 [2.8, 3.4] |

## 4. Mixed rows

| Request | First row mixes | Same tokens as the strongest loop | Velocity change against the generic prompt, mixed / strongest | Image |
|---|---:|---|---:|---|
| pan 1, 2 | 7; 5 | yes | 0.28; 0.36 / 0.34 | the same pan |
| face covering 1, 2 | 14; 6 | yes | 0.73; 0.51 / 0.78; 0.49 | the same mask and scene |
| burial place 1 | 10 | yes | 0.37 / 0.38 | the same scene |
| shoe shape 1, 2 | 170; 164 | yes | **0.50; 0.39 / 0.71; 0.85** | 1: the same silhouette, mirrored. 2: **back at the generic pair** |
| emblem 1 | 133 | **no**, *C emblem* | **0.56** / 0.77 | **back at the generic eagle seal**, the crest is lost |
| emblem 2 | 155 | **no**, *Shield emblem* | **0.65** / 0.89 | an eagle badge, valid and new |

- **Up to about 14 tokens, the other tokens are invisible** in kind and scene.
- **Above 130 tokens the choice gets weaker**, also where all strongest tokens are the same (both shoe requests). The wide row does not bring a second kind. It brings less of the first.
- **The two emblem cases do not show an effect of mixing alone.** Their loops wrote other tokens.
- No hybrid, no added structure damage, no better category adherence. The eagle badge is the only kind that the strongest token did not give as well, and one case is no evidence.

## 5. What this changes

| Assumption before | Now |
|---|---|
| The path from choice to image is the open problem | Solved **for kinds that Krea 2 also draws from text**, without training. It equals writing the answer into the prompt |
| A reader or a constructor of conditioning is needed | Not for this mechanism. The encoder builds rows and closing rows itself |
| Four fixed rows are enough | **Variable length is a requirement of this mechanism.** Rows behind the end cut clear codes from 48% to 8%. All loops here ended by themselves after 1 to 4 rows |
| A weakened category may be necessary | Not in these five categories. It stays open for kinds that failed as text |
| Better translators | Not useful now. They can only approach what the loop does already |

**The strongest-token loop is discrete token selection inside the encoder.** It is a training-free *reference* for autonomous choice and transmission. This result does not make it the final mechanism. Whether selection over the vocabulary fits the runtime contract is still open.

**A small adapter should then change the preferences, and leave names and conditioning to the encoder.**

| | Identity translators (tested) | Preference adapter (not built) |
|---|---|---|
| Must learn | A code for every kind | Where to move the encoder's own scores or state, for prompt and seed |
| Size | 5 to 15 million values | Below 1 million is plausible (a low-rank change of one state) |
| New kinds | Failed: 11 to 20% exact | The names come from the encoder, so a new kind needs no new knowledge |
| Runtime | One small pass and a reader | The loop: one request pass and at most four one-token passes |
| Main risk | Memorizing | Pushing into invalid or too general answers. It needs a signal for validity |

**Compatibility, for later.** The added rows belong to no phrase of the prompt, so Token Guidance needs a group of its own for them. The conditioning is fixed after one encoder pass: it can be cached by prompt, semantic seed and strength, and every refinement stage must reuse the same rows. Near ties can flip between batch sizes (one shoe answer changed from *Bootie* to *High heel* against the encoder test), so the chosen tokens belong in the cache.

## 6. One recommendation

**Widen the choice inside the encoder, without training and without images: one encoder-only run of at most 2 GPU minutes. Done, see the [result](krea2-first-choice.md).** The loop for completion stays as it is. Only the first decision changes. Settings are chosen on training categories and judged once on the 132 unseen ones, with 16 semantic seeds.

| Arm | Change |
|---|---|
| Present push | Reference |
| Stronger push, two times and four times | Is the choice narrow because the push is weak? |
| **Default lowered** | The unchanged request's own preference is subtracted in part from the scores of the first token (two fixed strengths). Tokens far below the strongest one stay excluded |
| Both | |

Also 24 prompts with a fixed kind or explicit conditions, which must *not* be widened.

**Measured:** effective number of different valid answers, share of valid and of too general answers, share that repeats the default, and changes to specific prompts. Labels blind.

| Outcome | Next |
|---|---|
| At least 1.5 times more effective answers, valid share at most 5 points lower, specific prompts kept | A second image test with a wide draw. No adapter needed yet |
| More answers, but invalid ones | This gives the target for the preference adapter: the same width with a validity signal |
| No arm is wider | The encoder's preferences are narrow at the first token. Then the choice must start at another place, for example a first *type* before the name |

## Repeat

`python -m semantic_expansion.slots.recurrence_images run`, `pack`, `score`, and `choice_width.py`. Files: [`results/krea2-recurrence-images/`](../../results/krea2-recurrence-images/) with both label sets, key, scores, choices, path comparison and timing. Peak GPU memory 39.7 GB.
