# Protocol: does the learned direction add valid kinds in images?

**Status: done, [result](../results/krea2-clean-images.md). Fixed before the first image.** Plan: [`clean-images.json`](../../experiments/clean-images.json). Code: `semantic_expansion/slots/clean_images.py`. Exploratory. One run, 48 Turbo images, at most 8 GPU minutes with loading (the runner stops at 7.5). No training, no new text. 25 reserved categories stay unread.

## Question

The saved codes of the clean-code flow lie between kinds ([result](../results/krea2-clean-code.md)). Krea 2 could still settle on one kind by itself. **Does the flow raise the number of different valid kinds against**

- A. the unchanged generic prompt, and
- B. a random change of equal strength around the same point of the linear map?

A gain over A alone does not show that the learned direction is useful.

## Images

| For each of four unseen categories | Images | Image seeds |
|---|---:|---|
| Generic prompt | 3 | 2111, 2112, 2113 |
| Clean-code flow, stored targets, semantic seeds 0, 1, 2 | 3 | the same, one for each code |
| Random residual with the angle of each flow code | 3 | the same |
| Linear map, its one code | 1 | 2111 |
| Exact codes of two listed names | 2 | 2111 |

- **One reader for all codes.** It was trained on exact kinds only and kept 5 of 6 usable exact kinds in [an image control](../results/krea2-reader-control.md). Its four rows stand directly behind the projector of the text fusion, after `<prompt>,`. Closing rows come from the prompt alone.
- **Random residual:** directions of real residuals of random training prompts, at a right angle to the point, each with the angle of the flow code of the same seed. This is the control of the earlier evaluation, with the same random numbers.
- The semantic seeds are the first three of the evaluation. They were fixed without a look at codes or nearest kinds.
- Krea 2 Turbo, BF16, 1024×1024, 8 steps, guidance 0, `mu` 1.15.
- Before the images, the encoder reads the eight exact names again. The run stops if a stored state differs by more than 5%.

## Categories and names

`clean_images select` repeats the choice from committed files.

1. Pool: the 60 unseen categories that were read before. Left out: all drawn categories, and all whose kinds a picture cannot decide (substances, dishes, people, gods, colors, styles, places of many parts, fine differences). Only categories with saved state measures stay. This was a judgment from the lists. It leaves ten categories in five domains, listed in the plan.
2. By hash: two near and two far categories of four domains.
3. Two exact names in each, by hash, among the names that were clear in an earlier state measure without any selector.

| Category | Domain | Exact names |
|---|---|---|
| a piece of laboratory glassware (far) | Laboratory | condenser, volumetric flask |
| a screwdriver or wrench (near) | Tools and machines | lug wrench, monkey wrench |
| a juggling or balancing prop (far) | Performance | rola bola, juggling ball |
| a military hat (near) | Clothing | kepi, bearskin |

The nearest kinds of the flow codes of these categories were read in an earlier blind reading. The hash rule was used once.

## Labels

Copies are shuffled, reduced and renamed. **The labels are committed before the key is opened.** Raters see the category of each image and no arm, code or seed.

| Field | Values |
|---|---|
| `in_category` | `yes`, `partly`, `no` |
| `identity` | The most specific kind that the image supports, chosen without the lists. One spelling for one kind. `null` if only the category is visible |
| `level` | `confirmed` (visible marks decide the kind), `probable`, `ambiguous`, `absent` |
| `valid` | A real kind of this category, also outside every list |
| `listed` | The kind stands in the list of the category. Filled in after all identities |
| `related_wrong` | The main object is a real thing of a neighbor category and not of this one |
| `violation` | A condition in the prompt is broken (for example a civilian hat for *military hat*) |
| `hybrid`, `invented` | Marks of two nameable kinds; a form that no real kind has |
| `morphology` | `correct`, `partly_wrong`, `not_judgeable` |
| `quality` | `good`, `reduced`, `damaged` (also composition) |
| `scene` (second pass, beside the generic image with the same noise) | `kept`, `partly`, `replaced` for background, light and style |

**A specific kind is counted** if the level is confirmed or probable, it is valid, and the image is neither hybrid nor invented. All values are repeated with confirmed labels only. A kind must be finer than the prompt. **Several valid kinds in one image:** the largest or most central one counts, and the others stand in a note.

**Two raters, fixed before the key was opened.** An independent language model labeled every image from the files alone. It had read a description of the experiment, but no code, key or list of exact names. **Its labels decide the verdict** (`blind_labels.jsonl`). The author of the test, also a language model, looked at the images independently, but wrote the second set after reading the first one (`second_labels.jsonl`). The verdict is repeated with it. `also` holds a second name of the same kind, for example *condenser* for *graham condenser*.

A valid image need not show the kind that lies nearest to its code. Both are compared, and every disagreement is listed.

## Analysis, fixed

**Primary value:** number of different valid kinds in three images, for each category. **"Better"** means more different valid kinds in at least 3 of 4 categories *and* at most two valid images fewer in total.

**Exact codes** pass if at least 5 of 8 images show their own kind, and fail at 3 or fewer.

The first line that fits gives the verdict:

| Outcome | Consequence |
|---|---|
| 1. Exact codes fail | Check the conditioning path and the categories before any statement about the selector |
| 2. Flow better than generic *and* random | The learned direction contributes. Find out what |
| 3. Flow and random both better than generic | Prefer the simpler form: the point with a random change |
| 4. Only random better than generic | The same, and the learned direction does not help |
| 5. Flow better than generic only | Its direction is not shown to matter |
| 6. None better, exact codes pass | Improve the identity before the image model |
| 7. None better, exact codes at 4 | Undecided |

**The point of the linear map** "works well" if it gives a valid kind in at least 3 of 4 categories. Then it stays a cheap candidate. One answer for each prompt gives no variety by itself.

**Limits:** three images for each arm and category. Only a large effect can show. **"Not better" does not mean "equal".** The generic prompt can reach three different kinds alone, and then nothing can be better. States of wrong related kinds also gave valid pictures in 5 of 10 cases, so a valid picture alone says little about the code.
