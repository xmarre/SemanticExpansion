# The exact controls fail in these images, so the selector cannot be judged

![All 48 images: generic prompt, clean-code flow, random residual, linear map and exact codes](../../results/krea2-clean-images/sheet.jpg)

**Fixed verdict: check the conditioning path and the categories first.** Only 2 of 8 exact codes give an image of their own kind (5 needed, 3 or fewer is a failure). A second rater counts 3 of 8 and gets the same verdict. By the protocol, no statement about the selector follows.

What the images show without a verdict: **neither the flow nor the random residual gives a clear gain over the generic prompt.** Mean number of different valid kinds in three images: generic 1.0, flow 1.0, random 0.5.

[Protocol](../experiments/krea2-clean-images.md), fixed before the first image. Four unseen categories, 48 Turbo images, one attempt, 355 s of GPU time with loading (5.9 of 8 minutes). Labels were published before the key. No training, no new text. 25 reserved categories stay unread.

## Result

Labels of the independent rater, confirmed or probable. In brackets: confirmed only.

| | Generic | Flow | Random residual | Linear map | Exact codes |
|---|---:|---:|---:|---:|---:|
| Images | 12 | 12 | 12 | 4 | 8 |
| Correct category | 9 | 7 | 6 | 3 | 7 |
| **One valid specific kind** | **6** (4) | **4** (2) | **3** (2) | **1** (0) | **2** (2) |
| **Different valid kinds, mean of categories** | **1.0** (0.5) | **1.0** (0.5) | **0.5** (0.25) | – | – |
| Kinds that no generic image shows | – | 3 (1) | 1 (0) | 1 (0) | 2 (2) |
| Images with a valid kind outside the training inventory | 3 (1) | 2 (0) | 1 (0) | 1 (0) | 2 (2) |
| Related but wrong | 0 | 3 | 2 | 0 | 0 |
| Condition of the prompt broken | 0 | 2 | 1 | 0 | 0 |
| Hybrid / invented form | 1 / 4 | 3 / 5 | 3 / 7 | 2 / 3 | 3 / 2 |
| Morphology partly wrong | 6 | 8 | 9 | 4 | 4 |
| Image quality good | 11 | 11 | 12 | 4 | 8 |
| Scene against the generic image: kept / partly / replaced | – | 8 / 1 / 3 | 9 / 2 / 1 | 4 / 0 / 0 | 5 / 3 / 0 |

Linear map and exact codes have fewer images. Their numbers cannot be compared directly with the first three columns.

**Different valid kinds in three images**

| Category | Generic | Flow | Random |
|---|---|---|---|
| laboratory glassware | 1: distillation flask | 1: gas washing bottle | 1: two-neck flask |
| screwdriver or wrench | 2: flathead screwdriver, adjustable wrench | **0** | **0** |
| juggling or balancing prop | **0** | 1: juggling ball | **0** |
| military hat | 1: peaked cap, three times | **2: beret, peaked cap** | 1: peaked cap |

| Comparison | More kinds in | Fewer kinds in | Valid images | Better by the rule |
|---|---:|---:|---:|---|
| Flow − generic | 2 of 4 | 1 (by two kinds) | −2 | No |
| Random − generic | 0 | 1 (by two kinds) | −3 | No |
| Flow − random | 2 of 4 | 0 | +1 | No |

**These comparisons depend on the rater.** The second rater accepts three more images (Erlenmeyer flask of the flow, two exact ones). Then the flow is "better" than both others by the rule (more kinds in 3 of 4 categories, 5 valid images against 6 and 3). With confirmed labels only, both raters see no gain. So a gain of the flow over the random residual is possible and not shown.

**The linear map does not work well here:** 1 of 4 images, 3 needed. Its nearest stored kind was valid in 85% of 60 categories. **A valid nearest kind in the state space did not carry over to a valid image.** Four images do not give a rate.

## Exact codes: what goes wrong

| Exact kind | Nearest kind after the reader (ratio) | Image |
|---|---|---|
| condenser | condenser (0.44) | **Its kind** |
| kepi | kepi (0.33) | **Its kind** |
| bearskin | bearskin (0.38) | Tall fur cap with the visor and band of a peaked cap. Second rater: its kind |
| monkey wrench | monkey wrench (0.51) | Toothed jaws in wrong places, on a screwdriver handle |
| lug wrench | lug wrench (0.43) | Bent bar with sockets, beside a screwdriver |
| volumetric flask | volumetric flask (0.77) | Conical flask with a long graduated neck and a side arm |
| juggling ball | juggling ball (0.58) | Painted ball on a stick, as in the generic images |
| rola bola | rola bola (0.43) | Painted ball. No board and no roller |

- **All eight states keep their own name as the nearest kind after the reader**, seven of them clearly. The state measures did not forecast the failure.
- **Most codes act on the image, but mix with the prompt.** Six images move clearly toward the kind. The two balls look like the generic images of their prompt.
- An [earlier control](krea2-reader-control.md) in other categories kept 5 of 6 usable kinds. "Usable" meant that the exact state itself gave the kind in an image. **This run did not have that comparison**, so the cause stays open.

| Possible cause | Evidence here | Test |
|---|---|---|
| Krea 2 does not draw the kind, also by name | Possible for rola bola and lug wrench | Image with the full name |
| The prompt works against the kind | *A screwdriver or wrench* names two things. Generic images already mix them (a wrench on a screwdriver handle) | Image with the exact stored state after the same prompt |
| The reader loses details | Its four rows stand for names of other lengths | Exact stored state against reader |
| Unsuitable category | *Juggling or balancing prop*: no generic image shows a clear kind | Condition for later categories |

The choice of categories came from their lists. It did not check what Krea 2 draws. **That was a weakness of the protocol.**

## Nearest stored kind and image

*The second name in the third column is the nearest kind after the reader. The ratio belongs to the code; exact codes have 0.48 to 0.74.*

| Category | Code | Nearest kind of the code / after the reader | Ratio | Picture | |
|---|---|---|---:|---|---|
| glassware | flow-0 | hydria / growler | 1.00 | – | mixed or invented |
| glassware | flow-1 | water bottle / water bottle | 0.96 | gas washing bottle | counted |
| glassware | flow-2 | sport bottle / beer bottle | 1.00 | erlenmeyer flask | mixed or invented |
| glassware | random-0 | croissant / water bottle | 0.92 | – | mixed or invented |
| glassware | random-1 | graduated cylinder / graduated cylinder | 0.98 | – | not clear |
| glassware | random-2 | shekere / milk bottle | 0.99 | two-neck flask | counted |
| glassware | linear | volumetric flask / beaker | 0.98 | two-neck flask | counted |
| screwdriver, wrench | flow-0 | wire stripper / wire cutter | 0.99 | flathead screwdriver | mixed or invented |
| screwdriver, wrench | flow-1 | slip joint plier / locking plier | 0.96 | needle-nose pliers | wrong category |
| screwdriver, wrench | flow-2 | water pump plier / lasting plier | 0.99 | combination pliers | wrong category |
| screwdriver, wrench | random-0 | twisting wrench / adjustable wrench | 1.00 | adjustable wrench | mixed or invented |
| screwdriver, wrench | random-1 | slip joint plier / needle nose plier | 1.00 | combination pliers | wrong category |
| screwdriver, wrench | random-2 | needle nose plier / masonry bit | 0.99 | flathead screwdriver | mixed or invented |
| screwdriver, wrench | linear | slip joint plier / lasting plier | 1.00 | adjustable wrench | mixed or invented |
| juggling prop | flow-0 | high wire / aerial hoop | 1.00 | – | mixed or invented |
| juggling prop | flow-1 | ring toss / ring toss | 0.98 | juggling ball | counted |
| juggling prop | flow-2 | balance ladder / aerial hoop | 0.99 | – | mixed or invented |
| juggling prop | random-0 | baton twirler / balance ladder | 1.00 | juggling club | mixed or invented |
| juggling prop | random-1 | hula hoop / hula hoop | 1.00 | – | mixed or invented |
| juggling prop | random-2 | jetpack / balance ladder | 1.00 | – | mixed or invented |
| juggling prop | linear | juggling ring / aerial hoop | 0.99 | – | mixed or invented |
| military hat | flow-0 | surgical cap / beret | 0.99 | beret | counted |
| military hat | flow-1 | police cap / peaked cap | 0.97 | peaked cap | counted |
| military hat | flow-2 | combat helmet / combat helmet | 0.92 | combat helmet | wrong category |
| military hat | random-0 | steel helmet / steel helmet | 1.00 | combat helmet | wrong category |
| military hat | random-1 | pilot cap / police cap | 1.00 | peaked cap | counted |
| military hat | random-2 | pilot cap / peaked cap | 0.98 | peaked cap | counted |
| military hat | linear | pilot cap / police cap | 0.99 | field cap | mixed or invented |

*Exploratory, read after the key:*

- **The image model can settle on one kind from an unclear code.** Beret, peaked caps and pliers appear as whole objects, although all these codes lie between kinds (ratio 0.96 to 0.99).
- **The image follows the area of the code in two categories.** Where the nearest kinds are pliers, both flow images show pliers. Where they are *beret*, *peaked cap* and *combat helmet* after the reader, the images show a beret, a peaked cap and a helmet. **So at least three of the eight failed flow images are faithful pictures of a wrong choice**, not failures of the image model.
- In the other two categories, the names do not match the images: *hydria*, *ring toss* and *high wire* became a glass bulb, two balls and a balance stand. The prompt decides the topic there.
- A valid image with another kind than the nearest one happens as well: *water bottle* became a gas washing bottle.

## What this changes

| Assumption before | Now |
|---|---|
| A code must be clear before the image model | Not always. Some unclear codes give one whole kind |
| Clear state after the reader means a right image | **Refuted for these categories**, 2 of 8 |
| Valid nearest kind means a valid image | Not supported, linear map 1 of 4 |
| The learned direction is as good as a random one | Open. The images lean to the flow, but the result changes with the rater |

**Later architectures, compared without a test**

| | Denoiser for kinds, independent of the category | Selection that commits by construction |
|---|---|---|
| Idea | Restores a whole kind from a disturbed code. The prompt gives only the area | Chooses among discrete parts, so the answer cannot lie between them |
| For it | It can learn from all 13,754 stored kinds without lists of categories. Halfway to a kind, the nearest stored kind is already right in more than 90% of the states | No averaging. The decision needs no integration |
| Against it | The present flows and a linear forecast blur unseen kinds ([probe](krea2-clean-code.md)). Nothing shows yet that kinds have a common form that a network can restore | The small codebooks tested so far were too coarse for new kinds. A codebook of whole kinds would be a list at runtime, which is excluded |
| Must show | Restoration of kinds that no training step contained, better than the untouched state | Clear codes for kinds outside its parts |

A denoiser does not repair a wrong area, such as pliers for *a screwdriver or wrench*. Neither form is the next step while exact codes fail in images.

## Ranking

1. **Find where exact kinds are lost** between name and image. Every selector test in images depends on it.
2. The point with a change, learned or random, in categories that pass this control.
3. The choice of the area. Wrong neighbors are drawn as they are.
4. Denoiser for kinds, tested on kinds without training.
5. Longer training of the present flows: no support.

## Recommended next experiment

**Done, [result](krea2-control-images.md):** the full text fails as often as the reader, so the reader is not the main loss.

**16 images that locate the loss.** The same eight kinds, the same prompts and image seed 2111:

- 8 images from the full text with the name, `<prompt>, <name>`, as the encoder read the stored states.
- 8 images from the exact stored states after the same prompt.

The eight images through the reader exist already.

| Full name | Stored state | Reader (exists) | Meaning |
|---|---|---|---|
| Fails | – | – | Krea 2 does not draw this kind here. Drop the kind or the category |
| Works | Fails | Fails | Place of the rows or closing rows. Repair the conditioning |
| Works | Works | Fails | The reader loses the kind. Repair the reader |

By the measured times, about 2.5 minutes with loading, limit 4. It also gives a rule for later tests: a category takes part only if the full names work.

## Limits

- Three images for each arm and category. "Not better" does not mean "equal".
- Both raters are language models. The independent one had read a description of the experiment, but no code, key or list of exact names. The second one designed the test, knew the exact names and wrote its labels after reading the first set. They differ in the counted kind of 3 of 48 images.
- The scene labels were set by the second rater after the key was published, but before it was read.
- The independent rater is strict with hybrids. This lowers all arms.
- The random residual repeats the control of the earlier evaluation: all 24 nearest kinds of flow and random codes are the same as there.

## Reproduce

`python -m semantic_expansion.slots.clean_images select`, `prepare`, `run`, `pack`, `about`, `score`. Data: [`results/krea2-clean-images/`](../../results/krea2-clean-images/). `labels.jsonl` decides the verdict, `labels-second.jsonl` repeats it.
