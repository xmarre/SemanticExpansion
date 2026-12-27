# Weakening the category helps the exact codes and does not rescue the selector codes

![Exact codes, linear anchor, flow and random residual, each at full strength and with the category weakened](../../results/krea2-weakened-codes/sheet.jpg)

**Fixed verdict: the exact control fails by one image, so no statement about the selector and none about the cause.** With the category at 1/256, 6 of 8 exact kinds are recognizable (5 needed) and none is lost, but only **2 are recovered (3 needed)**. The author's second label set counts 3 recovered and passes. The labels differ in one image: the juggling ball at *full* strength. The independent labels decide.

**What the images show without a verdict:**

- **Exact codes:** two to three more recognizable kinds, one to three more valid images. The gain is mostly the end of hybrids.
- **Learned flow:** 3 of 10 images valid before and after, in both label sets. No image clearly shows the nearest reference of its code.
- **Linear anchor:** no valid image of 4 with the weakened category. Weakening does not expose a hidden kind.
- **Flow and random residual cannot be told apart** in what they gain.
- **New side effect:** codes that point outside the category are followed more freely. Near *screwdriver or wrench*, most of them now give whole pliers.

[Protocol](../experiments/krea2-weakened-codes.md). One run, 292 s of GPU time with loading (4.9 of 6 minutes). The runner stopped at its limit with **32 of 36 images**. Exact codes and anchor are complete. Flow and random residual miss two images each, all of *a military hat*. No training, no new text. 25 reserved categories stay unread.

## Is the comparison clean?

| Check | Result |
|---|---|
| Difference between the two images of a pair | Gain 1/256 on the category and comma tokens, for image rows. Codes, states, noise and settings are the same |
| Tokens | All parts of the category phrase and its comma, checked for each prompt |
| Added identity rows | Without the bias equal to the saved ones |
| Gain 1 against full strength; refiner output | 0; 0 |
| First velocity with gain 1/256 | Changes by 15 to 89% |

All 80 images (32 new, 36 earlier with codes, 12 earlier generic) were shuffled and labeled again. Labels were published before the key. **The labels published earlier are unchanged.** They found 2 of 8 exact kinds at full strength. The new labels of the same images find 4 (second set 3). The control counts recovery against the new ones, so a more generous reader of the old images makes it harder to pass.

## Exact codes

| Kind | Asked kind recognizable, full → weak | Change |
|---|---|---|
| condenser | yes → yes | – |
| **volumetric flask** | partly → **yes** | Side arm gone |
| **monkey wrench** | partly → **yes** | Screwdriver handle gone, whole pipe wrench |
| lug wrench | no → partly | Screwdriver gone, but an invented bent tool |
| juggling ball | yes → yes (second set: partly → yes) | Stick gone |
| rola bola | no → no | A painted ball both times |
| kepi | yes → yes | – |
| bearskin | yes → yes | Visor gone |

| Of 8, independent labels (second set) | Full | Weak |
|---|---:|---:|
| Asked kind recognizable | 4 (3) | **6 (6)** |
| **Strict identity:** named without help | 1 (2) | 2 (4) |
| **Correct form** of the asked kind | 2 (1) | 3 (2) |
| Valid specific image | 3 (2) | 4 (5) |
| No hybrid | 5 (4) | 7 (8) |

Recognizable is much more than strictly named or correct in form. The same eight kinds with full text and a complete mask gave 5 of 8 in an [earlier test](krea2-mask-images.md). So the codes are not visibly behind the text here, on one seed.

## Paired changes

Independent labels, second set in brackets. *Gained* and *lost* count pairs.

| | Exact, 8 | Anchor, 4 | Flow, 10 | Random, 10 |
|---|---:|---:|---:|---:|
| Valid, full → weak | 3 → 4 (2 → 5) | 1 → 0 (0 → 0) | **3 → 3 (3 → 3)** | 0 → 2 (1 → 1) |
| Invalid → valid | 2 (3) | 0 (0) | 1 (1) | 2 (1) |
| Valid → invalid | 1 (0) | 1 (0) | 1 (1) | 0 (1) |
| Asked kind recognizable | 4 → 6 (3 → 6) | 0 → 0 (0 → 0) | **0 → 0 (0 → 0)** | 1 → 2 (0 → 2) |
| Asked kind with correct form | 2 → 3 (1 → 2) | 0 → 0 (0 → 0) | 0 → 0 (0 → 0) | 0 → 0 (0 → 0) |
| Right category | 6 → 5 (8 → 7) | 3 → 2 (3 → 2) | **5 → 3 (7 → 5)** | 5 → 3 (5 → 5) |
| No hybrid | 5 → 7 (4 → 8) | 2 → 2 (1 → 1) | 10 → 9 (8 → 9) | 7 → 10 (5 → 10) |
| Not invented | 6 → 7 (6 → 7) | 2 → 0 (1 → 1) | 6 → 6 (6 → 6) | 2 → 4 (2 → 6) |
| No structural defect | 5 → 5 (5 → 7) | 0 → 1 (4 → 3) | 3 → 3 (6 → 6) | 1 → 5 (5 → 7) |

For anchor, flow and random residual, the *asked kind* is the nearest neutral reference of the code. **With the weakened category, the rendered identity and this reference clearly agree in no anchor or flow image and in 2 of 10 random ones** (slip joint pliers, steel helmet). Neither counts as a valid image. The reference is therefore a poor forecast of the picture for codes between kinds.

**Does weakening help the learned direction more than a random one? Not shown.** The net gain of valid images is 0 against 2 (second set 0 against 0). Random codes lose more hybrids, because they had more of them. In the second set, the missing images could still turn the fixed rule in favor of the flow, although its gain in the ten finished pairs is 0.

**Does weakening expose what the anchor holds? No, in these four images.** The nearest kind of the anchor is valid in 85% of unseen categories, but the picture does not become that kind.

## At the anchor's own noise

Only images with seed 2111, one per category and source.

| Valid images of 4 | Full | Weak |
|---|---:|---:|
| Anchor | 1 (0) | 0 (0) |
| Flow, draw 0 | 1 (1) | 1 (1) |
| Random residual, draw 0 | 0 (0) | 2 (1) |
| Generic prompt | 2 (2) | not drawn |

## Diversity, apart

Different valid kinds in three draws, as mean of the **three complete categories**. *A military hat* is left out, because its weak rows have one draw. The anchor has one draw and does not belong here.

| | Generic, full | Flow, full | Flow, weak | Random, full | Random, weak |
|---|---:|---:|---:|---:|---:|
| Different valid kinds | **1.3 (1.0)** | 0.7 (0.7) | 0.7 (0.7) | 0 (0.3) | 0.7 (0.3) |

**No selector source beats the generic prompt**, at either strength. The generic prompt with a weakened category was not drawn.

## What this means

**A failed control does not show that the reader is the limit.** Text rows that read the category, the refiner, the model's knowledge of lug wrench and rola bola, and the double categories (*screwdriver or wrench*, *juggling or balancing*) stay possible.

**Leading explanation, not proven: two separate faults.**

1. *Integration.* The full category pulls a clear code toward a mixture. Weakening removes much of that.
2. *Selection.* The selector codes lie between kinds. Exact codes have a ratio of 0.48 to 0.74 between the distances to the nearest and second nearest reference. Selector codes have 0.92 to 1.0. Weakening the category cannot make such a code clear.

For it: the same operation helps the clear codes, and leaves the valid count of flow and anchor where it was. Against certainty: exact codes also differ from the others in where they come from, and one seed per exact code is few.

**The category words also protect.** With them weakened, the code alone must hold the category. Three of ten flow codes already lay near pliers. The full category hid part of this.

## Architecture, considered again

| Question | Answer from the evidence |
|---|---|
| **Can anchor + weakened category + simple randomness replace the learned flow?** | **Not as it is.** Anchor 0 of 4 valid, with a random residual 2 (1) of 10. But the flow has not earned its place either: 3 of 10, no more than at full strength, and fewer valid kinds than the generic prompt |
| What stays of the anchor? | It finds the right region without a list. It is the simplest start point for any later mechanism |
| What is missing? | A step that turns a point between kinds into **one** kind, also for categories never trained. Neither noise nor the flows do that |
| **Did the training objectives assume a fully active category?** | **Not in the loss.** It compares codes with codes, and no image model takes part. The assumption entered in three other places: in the image tests, in the expectation that the category words would hold the category, and in the judgment that a code near a valid kind is good enough |
| Consequence for the next objective | Clarity and category must both be in the code itself, and both must be measured on unseen categories before any image |
| Were earlier image verdicts wrong? | They stay. But they measured selector *and* mixing together. Later selector images need a full and a weakened category, with exact codes beside them |

**Selection and conditioning integration stay two research questions.** Exact codes are given answers. Their gain shows integration and says nothing about autonomous selection.

## Recommendation

**Stop drawing the present selector codes, and stop training conditional flows of this form. Test once, without images, whether the missing step can be learned at all.** Done: [result](krea2-restoration.md). It cannot, in this form.

- **Question:** can one small network, *without* the prompt or the category as input, restore a clear kind from an unclear code, for kinds and categories it never saw?
- **Setup:** the stored neutral references, split by category. Input is a real code with noise, at levels up to the real distance of the anchor from its nearest kind. Comparison: the untouched input, linear shrinkage, and the nearest *training* kind, which shows memory. Then the same network on anchor + noise in the used unseen categories.
- **Cost:** about 5 GPU minutes at most. No images, no download, no new text.

| Outcome | Next |
|---|---|
| Unseen kinds become clear (ratio at most 0.74) and stay the right kind, better than all comparisons | Anchor + simple randomness + this step replaces the flow. Then images with the weakened category |
| Only trained kinds become clear | The network remembers kinds. **Give up free points in this code space as the source of new kinds**, and move the choice into the frozen encoder or image model, which already know them |
| Nothing becomes clear | The same, and the code space itself is in doubt |

The earlier flows failed this kind of test on unseen categories, but they saw the prompt and were trained to choose. [That result](krea2-clean-code.md) makes the second outcome more likely. The test is still worth its price, because it decides whether this line of selectors ends.

**Weakening the category goes on beside it, with explicit names.** That evidence does not depend on a selector.

## Limits

- Four categories, used before, two of them with *or*. One seed for each exact code and anchor. Differences of one to three images are not evidence for a rate.
- 32 of 36 images. The missing ones concern only *a military hat*, the easiest category.
- The raters' surroundings held background about the project, and one noted that it knew of the weakening and of the missing images. No link between an image and its condition was visible. The author knew some earlier images, so the second set is not blind to them.
- The run used the project's own code. It does not validate any ComfyUI node.

Files: [`results/krea2-weakened-codes/`](../../results/krea2-weakened-codes/) with labels, key, `score.json` and `score-second.json`. In both score files, the means under `three draws` count one draw for the weak rows of *a military hat* and are too low. The table above leaves this category out.
