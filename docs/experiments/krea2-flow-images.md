# Protocol: what does Krea 2 Turbo draw from the saved codes of the flow selector?

**Status: done, [result](../results/krea2-flow-images.md). The text below was fixed before the first image.** Plan: [`flow-images.json`](../../experiments/flow-images.json). Code: `semantic_expansion/slots/flow_images.py`. Exploratory. One run, 60 images, at most 12 GPU minutes with loading. No training.

## Questions

The flow selector finds the category, but its codes lie between kinds by all state measures ([result](../results/krea2-selector-comparison.md)). No image has tested such codes.

1. Does the image model turn such a code into one valid specific kind?
2. Does the **code** decide the kind, or the image seed?
3. Is the flow better than the generic prompt? Is it better than the linear map, which has no choice?
4. Do the state measures forecast what appears?

## Images

| For each of four unseen categories | Images | Image seeds |
|---|---:|---|
| Flow, semantic seeds 0, 1 and 2, the same rows under both image seeds | 6 | 2111, 2112 |
| Linear map, its one code | 2 | 2111, 2112 |
| Generic prompt | 5 | 2111 to 2115 |
| Exact states of two listed names | 2 | 2111 |

- Rows stand directly behind the projector of the text fusion, after `<prompt>,`. Closing rows come from the prompt alone. Images of one category and seed share their noise.
- **Flow and linear map use the same reader**, the one that was trained with the flow. It writes four rows. The two arms therefore differ in the code only.
- Krea 2 Turbo, BF16, 1024×1024, 8 steps, guidance 0, `mu` 1.15.
- The encoder reads the eight exact names again before the images. The run stops if a stored state differs by more than 5%.

## Choice of categories, codes and names

`flow_images select` repeats it from committed files. **No measurement of a flow output is used.**

1. Pool: the categories whose kinds a picture can decide, fixed for the [earlier image test](krea2-rebuilt-states-wide.md), without the five that were drawn there.
2. By hash: two near and two far categories from four domains. Two listed names in each for the exact states, also by hash.
3. Codes: the first three evaluation seeds of the saved codes.

| Category | Domain | Exact states |
|---|---|---|
| a harmless snake (near) | Living things | corn snake, milk snake |
| a tractor or field vehicle (near) | Tools and machines | hay loader, grain truck |
| a puppet (far) | Culture and buildings | muppet, bunraku doll |
| a bee dwelling (far) | Natural structures | flow hive, bumblebee box |

The author had seen the nearest kinds of some flow codes for these categories in a table. The hash rule was used once and not repeated.

## Labels

Copies are shuffled, reduced and renamed. The labeler gets the category of each image and no arm, code or seed. **The labels are committed before the key is opened.**

| Field | Values |
|---|---|
| `in_category` | `yes`, `partly`, `no` |
| `identity` | Free name of the most specific kind that the image supports, chosen without the lists. One spelling for one kind. `null` if only the category is visible |
| `level` | `confirmed` (the visible marks decide the kind), `probable`, `ambiguous`, `absent` |
| `valid` | A real kind of this category, **also outside every list** |
| `listed` | The kind stands in the list of the category. Filled in after all identities |
| `hybrid`, `invented` | Marks of two nameable kinds; a form that no real kind has |
| `morphology` | `correct`, `partly_wrong`, `not_judgeable` |
| `quality` | `good`, `reduced`, `damaged` |
| `scene` (second pass, beside the generic image with the same noise) | `kept`, `partly`, `replaced` for background, light and style |

**A specific kind is counted** if the level is confirmed or probable, it is valid, and the image is neither hybrid nor invented. All values are repeated with confirmed labels only. Kinds must be finer than the prompt: "snake" or "puppet" does not count, "corn snake" or "marionette" does.

**Limits of the blinding:** the labeler is the language model that designed the test. It knows the names of the exact states and has an idea of the nearest kinds of the codes.

## Analysis, fixed

| Value | Definition |
|---|---|
| Agreement for the same code | Both image seeds show the same counted kind, 12 codes |
| Agreement for different codes | Two codes under one image seed, and under two |
| **Test of the code** | Within each category, the codes of the second image seed are shuffled in all orders. One-sided p. **A kind that appears for every code agrees as often after shuffling and adds nothing** |
| Usual kind | The most frequent counted kind of the five generic images. Its share in the flow images |
| Distinct kinds in three images | Flow: three codes under one image seed. Generic: mean over all sets of three |
| New kinds | Counted kinds of the flow that no generic image of the category shows. The same against the linear map |

| Question | Yes | No | Else |
|---|---|---|---|
| 1. One valid kind | At least 12 of 24 flow images | At most 6 | Undecided |
| 2. The code decides | p < 0.05 | Fewer than 3 of 12 codes agree | Undecided |
| 3a. Better than generic | More distinct kinds in three images *and* a new kind, in at least 3 of 4 categories | In at most 1 category | Undecided |
| 3b. Better than the linear map | A kind that the linear map does not show in at least 3 categories, *and* at least as many counted images per image | In at most 1 category, or clearly fewer counted images (by 25 points) | Undecided |

**Each code gets one outcome:** one kind repeated; a kind for each image seed; mixture or invented form; no clear kind. Beside it stand the ratios of the code and of the state, the nearest kind, and whether the picture shows this kind.

| Pattern | Bottleneck |
|---|---|
| Kinds are valid, and the code decides | The clarity limit is too strict. Selection works better than the states suggest. Next: more categories |
| Kinds are valid, but the image seed decides | The code gives a region. Diffusion-dependent realization |
| Mixtures or invented forms | Commitment |
| The usual kind everywhere | The code hardly reaches the image, or it points to the center of the category |
| Exact states fail as well | Reconstruction or the evaluation limits the reading |

**Limits:** 12 codes in four categories. The reader is not tested in images with *exact* codes, so a failure of the flow can come from the reader as well. Exact states test only the path behind the reader. Listed kinds do not say what training saw in the image model. The images are a screen and no confirmation.
