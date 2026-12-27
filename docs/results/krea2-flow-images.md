# What Krea 2 Turbo draws from the saved flow codes

**The semantic code controls the picture. It does not raise the share of valid specific kinds over the generic prompt.** The same code gives the same valid kind under two diffusion seeds more often than shuffled codes do. New valid kinds appear in one of four categories.

**Later control: the [reader keeps exact kinds, and the match with the nearest trained kind is not supported](krea2-reader-control.md). States of wrong kinds also give valid pictures in 5 of 10 cases, so the validity rate below is weak evidence of a right choice.**

**Status: exploratory, one run, 60 images, 6.9 of 12 GPU minutes with loading.** Four unseen categories. Protocol, fixed before the first image: [krea2-flow-images.md](../experiments/krea2-flow-images.md). Data: [`results/krea2-flow-images`](../../results/krea2-flow-images).

![Generic prompt, three flow codes and the linear map under the same two diffusion seeds](../../results/krea2-flow-images/sheet.jpg)

## Fixed questions

| Question | Verdict | Evidence |
|---|---|---|
| 1. One valid kind | **Yes** | 14 of 24 flow images, 12 needed |
| 2. The code decides | **Yes** | 6 of 12 codes repeat their kind, 3.0 expected after shuffling, p = 0.012 |
| 3a. Better than the generic prompt | **No** | More distinct kinds and a new kind in 1 of 4 categories |
| 3b. Better than the linear map | **Yes** | A kind that the linear map does not show in 4 of 4 categories, 14 of 24 against 2 of 8 counted images |

**Limits of these verdicts**

- They depend on labels at the level *probable*. With confirmed labels only, 2 of 24 flow images count, 1 of 12 codes repeats its kind (p = 0.33), and questions 1 and 2 become *no*. Only 3 of 8 exact images are confirmed, so this level is strict for every arm.
- Question 2 also counts "one code gives the usual kind, another gives no valid kind". In the snake category the whole agreement has this form. In the bee category two codes give the usual kind and the third gives a wasp nest.
- Question 3b rests on 8 images of the linear map. In three categories, the kinds that it lacks are kinds that the generic prompt shows.

## Separate outcomes

| Outcome | Flow | Linear map | Generic | Exact |
|---|---:|---:|---:|---:|
| Images | 24 | 8 | 20 | 8 |
| Correct category (*partly* does not count) | 17 | 8 | 15 | 8 |
| One valid specific kind | 14 (58%) | 2 (25%) | 13 (65%) | 7 (88%) |
| The same, confirmed only | 2 | 0 | 5 | 3 |
| Of these outside the inventory | 7 | 0 | 3 | 1 |
| Hybrid | 3 | 2 | 1 | 1 |
| Invented form | 4 | 2 | 3 | 1 |
| Morphology partly wrong | 13 | 2 | 5 | 2 |
| Image quality good | 24 | 7 | 20 | 8 |
| Scene against the generic image with the same noise: kept / partly / replaced | 11 / 11 / 2 | 5 / 1 / 2 | – | 5 / 1 / 2 |

Hybrid and invented can apply to the same image. On the two matched seeds alone, the generic prompt has 5 of 8 counted images.

**Distinct and new kinds**

| Category | Usual kind of the generic prompt | Flow images with it | Distinct kinds in three images, flow / generic | New kinds of the flow |
|---|---|---:|---:|---|
| a harmless snake | bull snake (2 of 5) | 2 of 6 | 1.0 / 0.9 | none |
| a tractor or field vehicle | row-crop tractor (3 of 5) | 3 of 6 | 1.5 / 2.2 | none |
| a puppet | muppet (5 of 5) | **0 of 6** | **2.0 / 1.0** | **marionette, felt mouth puppet** |
| a bee dwelling | nest hole in wood (1 of 5) | 4 of 6 | 1.0 / 0.6 | none |

The puppet category shows the intended effect: the dominant kind disappears, and two other kinds appear, each under both diffusion seeds. Four categories do not show how often this happens.

**Agreement**

| Pairs of flow images | Same valid kind |
|---|---:|
| Same code, two diffusion seeds | 6 of 12 |
| Two codes, same diffusion seed | 3 of 24 |
| Two codes, two diffusion seeds | 3 of 24 |

*Exploratory, added before the key was opened:* a coarse description of each picture (`look`), without a judgment on validity. The same code repeats it in 11 of 12 cases, 5.7 expected after shuffling (p = 0.006). The five generic puppets also share one description. A repeated picture therefore shows control by the conditioning and not by itself a correct choice.

## Do the state measures forecast the picture?

All 12 codes are unclear by geometry: the ratio of the rebuilt state is 0.89 to 1.00.

| Outcome of a code | Codes |
|---|---:|
| One valid kind, repeated | 6 |
| A valid kind for each diffusion seed | 1 |
| Mixture or invented form | 2 |
| No clear kind | 3 |

- **An unclear state is not an automatic visual failure.** Seven of 12 codes give valid kinds in both images. The ratio has almost no spread here, so this run cannot test it as a forecast within this range.
- **It is no free choice among valid kinds either.** Four of the six repeated codes give the usual kind of the generic prompt. Only two codes give a repeated kind that the generic prompt lacks.
- The nearest kind is never the drawn kind. For all 12 codes, it is a trained kind outside the category, before and after the reader. The two spaces name the same kind for only 5 of 12 codes, so the kind after the reader is not necessarily the one that the flow selected. The kinds named below are those after the reader.
- *Hypothesis, formed after the key was opened:* the picture combines the category with content of the nearest trained kind. Tractor codes nearest to *hay rake*, *seed drill* and *disc harrow* show tractors with wide tillage implements. The bee code nearest to *wool carder bee* shows yellow and black insects on a paper comb. Codes nearest to *porcelain doll* show doll-like figures. The snake codes (*common krait*, *green mamba*) do not fit well. The match was not judged blind. **The later blind assignment did not support it.**

## Limits

- 12 codes in four categories. The linear map has one code in each category.
- **The reader has not been tested in images with exact codes.** An error of the flow arm can come from the selector or from the reader. The exact images test only the path behind the reader. Six of 8 show their target, among them *bumblebee box* as a wooden nest box; *flow hive* and *grain truck* do not.
- The labeler is the language model that designed the test. It did not see arm, code or seed. It knew the names of the exact states.
- In the bee category, the insect often fills the picture and the dwelling is only partly visible. All 5 generic images have this defect.
- *Row-crop tractor* stands for every modern cab tractor. Towed implements are not counted as kinds.

## Checkpoint of the flow selector

The tested codes come from the selector at step 1,000 of 16,000. The run selected it on development categories by the share of codes whose nearest kind is in the category.

| Step | Nearest kind in the category | Clear codes | Clear and valid |
|---:|---:|---:|---:|
| 500 | 0.110 | 0 | 0 |
| **1,000** | **0.111** | 0.001 | 0 |
| 2,000 | 0.104 | 0.002 | 0 |
| 4,000 | 0.092 | 0.004 | 0 |
| 8,000 | 0.092 | 0.011 | 0.002 |
| 12,000 | 0.095 | 0.025 | 0.003 |
| 16,000 | 0.086 | 0.027 | 0.003 |

- Commitment rises with training, while the match with the category falls. Clear codes are therefore mostly clear for a wrong kind.
- **The final selector was not kept.** Only the selected checkpoint and the codes drawn from it exist. Later steps were measured on development categories only. No statement is possible about training categories, unseen categories or images from the final selector.
- The comparison code now keeps the selected and the final checkpoint and measures trained categories as well.

## Which step limits the result?

| Candidate | Evidence from this run | Reading |
|---|---|---|
| Diffusion-dependent realization | 11 of 12 codes repeat their coarse picture | Not the main limit |
| Identity commitment | 7 of 12 codes give valid kinds in both images although their states are unclear; 2 give mixtures | Contributes, less than the state measures suggested |
| Semantic selection | All codes are nearest to trained kinds outside the category; 58% valid kinds, no gain over the generic prompt | **Leading explanation** |
| Generalization beyond training identities | The same finding: outputs stay near trained kinds | **Same error, probable origin** |
| Representation reconstruction | Reader with exact codes not tested in images | **Open here.** Later tested: exact kinds pass |
| Evaluation methodology | Verdicts change with the label level | Limits the size of every claim |

The fixed table of the protocol names "clarity limit too strict, more categories next" for *valid kinds and the code decides*. The first half holds. More categories alone would not separate selector and reader, and the comparison with the generic prompt failed. The next step below therefore differs from the table.

## Smallest decisive next experiment

**Done: [result](krea2-reader-control.md).** The proposal was: 18 images, about 2.5 minutes, limit 5 minutes. Same four prompts, diffusion seed 2111, no training.

1. **Reader control, 8 images:** exact codes of the eight names above, passed through the reader. The exact-state images exist already.
2. **Neighbor control, 10 images:** exact states of the ten trained kinds that lie nearest to the flow codes, after the same category prompts.

| Result | Meaning | Next |
|---|---|---|
| Part 1 keeps at least 5 of the 6 kinds that exact states show | The reader works. The selector is the limit | Train the selector for choices inside the category |
| Part 1 keeps at most 2 | The reader changes the kind. Flow images say little about the selector | Improve the reader first |
| 3 or 4 | Undecided | Report without a new selector |
| Part 2 matches the pictures of the flow codes in a blind assignment above chance | The selector retrieves trained neighbors | Generalization of the selector is the target |
| No match above chance | The neighbor explanation is wrong | The codes are mixtures; commitment returns as the target |

## Reproduce

```
python -m semantic_expansion.slots.flow_images score \
  --labels results/krea2-flow-images/labels.jsonl \
  --key results/krea2-flow-images/key.json \
  --geometry results/krea2-flow-images/geometry.json
```

- `blind_labels.jsonl` was published in `afd9f47`, `blind_scenes.jsonl` in `3306ed8` and the key in `e7a86e8`. The hash of the key was published with the images. `labels.jsonl` joins the two label files.
- 415.5 s with loading, about 6 s per image, 51.9 GB peak allocation. Stored states read again differ by 0.4 to 1.4%, limit 5%.
