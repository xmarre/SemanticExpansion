# Rebuilt states of 20 unseen names in five categories, Krea 2 Turbo

**Result: the exact states show their target in 11 of 20 images. The states rebuilt from 512 values show it in 6 of these 11, and in 6 of all 20.** Below the candidate limit (ratio 0.75) the rule succeeds for 5 of 6 names, above it for 1 of 5.

**No fixed verdict applies.** The [protocol](../experiments/krea2-rebuilt-states-wide.md) needs 12 usable names, and there are 11. All statements about the limit are therefore counts. They agree with the limit and do not prove it.

**The two missing controls are decided.** The trained constructor draws the right plant in 0 of 6 images also with its own closing rows. Exact states with a doubled token draw it in 4 of 4. The constructor's earlier failure was not made by the test.

The kind was given in every arm. The choice of a kind from a generic prompt was **not** tested. Data: [`results/krea2-rebuilt-states-wide/`](../../results/krea2-rebuilt-states-wide/).

## Images

![Generic, exact and rebuilt image for each of the 20 names](../../results/krea2-rebuilt-states-wide/sheet.jpg)

The number beside a name is the ratio stored in the plan. The table uses the ratio of the states that were placed. `C` confirmed, `P` probable, `A` ambiguous, `–` absent.

| Category | Name | Ratio | Tokens | Exact | Rebuilt | What the rebuilt image shows, if not confirmed |
|---|---|---:|---:|:-:|:-:|---|
| column | twisted column | 0.47 | 2 | C | C | |
| | caryatid | 0.68 | 4 | C | C | |
| | Corinthian column | 0.81 | 4 | C | – | Ionic column |
| | Ionic column | 0.93 | 3 | C | – | Tuscan or Doric column |
| coral | leather coral | 0.53 | 2 | P | – | brain-coral-like dome |
| | sea whip | 0.58 | 2 | A | A | richly branched sea rod |
| | organ pipe coral | 0.79 | 3 | – | – | staghorn coral (exact: dome of brown lobes) |
| | elkhorn coral | 0.87 | 4 | C | – | staghorn-like coral |
| food container | milk jug | 0.49 | 2 | C | C | |
| | ketchup bottle | 0.62 | 3 | C | P | red sauce in a glass bottle without a label |
| | sardine tin | 0.84 | 4 | C | C | |
| | butter crock | 0.88 | 3 | C | P | crock without visible butter |
| dancewear | leotard | 0.41 | 3 | C | C | |
| | pointe shoe | 0.70 | 3 | C | C | |
| | ballet slipper | 0.77 | 3 | – | – | pointe shoe, in both arms |
| | dance sneaker | 0.86 | 3 | A | P | common sneaker |
| fire safety | pull station | 0.54 | 2 | P | A | wall box with a dial |
| | strobe light | 0.57 | 3 | P | P | beacon with a colored dome, in both arms |
| | sprinkler system | 0.77 | 3 | A | A | pipe valve, in both arms |
| | foam extinguisher | 0.95 | 3 | P | P | extinguisher without a sign of foam, in both arms |

## Separate values

| Value | Confirmed | Confirmed or probable |
|---|---:|---:|
| Exact success | 11 of 20 (34 to 74%) | 15 of 20 (53 to 89%) |
| Reconstruction, of all names | 6 of 20 (15 to 52%) | 11 of 20 (34 to 74%) |
| **Reconstruction, where exact works** | **6 of 11 (28 to 79%)** | 10 of 15 (42 to 85%) |
| The same without targets that the generic image shows | 6 of 11 | 10 of 14 (45 to 88%) |
| Generic image shows the target | 0 of 20 | 1 of 20 (leather coral) |
| Pairs: both / only exact / only rebuilt / neither | 6 / 5 / 0 / 9 | 10 / 5 / 1 / 4 |

*95% intervals. They cover the choice of names, not the choice of seeds: every name has one seed, so nothing here tells how stable a name is over seeds.*

| Other value, of 20 | Exact | Rebuilt |
|---|---:|---:|
| Shows a different kind of the category | 1 | 6 |
| Right category, kind not decided | 5 | 5 |
| Correct form of the object / partly wrong / not judgeable | 15 / 4 / 1 | 16 / 3 / 1 |
| Hybrid | 2 | 1 |
| Invented form | 2 | 3 |
| Good technical quality | 20 | 20 |
| Background, light and style against the generic image: kept / partly / replaced | 9 / 10 / 1 | 10 / 10 / 0 |

*The different kinds are the pointe shoe for "ballet slipper" in both arms and, for the rule, Ionic for Corinthian, Tuscan for Ionic, staghorn for elkhorn and for organ pipe, and a brain-coral-like dome for leather coral. The stored field `identity` says `target` where the image shows another target of the list.*

**Reading**

1. **More targets are lost before the reconstruction than by it.** Nine names are not confirmed even with the exact state. The rule loses five more. Part of the nine is a limit of the label, not of the model: foam cannot be seen on most extinguishers. For ballet slipper, sprinkler system and organ pipe coral the image itself is wrong.
2. **A miss of the rule is mostly a more common sibling, not a broken image.** Corinthian becomes Ionic, Ionic becomes Doric, elkhorn becomes staghorn. Rebuilt images are not more often hybrid, malformed or of low quality.
3. **This pull matters for the goal.** One image of a common sibling is valid. A selector that depends on this rule would still give fewer different kinds than its codes contain.

## The candidate limit

Names whose exact image shows the target:

| | Confirmed | Confirmed or probable |
|---|---:|---:|
| Ratio at most 0.75 | 5 of 6 (44 to 97%) | 7 of 9 (45 to 94%) |
| Ratio above 0.75 | 1 of 5 (4 to 62%) | 3 of 6 (19 to 81%) |
| One-sided exact test | p = 0.067 | p = 0.29 |

**0.75 stays a candidate.** It was set before these images and no other value was fitted. The counts are at the edge: one more usable name could have given the fixed verdict or prevented it.

**Between categories:** both sides are filled for two categories only. Columns: 2 of 2 below, 0 of 2 above. Food containers: 1 of 2 and 1 of 2. Dancewear and corals have names on one side only, fire safety devices have none. A transfer between categories is neither shown nor refuted.

### Other forecasts, exploratory

Chance that a success has the lower value, for the 11 usable names. 0.5 is no forecast.

| Value | Area | p |
|---|---:|---:|
| **Ratio** nearest to next kind | 0.87 | 0.054 |
| Distance to the right kind | 0.70 | 0.33 |
| Error in the 512 main directions | 0.70 | 0.33 |
| Relative error | 0.63 | 0.54 |
| Number of tokens | 0.63 | 0.62 |
| Nearest name is right | – | true for all 20, no contrast |

- The ratio is the strongest, but no value passes 0.05, and six were tested. With probable labels all are between 0.50 and 0.64.
- The absolute error says less than the position between two kinds. Sardine tin has the largest distance of all names (0.55) and works. Ionic column has a smaller one (0.47) and does not.
- **Domain**, confirmed, rebuilt where exact works: buildings 2 of 4, household objects 2 of 4, clothing 2 of 2, living things 0 of 1, fire safety none usable. Too few for a statement.

## From the sample to all names

The sample is stratified. Half of its names lie above the limit, against 20% of the unseen names. The raw shares are therefore no success rate for unseen names.

| Weighted by the share of each band | Exact | Rebuilt, all names | Rebuilt, where exact works |
|---|---:|---:|---:|
| All unseen names | 58% (32 to 82) | 41% (16 to 66) | **70% (46 to 92)** |
| Usable categories only | 57% (32 to 80) | 39% (15 to 63) | 67% (45 to 90) |

These values assume that five categories, chosen because their kinds can be judged by eye, stand for all. That is not tested. Bands have two or three usable names, so a weighted share rests on very few images. For a band in which all names succeed or all fail, drawing names again gives no spread; the intervals are too narrow.

## Controls

![Controls beside the images of the first test](../../results/krea2-rebuilt-states-wide/controls.jpg)

| Arm | Coneflower | Clover | Ragged robin | Sum | Fixed reading |
|---|---:|---:|---:|---:|---|
| Constructor with its own closing rows | 0 of 2 | 0 of 2 | 0 of 2 | **0 of 6** | It fails in its own form too |
| Exact states, first token doubled | – | 2 of 2 | 2 of 2 | **4 of 4** | A doubled token does no visible harm |

- The closing rows change almost nothing: black-eyed Susan again for the coneflower, and the same unclear purple and white flowers.
- This removes two of the four explanations of the [first test](krea2-rebuilt-states.md). Left are an error in directions that no present measure sees, and the wrong row lengths. The rows of the rule are also too short and work, so the first is better supported.
- It refutes this trained constructor and its loss. It does not refute every constructor with a second encoder pass.

## The rule is told the number of tokens

**This is an advantage that no runtime selector may have.** The rule has one linear map for each token count and gets the true count of the known name. The constructor always writes four rows and gets nothing.

- A linear forecast of the count from the same 512 values is right for 72% (near) and 77% (far) of the unseen names, against 48% and 51% for the most frequent count. It is off by at most one for 97%.
- For the 20 names of this test it is right for only 10. Rare counts are common here.
- No image was made with a forecast count. **The success rates above are therefore an upper reading of what the rule reaches without the name.**
- 4 of 4 with doubled exact rows shows that one row too many is harmless for an *exact* state of these two plants. A fixed number of rows is thus possible in principle. It is not shown for rebuilt states.

## Consequences

1. **Reconstruction is not shown to be the main obstacle.** The wider images do not justify more work on the constructor first. By weight, 80% of the unseen names lie below the candidate limit, where 5 of 6 names worked.
2. **The present selector's codes lie where the rule fails.** Their median ratio is 0.98. A choice that lands between two kinds gives a common sibling or a mixture, whatever the constructor.
3. **The next open question is the choice** from the original prompt and a seed: [integrated assessment and proposed experiment](../architecture/selection-assessment.md).
4. **An image test of a selector needs an exact arm.** Without it, a kind that the image model does not show counts against the selector.

## Run and limits

- One process: 431.2 s of the 12 minutes with loading. 55 images, no failures. Peak 56.4 GB allocated. Krea 2 Turbo BF16, FP8 text encoder expanded to bfloat16.
- **Blinding was partial.** The labeler is the language model that designed the test and knew the targets and the hypotheses. Pairs of one name are easy to recognize. Labels and second pass were committed before the key was opened. No person checked them.
- Several targets were hard to confirm by eye. A person could move single labels, and with one more usable name the minimum of 12 would be met. The labels stay as they were given.
- One rule, one trained constructor, one seed for each name.

## Reproduce

`python -m semantic_expansion.slots.rebuilt_wide` with `select`, `prepare`, `run`, `pack`, `pairs` and `score`. `score` needs only the committed files `labels.jsonl`, `key.json` and `forecast.json`.
