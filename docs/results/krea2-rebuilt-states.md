# Krea 2 Turbo draws unseen plants from rebuilt states, but not from the trained constructor

**Result: directly rebuilt states draw the right plant in 5 of 6 images from the complete input and in 4 of 6 from 512 values. The trained constructor draws it in 0 of 6.** Exact states reach 6 of 6, and so do exact states with a random error as large as that of the 512-value rule. The generic prompt draws none of the plants.

By the [fixed rules](../experiments/krea2-rebuilt-states.md), the constructor "does not draw" the plants, and the 512-value rule is **undecided**. The rules therefore rank route B neither above nor below route A.

**The recommended follow-up is done: [20 names in five categories](krea2-rebuilt-states-wide.md).** The constructor also fails with its own closing rows (0 of 6), and doubled exact rows do no harm (4 of 4). The rule succeeds for 6 of 11 names that the exact state shows, 5 of 6 below the candidate limit.

Exploratory: one category, three plants that can be judged, two seeds, 42 images. The kind was given in every arm. Choosing a kind from a generic prompt and diversity were **not** tested. Data: [`results/krea2-rebuilt-states/`](../../results/krea2-rebuilt-states/).

## Images

![One row for each plant and seed, one column for each arm](../../results/krea2-rebuilt-states/sheet.jpg)

`C` confirmed, `P` probable, `A` ambiguous, `–` absent, for the plant of the row. First seed 2108, then 2109.

| Plant | `exact` | `rule-all` | `rule-512` | `rows-512` | `random` |
|---|---|---|---|---|---|
| purple coneflower | C C | P C | – – | – – | C C |
| red clover | C C | C C | C C | A – | C C |
| ragged robin | C C | C C | C C | A A | C C |
| **Confirmed, of 6** | **6** | **5** | **4** | **0** | **6** |
| Confirmed or probable | 6 | 6 | 4 | 0 | 6 |
| **Fixed reading** | draws it | draws it | **undecided** | **does not draw it** | draws it |
| prairie smoke, left out | A A | A A | A A | – – | A A |

- `rule-all` and `rule-512` are route B: a closed-form rule writes the fused states. `rows-512` is route A: the trained constructor writes four input rows, and the encoder reads them.
- **Prairie smoke tells nothing.** Even its exact states give another flower. Whether Turbo draws it from the ordinary written prompt was not tested.
- **No arm draws another of the four plants.** Where the rule succeeds, the image therefore follows the code.
- `rule-512` draws a red or orange black-eyed Susan in place of the coneflower. `rows-512` draws a yellow one. The probable image of `rule-all` is a *white* coneflower: right genus, wrong color.
- `rows-512` keeps coarse features. Its flowers in place of ragged robin have the dark hairy calyx of a catchfly, but daisy-like or two-lobed petals.
- All 42 images are photographs of a meadow flower in good technical quality. Unclear or mixed flowers: 3 of 6 for `rows-512`, 1 of 6 for `rule-all` (malformed buds), none for the other three arms. For prairie smoke, all ten are unclear.
- Paired images: `rule-512` against `rows-512` 4 wins, 0 losses. `random` against `rows-512` 6 wins, 0 losses. These are descriptions. Two images of one plant are not independent.

## What the failures look like in the states

*Calculated after the images, on the CPU (`geometry.json`). A description, not a test.*

*Ratio*: distance to the nearest kind against the next one. 0 is exact, 1 is halfway. *Main directions*: the 512 directions of 2,560 with 74% of the variance of all name states.

| Plant | Arm | Right name nearest | Ratio | Error in main directions | Drawn |
|---|---|---|---:|---:|---:|
| coneflower | `rule-all` | yes | 0.96 | 63% | 1 (+1 probable) |
| | `rule-512` | **no** | 1.00 | 63% | 0 |
| | `rows-512` | yes | **0.67** | 63% | **0** |
| | `random` | yes | 0.62 | 20% | 2 |
| clover | `rule-all` | yes | 0.64 | 59% | 2 |
| | `rule-512` | yes | 0.73 | 60% | 2 |
| | `rows-512` | yes | **0.71** | 62% | **0** |
| | `random` | yes | 0.44 | 20% | 2 |
| robin | `rule-all` | yes | 0.39 | 53% | 2 |
| | `rule-512` | yes | 0.56 | 55% | 2 |
| | `rows-512` | yes | **0.71** | 61% | **0** |
| | `random` | yes | 0.25 | 20% | 2 |

1. **The one failure of the rule was visible in its state.** Its coneflower state lies between two kinds, and its nearest name is not the right one ("coneflower" here, black-eyed Susan in the earlier check, nearly equal). The plant was absent there, and present where the ratio was 0.73 or lower.
2. **For the constructor, the same measures are wrong.** Its states have the right nearest name and ratios of 0.67 to 0.71, similar to successful states of the rule. Their aligned distance is even *smaller* than that of `rule-512` for all four plants. The encoder reads them as "coneflower", "clover" and "ragged rabbit". The images still fail.
3. **A random error is a mild error.** It lies mostly where names hardly differ: only 20% of it is in the main directions, against 53% to 63% for the rule. Equal length is therefore not equal damage. This agrees with "the direction decides", but the fixed rule for this statement needs a clear failure of `rule-512` and is not met.

**Consequences for earlier results**

- The earlier strict limit (ratio 0.17) is **not necessary** for an image. States at 0.73 drew their plant.
- Distance, nearest name and the encoder's reading are **not sufficient**, and they cannot compare different constructors.
- For the rule alone, a ratio near 0.75 is a *candidate* limit. With 512 values, 79% of the unseen names in near and in far categories are below it and nearest to the right name (names of three or more tokens: 58% and 53%). This is a forecast from three plants and no measured success rate.

## Why does the constructor fail?

Not known. The test leaves these explanations, best supported first:

| Explanation | For | Against or open |
|---|---|---|
| Its error lies in directions that the image model uses and that no present measure sees | Fails for all plants with good geometry | Not measured directly |
| **The test removed its closing rows** | It was trained together with the five closing template rows after its rows. The test used those of the bare prompt in all arms | `exact` and the rule work without them, so the rows of a good state are enough. The constructor in its native form was not tested |
| One token stands twice | Clover and robin have three tokens, so two of the four rows stand for the first token | Coneflower has four tokens and no doubled one, and it fails too. No control with doubled *exact* rows was made |
| The loss ignores the length of a row | It compares angles only. Its rows are 4% to 30% too short | The rows of `rule-512` are up to 39% too short and work |

The second and third point are gaps of this test. The control with doubled exact rows was named earlier as necessary and is missing here. The result is therefore: **this constructor, with its rows placed alone, fails.** It does not refute route A.

## Revised assessment

1. **The way from a compact code to a picture of an unseen plant exists.** A linear rule from 512 values, without an encoder pass and without training on images, was enough for two of three plants. Until now this was open.
2. **The repair by the encoder is not confirmed.** It was the main reason for route A. The second pass made states that the encoder can partly read and that the image model did not draw.
3. **The missing part is still the choice.** The rule got the code of a known plant. The present selector gives codes between kinds (median ratio 0.98), and this is the region where the rule failed.
4. **Every later constructor needs a check in images**, or a loss that includes the image model.

### Ranking of the routes

The fixed rules give no ranking. This is a judgment from all evidence:

| Rank | Route | Change | Reason |
|---|---|---|---|
| 1 | **B. Direct fused states** | Lead is larger | Draws unseen plants. Cheapest to train and to run. Weak point: names of four or more tokens, and a code between two kinds |
| 2 | **A. Rows and a second pass** | Falls back | 0 of 6 in this form. Keep it as a reference until its closing rows are tested. No further training of this form |
| 3 | **C. Generated activation changes** | None | No new evidence |

### Ranking of the next steps

| Rank | Step | What it decides | Cost |
|---|---|---|---|
| 1 | **Wider image test of the rule, with the two missing controls** | Success rate of B, its limit, and whether the failure of A is an artifact | About 8 min of GPU time, no training |
| 2 | Structured code: a few levels choose, the rule fills in the detail | The main open fault, the choice. The limit of step 1 judges its codes | Training on stored states |
| 3 | A better direct constructor, with contrast between near kinds | Names of four or more tokens | Training on stored states |
| 4 | Images from a generic prompt and several seeds | The real goal: more kinds with intent and quality kept | After step 2 |

## Recommended next experiment

*Done. [Result](krea2-rebuilt-states-wide.md). The plan was:*

**Question:** for which share of unseen names does Krea 2 draw the right kind from 512 values, and does the ratio forecast it?

| Part | Images |
|---|---:|
| 20 unseen names from five categories, ratios from 0.3 to 1.0, one seed: exact states and `rule-512` | 40 |
| The five generic prompts | 5 |
| Constructor with its own closing rows: coneflower, clover, robin, two seeds | 6 |
| Exact states with the first token doubled: clover, robin, two seeds | 4 |

**55 images, about 8 min with loading. Suggested limit 12 min.** No training and no downloads.

| Result | Then |
|---|---|
| The rule draws at least 75% of the names below the limit | Build the structured code for B, and use the limit as its gate |
| It draws 25% or less | The three plants were lucky. A constructor needs a loss with the image model first |
| Between | Only the measured relation of ratio and success is used. A better direct constructor comes first |
| The constructor works with its closing rows | Route A returns as an equal candidate |

## Run and limits

- One process on commit `d798d43`: 368.6 s of the 12 minutes with loading. 42 images, no failures, no repetition. Peak 56.9 GB allocated. Krea 2 Turbo BF16, FP8 text encoder expanded to bfloat16.
- The encoder read the four names again before the images. Largest difference to the stored states: 0.7%.
- For three of the four plants, the two rules have similar errors (`rule-all` 0.20 to 0.25, `rule-512` 0.19 to 0.29). `rule-all` is therefore hardly a "small error" here.
- **Blinding was partial.** The labeler is the language model that designed the test. It knew the plants, the arms and the hypotheses, but not the arm of an image. Related images of one plant are easy to recognize as such. The labels were committed before the key was opened. No person checked them.
- Six images for each arm separate only large effects. 4 of 6 is compatible with a true rate from 22% to 96% (95% interval).
- One closed-form rule and one training stand for each route.
- **The rule was given the true number of tokens.** The constructor was not. A real design for route B must choose this number or fix it.

## Reproduce

`python -m semantic_expansion.slots.rebuilt` with `prepare`, `run`, `pack`, `score` and `explain`. `score` needs only the committed labels and key.
