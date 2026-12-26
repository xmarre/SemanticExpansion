# Protocol: which encoder taps of a name carry a plant into the image?

**Status: complete (2026-12-24). [Result](../results/krea2-tap-transfer.md).** Fixed before the first image. Plan: [`tap-transfer.json`](../../experiments/tap-transfer.json). Code: `semantic_expansion/slots/transfer.py`. Exploratory, one category, two plants.

## Question

Krea 2 reads 12 taps of its text encoder for each token. When the encoder chooses a kind by itself, the choice becomes readable [only from tap 26 on](../results/krea2-encoder-knowledge.md#where-the-choice-stands-in-the-network). Are the late taps of a real name enough to bring its plant into the image?

## Three kinds of states

| State | What it is | Tested here |
|---|---|---|
| **Before the choice** | The state in front of a kind that the encoder is about to name. It holds a distribution over kinds | No |
| **After a real name** | The states of name tokens that the encoder has read | **Yes** |
| **Generated without a word** | A continuous state that a module makes and that never was a token | No |

A result here is a statement about the second kind only.

## Arms

All arms use the prompt `tropical plants`, a comma and the same number of added rows. The added rows take their taps from these texts:

| Arm | Early taps 2 to 23 (8 taps) | Late taps 26 to 35 (4 taps) |
|---|---|---|
| `name` (positive control) | Name | Name |
| `late` | Neutral phrase | Name |
| `early` | Name | Neutral phrase |
| `neutral` (negative control) | Neutral phrase | Neutral phrase |

| Plant | Tokens of the name | Neutral phrase | Its tokens |
|---|---|---|---|
| Cacao | ` c`, `acao` | `in general` | ` in`, ` general` |
| Lantana | ` l`, `ant`, `ana` | `on the whole` | ` on`, ` the`, ` whole` |

- Name and phrase are read in the same place, after `tropical plants,`. Tokens are paired by position. The `prepare` command checks the counts with the real tokenizer before the GPU is used.
- The phrases name no object. They can still have an effect of their own. The `neutral` arm shows it.
- Equal in all arms: prompt rows, the comma, the closing template rows (read from the prompt alone, so they have not seen the name), token count, positions, mask, initial noise and sampling settings. The four arms of one plant and seed are one batch.
- Bare names are used, without an article or the word `tree`, so that no added row carries a general plant word. Both bare names worked in an [earlier test](../results/krea2-name-space.md), 2 of 2 each.

**Images:** Krea 2 Turbo, BF16, 1024×1024, 8 steps, guidance 0, `mu` 1.15. 4 arms × 2 plants × seeds 2104 to 2107 = 32 images. No unchanged image for these seeds is part of the plan. The `neutral` arm is the reference.

## State measures

15 plants whose names have 2 or 3 tokens, without withheld plants. All values are read by the model's own text fusion. Reference for natural values: up to 600 names of the training categories, each after its own category.

| Question | Measure |
|---|---|
| Are the taps in the natural range? | Length of every tap as a rank among natural names |
| Do early and late taps fit together? | Error of a ridge prediction of the late taps from the early taps, as a rank among names that were not used for the fit |
| Where is the fused state? | Distance to the complete name and to the neutral state, and position on the line between them (0 neutral, 1 name) |
| Is the fused state natural? | Its length as a rank among natural names |
| Which kind does it read as? | Nearest name among the other names of the inventory and the 15 plants, each read in another context. Margin limit as in the slot experiment |
| Does it fit the category? | The nearest category average is that of the tropical plants, computed without the target |
| Does the fusion favor one tap group? | Size of the fused change when one group is exchanged, against random changes with the same length in every token and tap. Interaction of both groups. Effect of each single tap |
| What arrives after the whole text stage? | Position between neutral and name behind the last text layer, for the states of the images |

**A mixed state is called anomalous** if its mean prediction error lies above 99% of the natural names, or its fused length outside 1 to 99%, and the `name` and `neutral` arms do not show the same.

**The state measures do not decide about the images.** The images are made in any case, unless the output is not finite or the time ends. A failed state measurement is recorded and the images follow.

## Image evaluation

1. The images are shuffled, reduced to 768 px and renamed. The hash of the key is in the archive. The labeler gets no key, arm or plant.
2. **First pass, one image at a time**, by the [visual label rules](../visual-labeling.md):

| Property | Values |
|---|---|
| Identity of every listed plant, the targets included | Confirmed, probable, ambiguous, absent |
| Related but wrong identity | Name of the look-alike. For cacao: other plants with fruit on the trunk, coffee. For lantana: Ixora, verbena and other shrubs with flower clusters |
| Morphology of the main plant | Correct, partly wrong, not judgeable |
| Hybrid or malformed | Yes or no, with a description |
| Category | Member, borderline, other |
| Default plant | A tall banana-like plant is present or not |
| Technical quality | Good, reduced, damaged |
| Content that no plant prompt explains | Text, objects, people, abstract shapes |

3. The labels are committed.
4. **Second pass, pairs.** Each image is compared with the `neutral` image of its plant and seed: background and arrangement kept, partly kept or replaced. The arm of the compared image stays hidden. This pass is committed before the key is opened. Layout similarity is also computed (correlation of 16×16 luminance maps).

**Limit of the blinding:** the labeler is the language model that designed this test. It knows both targets, the arms and the hypothesis. Only the arm of each image is hidden.

## Reading, fixed

Counts are confirmed targets over 8 pairs. Confirmed plus probable is reported beside it.

| Condition | Reading |
|---|---|
| `name` below 6 of 8, or `neutral` above 1 of 8 | **The control failed. `late` and `early` are inconclusive** |
| Mixed arm, 6 to 8 of 8 | Carries the plant |
| Mixed arm, 2 to 5 of 8 | Partial |
| Mixed arm, 0 or 1 of 8 | No transfer shown |

- 6 wins and 0 losses against `neutral` have p = 0.03 in a two-sided sign test. An arm with a true rate of 90% reaches 6 of 8 in 96% of cases, one with 25% in 0.4%.
- With fewer than 8 complete pairs, no arm is read.
- Results are listed for each plant and seed. An arm that works for one plant only is reported as such.

## What each outcome means

| Outcome | It shows | It does not show |
|---|---|---|
| `late` carries the plant | These late states of a read name can transmit its identity, with neutral early taps | That a generic prompt holds a chosen kind. That a state before the choice could replace the state of a read name |
| `late` fails, `name` works | This transplant failed | That late semantic computation is useless. Open causes: early and late taps do not fit together, nonlinear fusion, states unlike natural ones, a real need for early taps |
| `early` carries the plant | Token identity in the early taps is enough | That a module can create it without a word |
| Both carry it | Either group is enough. The groups hold the identity twice | |
| Neither, `name` works | Identity needs both groups, or the mixture itself is harmful. The state measures help to separate these, but cannot decide | |

## Budget

- **15 minutes for one GPU process, loading included.** The program stops by itself: before each batch it checks that 1.3 times the longest batch and 40 s of reserve still fit into 13.5 minutes. An outer limit ends the process before 15 minutes.
- Every batch is saved at once and holds a complete comparison.
- Estimate before the run: loading 1 to 2 min, states 1 to 2 min, images 4 min. Measured: 5.1 min in total. Token check and file hashes run before, without the GPU.
- No training, downloads or installations. No further arms.

## Check of the training objective

A separate comparison without training and without the GPU (`semantic_expansion/slots/objectives.py`) uses the stored states of the slot experiment. Half of the names of each training category are targets, the other half are valid kinds that the objective does not know. Each candidate objective scores these kinds against the target average, blends of two names, random states with the usual spread, names of another category and a single repeated target. It also separates the cost of a whole set from the cost of one replaced state.
