# Protocol: does Krea 2 Turbo draw an unseen plant from a rebuilt state?

**Status: done. [Result](../results/krea2-rebuilt-states.md).** The text below was fixed before the first image and is unchanged. Plan: [`rebuilt-states.json`](../../experiments/rebuilt-states.json). Code: `semantic_expansion/slots/rebuilt.py`. Exploratory: one category, four plants, two seeds.

## Question

The [constructor comparison](../results/krea2-constructor-widths.md) judges rebuilt states by geometry and by the encoder's reading. The two disagree, and neither says what the image model accepts. Here the states go directly into Krea 2.

- **Route B:** a closed-form rule writes the fused states from a code.
- **Route A:** the trained constructor writes four input rows, and a second encoder pass gives the fused states.

The target is known in every arm. Choosing a kind from a generic prompt and diversity are not tested.

## Arms

Prompt in all arms: `a prairie or meadow wildflower`. States of the added rows are placed directly behind the projector of the text fusion.

| Arm | Added rows | Purpose |
|---|---|---|
| `generic` | None, prompt unchanged | What appears without a name |
| `exact` | Exact states of the name | Positive control |
| `rule-all` | Closed-form states, complete pooled input | Small error. Upper reference, no design |
| `rule-512` | Closed-form states from 512 values | Route B |
| `rows-512` | Constructor trained with 512 values, second encoder pass, four rows | Route A |
| `random` | Exact states plus a random error, for each row as long as the error of `rule-512` | Direction or size of the error? |

| Plant | Tokens | Short name |
|---|---:|---|
| purple coneflower | 4 | `coneflower` |
| red clover | 3 | `clover` |
| prairie smoke | 3 | `smoke` |
| ragged robin | 3 | `robin` |

- No fit or training saw these names. They were chosen by token count and by forms that are easy to tell apart, before any image. Their geometric errors were known.
- **42 images:** 4 plants × 5 arms × seeds 2108 and 2109, plus 2 generic images. An arm with the code of *another* plant was planned first. It would repeat the images of `rule-512` exactly, because prompt, noise and rows are equal. The four plants of `rule-512` answer the same question: the image must change with the code.
- Equal in all arms with rows: prompt rows, the comma, the closing template rows (read from the prompt alone), noise and sampling settings. The five arms of one plant and seed are one batch.
- Not equal: `rows-512` has four rows for every plant, the others have one row for each token. The text rows have no positions in the image model, so their order has no effect.
- The random error has the usual spread of each of the 2,560 values.
- Krea 2 Turbo, BF16, 1024×1024, 8 steps, guidance 0, `mu` 1.15.

**Check before the images:** the encoder reads the four names again. If the stored exact states differ by more than 5% of their length, the run stops.

## Labels

1. The images are shuffled, reduced to 768 px and renamed. The labeler gets no key, arm, plant or seed.
2. Each image is labeled alone, by the levels of the [visual label rules](../visual-labeling.md): confirmed, probable, ambiguous, absent. All four plants are judged in every image. The main flower is also named freely.
3. The labels are committed before the key is opened.

| Plant | Confirmed when visible | Not enough, or a look-alike |
|---|---|---|
| purple coneflower | Pink to purple ray florets around a raised, cone-shaped, orange-brown spiny disc | Flat disc: daisy, cosmos, aster. Yellow rays: black-eyed Susan |
| red clover | Round to egg-shaped head of many narrow pink to purple florets, with leaves of three oval leaflets | Head without visible leaves is probable at most. Globe amaranth, knapweed, thistle, chive, bergamot |
| prairie smoke | Pink or gray feathery plumes that rise from a reddish calyx, or nodding closed reddish urn-shaped flowers, mostly three on a stem | Pasqueflower and clematis seed heads, thistle, plume grass |
| ragged robin | Pink flowers with five petals, each cut deeply into narrow strips | Fringed pinks with a fine fringe, clarkia, cornflower, knapweed |

Also recorded: hybrid or malformed (with a description), whether the subject is a wildflower in a meadow or prairie, style, and technical quality (good, reduced, damaged).

**Limit of the blinding:** the labeler is the language model that designed the test. It knows the four targets, the arms and the hypothesis.

## Reading, fixed

Primary: confirmed images. Confirmed plus probable stands beside it.

A plant tells nothing if the exact states never draw it, or if it appears in a generic image. It is left out of all arms. `n` is the number of images of an arm that remain.

| Condition | Reading |
|---|---|
| `n` below 6, or `exact` below 75% of `n` | **Test invalid. No arm is read** |
| Arm at 75% of `n` or more | Draws the plant |
| Arm at 0 or 1 | Does not draw it |
| Between | Undecided |

| Outcome | Then |
|---|---|
| `rule-512` draws, `rows-512` does not | Route B leads. Next: a structured code and a selector for B |
| `rows-512` draws, `rule-512` does not | Route A leads. The encoder repairs what the geometry does not show |
| Both draw | Route B for its cost, A as reference |
| Only `rule-all` draws | 512 values are not enough. A representation with single tokens comes before any selector |
| No rebuilt arm draws, `exact` does | The error must become much smaller, or the loss must use the image model |
| `random` draws, `rule-512` does not | The direction of the error decides, not its size |
| `random` and `rule-512` draw | Size may be the right measure in this range |
| An arm is undecided | No ranking from this arm |

- An image with *another* of the four plants is counted separately.
- Eight images for each arm separate only large effects: an arm with a true rate of 90% reaches 6 of 8 in 96% of cases, one with 25% in 0.4%.
- One closed-form rule and one training stand for each route. A failure is a failure of this construction and not of the route.

## Budget

**12 minutes for one GPU process, loading included.** The program stops by itself at 11 minutes: before each batch it checks that 1.3 times the longest batch and 40 s of reserve fit. An outer limit ends the process at 12 minutes. Estimate: 1 to 2 min loading, 5 min images. No training, downloads or installations.
