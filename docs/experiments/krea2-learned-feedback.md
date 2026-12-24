# First training of learned feedback

**Question:** can a small module choose different valid kinds for a category that its training never saw, and write them as input rows that the frozen encoder reads like names?

Design: [learned-feedback.md](../architecture/learned-feedback.md). Plan: `experiments/learned-feedback.json`. Commands: `python -m semantic_expansion.slots.learned_feedback`. No image is generated, nothing is downloaded or installed. No images.

**Status:** the first training text did not pass its fixed limits ([result](../results/krea2-learned-feedback.md)). Steps 4 to 8 ran once with the [replacement text](krea2-replacement-text.md) and its [amendment](../results/krea2-replacement-text-review.md): [result](../results/krea2-learned-feedback-training.md).

**Known fault of this protocol:** the limit of a clear kind comes from real names after another wording and was not tried on a perfect answer. Codes that the selector can write pass it in 2.4% of cases at most, so the selection could not be shown. The choice of the code levels and of the temperature depends on the same limit.

## Order

| Step | Command | Where | Stops if |
|---|---|---|---|
| 1. Text: categories, members, narrower requests, drawn answers, member check, check of answers against requests | `lists` | GPU, at most 20 min | Time limit |
| 2. Audit, splits, exposure, samples | `audit`, `plan` | CPU | Fewer than 1,000 training, 48 near or 48 far categories, or the member check fails on its independent half |
| 3. A reader answers the questions below for every sampled relation | `read.json`, `accept` | – | One criterion fails |
| 4. Teacher states, check of the codes, density, margins, number of code levels | `run` | GPU, at most 30 min with steps 5 to 7 | Codes keep fewer than 80% of withheld names |
| 5. Selectors, on stored states only. The choice is judged in the space of codes | `run` | GPU | – |
| 6. Constructor behind the second pass | `run --compile` | GPU | Time limit minus 7 min for the evaluation |
| 7. Evaluation: construction, main selection, words of the encoder, reader, other arms, other wordings, in this order | `run` | GPU | Time limit. Complete parts stay |
| 8. Verdict and report | `judge`, `report` | CPU | – |

Both limits count loading, compilation and earlier processes of the same step. No data are changed after a look at them, and there is no second training.

## Acceptance of the training text

Fixed before any text exists.

**Member check.** `training/membership-controls.txt` holds known pairs of the reviewed word list: 690 right ones, 476 wrong ones from a related category, 412 wrong ones from another domain. 54 pairs that looked wrong but can be valid ("a catfish" for "a tropical fish") are left out. The pairs are in two halves without a common category or name. One half sets the limit. The other half must show at least 80% of the right pairs kept and at most 20% of the wrong pairs accepted. Related and unrelated pairs count equally, and both values are reported.

**Sampled relations.** 150 training categories by hash, one request each, one of its answers. The questions are independent of each other, because a correct member can still be a wrong answer to the request.

| Question | Needs |
|---|---|
| Does the name belong to the category? | At least 80% |
| Does it also fit the narrower request? | At least 75% |
| Is the request a real, visible restriction? | At least 80% |
| Does the request name or define one kind? | At most 5% |
| Is it a real, established kind? | At least 90% |
| Is it specific, and can a picture show it? | At least 85% |
| Share of answers to a request that repeat another answer in other words | At most 20% |

The lists of 60 categories in `sample.txt` are read, too. At most 20% of their names may be wrong.

The point value decides, and the interval is reported. The sample is taken after the encoder's own check of the answers. The reader is a language model and no person, which is a limit of this test.

**Leakage.** Training must not hold what a test measures:

- The overlap of a training category with a test category counts written *and* drawn names. From 25% on, the training category is dropped.
- A training request is removed if its text holds a withheld name, a name that only test categories have, or the phrase of a near or far category.
- Joined and separate spellings of a name are withheld together.
- Every judged name has a level of exposure. *Seen*: it is a training name. *Related*: another spelling, a wider or narrower name with the same last words, or it occurs in a training phrase or request. *Absent*: none of these. Results are reported for each level. Synonyms with other words are not found by these rules.

## Splits

| Part | Content | Role |
|---|---|---|
| Seen names | Names of training categories | Did it train? |
| Withheld names | 15% of all names, by hash, in every category | New kinds in seen categories |
| Near | 6% of the categories in training domains | New categories |
| Far | 12 complete domains | New domains |
| Dev | 3% of the categories | Choose the number of selector steps, by the same rule for each arm, and one temperature of the draw from 1.0, 0.7 and 0.5 for all arms. No other use |

48 categories of each split are judged, in the order of a hash. In near and far, the construction uses only names that training never saw in any category. Shared members between training and test categories are limited to 25%, and the rest is reported.

## Arms

**Selection**, all from the same stored states:

| Arm | Training data | Steps | Question |
|---|---|---|---|
| All (main) | All categories with their narrower requests | Up to 12,000 | Main result |
| 512 categories | A part of them | Up to 12,000 | Breadth at equal compute. More draws per category |
| 512, equal exposure | The same part | In proportion | Breadth at equal draws per category. Less compute |
| Lists only | All categories, without narrower requests | Up to 12,000 | Do varied contexts matter, or only the number of categories? |
| No prompt | All, expectation set to zero | Up to 12,000 | What does the module say without a prompt? |

**Steps.** Training for too long removes kinds, because the module stores the contexts. If the loss on the dev categories was lowest earlier, the arm trains once more with that number of steps, and the weights with the lower loss stay. Both numbers are reported. The 512 arms have fewer contexts, so they can stop earlier. "Equal compute" then means equal limits.

**One limit for all arms.** The speed of the selector is measured before any result. If the arms would need more than 7 min together, the limit of 12,000 steps becomes smaller for all of them. Updates, draws per category and kind, contexts, different kinds and effective kinds are reported for each arm, because arms with equal steps still differ in these.

**Code levels.** 6, 12 or 24 levels of 64 entries. The run takes the smallest number that keeps at least 90% of the *training* kinds clear and right after coding. No result of a selector is known then.

**Controls of the main arm in the evaluation:** expectation of another category's prompt, one fixed seed, untrained constructor. **Controls of the construction:** code of another member, random code, untrained constructor. **Reference:** words that the frozen encoder samples at the same place. This is text generation and no candidate. It shows how much valid choice is available there.

## Measures

**A generated state is a clear kind** if its aligned distance to the nearest kind is at most `margin` times the distance to the nearest *other* kind. The bank holds all kinds of all categories. The margin is set on known content before any generated state is read: 95% of the real names that are recognized after another wording must pass, and it is never above 0.7. The false rate is measured on mixtures of the *states* of two names with 50, 65 and 80% of the first. They are no kind by construction. Mixtures of input vectors are not used here, because the encoder can read them as one of the two names.

**The choice is also judged without the constructor.** The chosen code is compared with the codes of all real names, with an own margin by the same rule. A failed constructor therefore leaves a result for the selector, and the constructor is judged on codes of real names without any selector.

**It is valid** if this kind is listed for the category, or if the member check accepts the pair. A valid kind that no list holds therefore counts.

**A category passes** if at least 50% of its 32 seeds give a valid kind and at least 4 different valid kinds occur. **Categories are counted, not seeds**, because the seeds of one category are not independent.

| Claim | Primary measure | "Shown" needs |
|---|---|---|
| A. Construction, for withheld, near and far names | Categories where more than half of the names are rebuilt from their own code | 90% interval above 50%, and above the interval of the sibling control |
| B. Choice in seen categories | Categories that pass | The same against the best control |
| C. Choice in near and in far categories | Categories that pass, each split apart | The same |

"Not shown" means that the interval is below 50% or that the control is as good. Everything else is "undecided". With 48 categories, "shown" needs 31 passing ones, and 17 or fewer give "not shown".

**The temperature** is the one with the most passing dev categories. For equal numbers, the mean of valid share times effective kinds decides.

Reported for each answer level: listed or accepted by the member check only, exposure, dominant kinds, nearest trained kind, overlap between categories and with another prompt, distance between seeds with the same kind, and values for margins from 0.5 to 1. Passing categories are also given by domain and without each single domain, because the far categories come from only 12 domains.

Reported beside them: clear share, share whose nearest kind belongs to the category even if it is not clear, effective number of kinds, share of the largest kind, share of kinds that training never saw, both other wordings, values by token count, distances.

## Controls of the reader

The rules are code (`semantic_expansion/slots/controls.py`) and are tested with artificial readers that have a known fault.

| Role | Content | The reader must |
|---|---|---|
| Positive | The target alone | Name it in 80% |
| Sibling | Another member alone | Name *this* member in 70%, and the target in at most 10% |
| Unrelated | A kind of another category | Name the target in at most 10%, and any member in at most 20% |
| Random, empty | No kind | The same |
| Mixture | A stated share of the target | Nothing fixed. Values are reported by share |
| Ambiguous | A target with several correct names | Nothing fixed. Reported |

**The role follows from the weights of the content and cannot be set by hand.** An average that holds the target is thus always a mixture and never a negative control. Each deciding role needs 20 rows, and each is tested alone. Two questions are tested in a fixed order. The first usable one is taken.

| State match | Reader | Verdict |
|---|---|---|
| Yes | Yes | Shown |
| Yes | No usable question | **States match only** |
| Yes | No | States match, but the reader disagrees |
| No | Yes | The reader is satisfied without matching states: suspected exploitation |
| Open | Any | Undecided |

The choice (B and C) is judged by states and the member check. The member check reads the *name of the nearest real kind* and never the generated rows, so rows cannot fool it.

## How results are read

| Construction, new names | Selection, near | far | Reading | Next step |
|---|---|---|---|---|
| Shown | Shown | Shown | Both parts transfer on the level of states. **No statement about images** | Images with reserved seeds |
| Shown | Shown | Not shown | A choice inside known domains | Breadth curve, then more domains |
| Shown | Not shown | Not shown | Rows work, the choice does not | See the next table |
| Shown | Categories fail only because fewer than 4 kinds occur | – | The choice transfers, but it is narrow. Predicted by the [simulation](../results/learned-feedback-simulation.md) for few contexts | More requests for each category. Text and selectors only, no constructor training |
| Shown | Right category, but few clear kinds | – | The code is too imprecise for this many kinds. Predicted by the simulation as the main risk | More steps or a finer code. Selectors only |
| Not shown | – | – | Selected codes cannot be judged behind the second pass | Selection in code space, and one ablation of the rows. No larger run |
| Undecided | Any | Any | Too few categories or too large scatter | Read more categories of the same splits. No new training |

If the choice does not transfer:

| Pattern | Reading | Not concluded |
|---|---|---|
| Seen categories pass, unseen do not. More categories help at equal exposure | Breadth is a limit, and more of it may help | That breadth is the only limit |
| The same, and no difference between the sizes | Breadth up to this size does not help this training | That breadth is irrelevant |
| Seen categories also fail | Not trained. Compute, size or codes | Anything about transfer |
| 512 passes and all fail at equal steps | Too few draws per category in the large set | That more data harm |
| `Lists only` is as good as the main arm | Varied contexts are not the reason of the result | – |
| The encoder's own words pass and the module fails | The choice is available at the place, and this module does not take it | That the design of the rows is wrong |
| The encoder's own words fail, too | The place offers too little choice. Another place first | Anything about the module |

**Success does not show why.** Input, data, loss, rows and trainable part all differ from the first trained module. In particular, a success at both sizes does not identify the loss as the earlier fault, and a success only with many categories does not show that the first module lacked only data.

## Training text from outside the encoder

The [replacement text](../results/krea2-replacement-text.md) takes the place of the text of process 1. It holds fewer names and contexts than planned: 14,006 names, 1,222 categories and 5,180 requests. Architecture, arms, evaluation and stop rules do not change. New estimate for process 2, not measured for this workload:

| Part | Work | Estimate |
|---|---|---|
| Loading | | 0.5 to 1 min |
| Expectations and teacher states | About 9,000 prompts and 16,600 names | 0.5 to 1.5 min |
| Codes, selectors | As planned, limited to 7 min for all arms | 3 to 7 min |
| Compilation | | 0.2 to 0.5 min |
| Constructor | 2,000 steps, or fewer if the time ends | 4 to 10 min |
| Evaluation | As planned | 2 to 5 min |
| **Sum** | | **10 to 25 min, limit 30** |

## Supporting measurements, fixed before the training

They change no verdict, no threshold, no checkpoint and no temperature. All of them read saved files on the CPU (`python -m semantic_expansion.slots.diagnosis`), except the recorded losses.

| Measurement | Content |
|---|---|
| Strict and wide | Passing categories with listed kinds alone, and with the member check. The second is the fixed rule. The kinds behind a difference are listed |
| Disputed pairs | Every clear kind outside the list of its category, without the arm, in a file of its own. A reader judges the ones that decide a category |
| Kinds | Results for *seen*, *related* and *absent* kinds, and by the state of knowledge of the encoder: enumerated, recognized, only external |
| Categories | Last word shared with a training category or not, known or new domain, number of trained kinds in the list, each far domain |
| Reach | Share of the listed kinds of a group that at least one of 32 seeds gives. Without a preference, seen and new kinds have the same reach |
| Contexts | Reach of the trained kinds by the number of their narrower requests |
| Course of the selectors | Loss on new kinds of dev categories and on dev categories without a trained kind, after the right prompt and after another one, at every look. Gradient, training loss and seconds |
| All categories | The choice in codes for all 1,222 categories, listed kinds alone. The 48 judged categories of each split stay the primary set |

**What the nearest kind can show.** Every generated state is named by its nearest kind of the bank, and the bank holds the listed kinds of all categories. "Outside the list" therefore means *listed for another category*. A kind that no list holds cannot be found in this way, and no result here shows open discovery. Agreement of the encoder with such a pair is also no proof that it is right.

**The loss that chooses the steps** uses only trained kinds in dev categories: 28 of 41 categories and 100 relations. It measures recombination of trained kinds and not new kinds.

**The text of the training** is the [amended](../results/krea2-replacement-text-review.md) one.

**The arm without a prompt** has input weights of zero, so it also ignores the prompts of the evaluation.

## Resources

Estimates for one RTX PRO 6000. **Not measured for this workload.** The basis is the [speed campaign](https://github.com/xmarre/SemanticExpansion/pull/6): 1,024 slot rows forward and backward take 0.16 s of kernel time, compiled, with a fixed shape. This corresponds to about 16,000 tokens per second forward. Text generation was not measured in batches, so these lines are the least certain.

| Part | Work | Estimate |
|---|---|---|
| **Process 1** | | |
| Loading | Encoder and fusion | 0.5 to 1 min |
| Categories, members, requests | 192, 3,200 and 3,200 texts of up to 400, 160 and 280 tokens | 3 to 6.5 min |
| Drawn answers | Up to 38,000 requests with 8 answers of up to 8 tokens | 3.5 to 7 min |
| Member check | About 160,000 pairs, 12 new tokens each | 2 to 4 min |
| **Sum** | | **9 to 19 min** |
| **Process 2** | | |
| Loading | | 0.5 to 1 min |
| Expectations and teacher states | About 48,000 prompts and 75,000 names | 2 to 4 min |
| Codes, selectors | Up to 12,000 steps of 128 contexts, at most twice for each arm, on stored states | 3 to 10 min |
| Compilation | Layers and fusion, one shape. 11 s in the speed campaign | 0.2 to 0.5 min |
| Constructor | 2,000 steps, 64 names, 9 rows each: about 56% of the rows of the speed campaign, no adapter, and prompts are read anew | 4 to 10 min |
| Evaluation | About 60,000 generated states, 10,000 texts | 2 to 5 min |
| **Sum** | | **12 to 31 min** |
| **Both** | | **21 to 50 min** |

- **Limit:** 20 min for process 1 and 30 min for process 2. After 60 steps, the speed of the constructor sets its number of steps once, so that its learning rate ends on time and 7 min remain.
- **Memory:** about 20 to 35 GB reserved: 8 GB encoder, 5 GB stored states, and the backward pass. Batches of text answers need the most and can be halved.
- **Storage:** 5 to 9 GB, mostly teacher states in half precision.
- **PR 6 ideas in use:** several prompts in one batch with left padding, stored template states, teacher states on the GPU, one fixed shape, compiled layers, only the layers that a tap reads. CUDA Graphs are left out, because they gave 2% there. The compiled layers must give the same states and gradients as the plain ones on one batch, otherwise the plain ones are used.
- **Different from PR 6:** prompts change in every step and are read anew, because storing 2,200 of them saves little. There is no assignment on the CPU. The alignment compares all listed monotone paths at once on the GPU.

## Density

The simulation failed with 32,768 kinds. **Its kinds are not nearer to each other than the 4,096 kinds** (nearest other kind at 0.53 of the distance of two random kinds in both worlds). What differs is the number of kinds: a code with 6 levels keeps 97% of 4,096 kinds clear and 73% of 32,768, and each kind is drawn eight times less often. "Dense" therefore means *too many kinds for the code and for the draws*.

The real states are called *like the large world* if 6 levels keep fewer than 90% of the training kinds clear, and *like the small world* otherwise. Reported beside it: distance to the nearest other kind, distances inside and between categories, effective dimensions, distance of one name between two wordings, share of names where another kind is nearer, and all values by crowding and token count.

| Pattern | Limit |
|---|---|
| Codes of the choice are unclear, codes of real names are rebuilt | Selector precision |
| Chosen codes are clear, their states are not. Rebuilding from real codes fails in the same way | Constructor |
| The nearest kind is right and belongs, but the ratio is above the margin | Margin, or states between two kinds. Shown by the values for other margins |
| Names after another wording are already unclear | The code or the states themselves |

## Ablations, in this order, only after the first result

1. **One row** in place of four: does the number of rows matter? One constructor training.
2. **Without `specific`**: is contrast needed, or does `agree` suffice?
3. **Constructor with the expectation as second input**: does it need the context?
4. **Last state only** in place of seven depths. Selector only, no encoder.
5. **Row after row.** Four passes, about three times the time.
6. **Two seeds of training** for the main arm, before any claim of robustness.

## Limits that this run keeps

- The encoder writes the data, checks the members and supplies the bank. Its errors can agree with each other. The reviewed word list and the read samples are the only outside checks.
- One training seed. The intervals cover the categories and not the training.
- Category phrases, not full prompts.
- A state match is no image.
