# First training of learned feedback

**Question:** can a small module choose different valid kinds for a category that its training never saw, and write them as input rows that the frozen encoder reads like names?

Design: [learned-feedback.md](../architecture/learned-feedback.md). Plan: `experiments/learned-feedback.json`. Commands: `python -m semantic_expansion.slots.learned_feedback`. No image is generated, nothing is downloaded or installed. **Not run and not approved.**

## Order

| Step | Command | Where | Stops if |
|---|---|---|---|
| 1. Text: categories, members, narrower requests, drawn answers, member check | `lists` | GPU | – |
| 2. Audit, splits, exposures. Then `audit.json` and `sample.txt` are read | `audit`, `plan` | CPU | Fewer than 1,000 training, 48 near or 48 far categories, or the member check keeps fewer than 80% of known right or more than 20% of known wrong pairs, or more than 20% of the names in `sample.txt` are wrong |
| 3. Teacher states and the check of the codes | `run` | GPU | Codes keep fewer than 80% of withheld names |
| 4. Selectors, on stored states only | `run` | GPU | – |
| 5. Constructor behind the second pass | `run --compile` | GPU | Time limit. The state is saved, and `run` continues from it |
| 6. Margin, reader check, evaluation | `run` | GPU | – |
| 7. Verdict | `judge` | CPU | – |

If fewer than 48 far categories remain, more far domains are added before step 3, and step 1 runs for these only. No other change of the data follows from a look at them.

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

**Controls of the main arm in the evaluation:** expectation of another category's prompt, one fixed seed, untrained constructor. **Controls of the construction:** code of another member, random code, untrained constructor. **Reference:** words that the frozen encoder samples at the same place. This is text generation and no candidate. It shows how much valid choice is available there.

## Measures

**A generated state is a clear kind** if its aligned distance to the nearest kind is at most `margin` times the distance to the nearest *other* kind. The bank holds all kinds of all categories. The margin is set on known content before any generated state is read: 95% of the real names that are recognized after another wording must pass, and it is never above 0.7. The false rate is measured on mixtures of the *states* of two names with 50, 65 and 80% of the first. They are no kind by construction. Mixtures of input vectors are not used here, because the encoder can read them as one of the two names.

**It is valid** if this kind is listed for the category, or if the member check accepts the pair. A valid kind that no list holds therefore counts.

**A category passes** if at least 50% of its 32 seeds give a valid kind and at least 4 different valid kinds occur. **Categories are counted, not seeds**, because the seeds of one category are not independent.

| Claim | Primary measure | "Shown" needs |
|---|---|---|
| A. Construction, for withheld, near and far names | Categories where more than half of the names are rebuilt from their own code | 90% interval above 50%, and above the interval of the sibling control |
| B. Choice in seen categories | Categories that pass | The same against the best control |
| C. Choice in near and in far categories | Categories that pass, each split apart | The same |

"Not shown" means that the interval is below 50% or that the control is as good. Everything else is "undecided". With 48 categories, "shown" needs 31 passing ones, and 17 or fewer give "not shown".

**The temperature** is the one with the most passing dev categories. For equal numbers, the mean of valid share times effective kinds decides.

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

- **Limit:** 20 min for process 1 and 30 min for process 2. The constructor stops 4 min before the limit, saves its state, and the evaluation uses this state.
- **Memory:** about 20 to 35 GB reserved: 8 GB encoder, 5 GB stored states, and the backward pass. Batches of text answers need the most and can be halved.
- **Storage:** 5 to 9 GB, mostly teacher states in half precision.
- **PR 6 ideas in use:** several prompts in one batch with left padding, stored template states, teacher states on the GPU, one fixed shape, compiled layers, only the layers that a tap reads. CUDA Graphs are left out, because they gave 2% there.
- **Different from PR 6:** prompts change in every step and are read anew, because storing 2,200 of them saves little. There is no assignment on the CPU, but the alignment path is computed there.

## Ablations, in this order, only after the first result

1. **One row** in place of four: does the number of rows matter? One constructor training.
2. **Without `specific`**: is contrast needed, or does `agree` suffice?
3. **Constructor with the expectation as second input**: does it need the context?
4. **Last state only** in place of seven depths. Selector only, no encoder.
5. **Row after row.** Four passes, about three times the time.
6. **Two seeds of training** for the main arm, before any claim of robustness.

## Limits that this run keeps

- The encoder writes the data, checks the members and supplies the bank. Its errors can agree with each other. The reviewed word list and `sample.txt` are the only outside checks.
- One training seed. The intervals cover the categories and not the training.
- Category phrases, not full prompts.
- A state match is no image.
