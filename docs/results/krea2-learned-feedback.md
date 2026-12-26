# First training of learned feedback: the training text did not pass, so nothing was trained

1. **The training stopped at its fixed check of the text.** Three of the eight criteria for the sampled text failed. No selector and no constructor was trained, and no teacher state was computed.
2. **The question is still open.** This result says nothing about selection or construction. It concerns the text that the frozen encoder wrote as supervision.
3. **The cause is the design of the text step.** The instruction asked for requests that differ in size, color or shape. The encoder then answers with the request itself ("a flail with a bright red head" → "red flail"). Also, 17 of the 60 read category lists are at least half invented or wrong.
4. **The encoder cannot repair this text itself.** Its own membership score separates right from wrong names only weakly (0.62, and 0.5 is chance).

Protocol: [`krea2-learned-feedback.md`](../experiments/krea2-learned-feedback.md). Data: [`results/krea2-learned-feedback/`](../../results/krea2-learned-feedback/).

## Run

| | |
|---|---|
| GPU time | 14.4 of 20 min for the text, 0 of 30 min for the training |
| First start | Failed after 4.8 min without text. The growing key-value cache gave every step tensors of a new size, and unused blocks filled 96 GB |
| Second start | 9.6 min, complete, peak 46 GB. Fixed buffers replaced the growing cache |
| Text | 8,470 categories proposed, 3,200 with members, 2,539 with narrower requests |
| After the automatic audit | 1,595 training, 58 dev, 100 near, 336 far categories. 8,571 requests with 16,360 answers |

## Automatic audit

- **Sizes and splits passed.** 31,500 different training names. 5,031 names of training categories are never read in training.
- **Leakage was found and removed.** 1,627 requests held a withheld name or a name of a test category, and 51 held the phrase of a test category. 59 training categories shared too many members with a test category, 3 of them only through names drawn for requests.
- **Exposure of the far names:** 74% absent, 22% related, 4% seen. Near names: 68, 22 and 9%.
- **The membership check passed on its independent half:** 98.6% of 360 right pairs kept, 9.4% of the wrong pairs accepted (16% of the related ones, 3% of the unrelated ones).

**The membership check has a blind spot.** All its wrong pairs are *real* names in a wrong category. Invented names such as "goblin throat" or "narwhal fur vest" were not among them, and the encoder accepts them. A passed check therefore did not mean that the lists are right.

## Reading of the sample

150 relations of category, request and name, and all 857 names of 60 lists. The limits were published before any text existed. The reader is a language model, and no person checked the reading.

| Question | Result | 95% interval | Needs | |
|---|---|---|---|---|
| Name belongs to the category | 92.7% | 88 to 96 | At least 80% | Passed |
| Name fits the request | 92.0% | 87 to 95 | At least 75% | Passed |
| Request is a real, visible restriction | 86.0% | 80 to 90 | At least 80% | Passed |
| **Request names or defines the kind** | **30.0%** | 24 to 37 | At most 5% | **Failed** |
| **Name is a real, established kind** | **73.3%** | 67 to 79 | At least 90% | **Failed** |
| Name is specific, and a picture can show it | 91.3% | 87 to 95 | At least 85% | Passed |
| Answers that repeat another answer | 12.2% | 9 to 16 | At most 20% | Passed |
| **Wrong names in the 60 lists** | **29.6%** | 22 to 39, over categories | At most 20% | **Failed** |

- For the failed questions, the whole interval is on the wrong side of the limit. Single disputed readings do not change the verdict.
- 23 of the 150 requests only add a place ("a silo standing beside a farm field"). They were counted as visible restrictions, as the question is worded. They hardly narrow the kinds, so the 86% is generous.
- 53% of the relations are right in all of: member, fits, real, not given away.

### Where the wrong names are

**In few categories.** 17 of the 60 lists are at least half wrong and hold 184 of the 254 wrong names. The other 43 lists have 11% wrong names. The bad lists belong to categories without many established kinds ("a puppet throat", "a pair of hiking glasses", "a dance shuffle"). The step asked for 30 categories in each of 192 topics, which is more than the topics have.

### Which filter would have worked?

Calculated after the reading, so exploratory.

| Signal | Right above wrong name | Effect |
|---|---|---|
| Encoder's membership score | 0.62 | To reach 20% wrong names, it must drop more than half of the right ones |
| The name also came as an answer to a request of its category | 0.52 | Precise, but only 7.5% of the right names have it |
| The name also stands in another category | 0.53 | No use |

**A third of all answers (33%) repeat a word of their request.** Without them, 6,230 requests remain, and 813 categories keep at least three requests and four kinds. The word rule removes most of the given-away answers in the read sample (30 to 2%), but the share of real kinds reaches only 88%, still below 90%. It does not repair the lists.

## What this changes

| Assumption before | Now |
|---|---|
| The frozen encoder can write its own supervision with an instruction | Not at this breadth and with these instructions. It writes valid lists for categories with established kinds |
| The encoder's check removes wrong names | It removes real names in wrong places. It does not remove invented names |
| More categories are better | Only categories with established kinds count. Their number is smaller than the number of phrases |
| Any visible property makes a useful request | Size, color, material and place describe an object. They do not separate kinds |

**A training on this text would have been misleading.** A selector could lower its loss by copying words of the request into the code. A generic prompt has no such words, so this would not help the actual task. The arm with varied requests could also have won against plain lists for this reason alone.

Two results of the design work stay valid: the parts are judged apart, and the simulation shows that varied contexts matter *if* their answers are right. The simulation had no wrong answers and no copied ones, so it did not predict this failure.

## Recommended next step

**Steps 1 to 4 are done:** [the replacement text and its checks](krea2-replacement-text.md). The training did not run.

**Replace the source of the text and keep the rest of the experiment.** Categories, members and requests are written by a stronger language model and checked without a GPU. The project allows external sources as supervision. The runtime path still has no list and no name. The teacher states still come from the frozen encoder.

1. About 1,150 categories with at least eight established kinds each.
2. Requests that separate kinds: habitat, use, origin, period, structure. Each request points to several members of the list, so an answer cannot be invented, and the word rule rejects copied answers.
3. The encoder's membership check stays, as a test of whether the encoder knows the name. Its controls get the invented names of this reading.
4. A new sample, the same fixed limits, the same stop rule.

The GPU parts are the membership check, estimated 2 to 4 min, and the training part of the existing protocol, at most 30 min. Both fit into the time that the experiment did not use.

**Limits of this step.** The writer and the reader would both be language models of the same family, so shared errors stay hidden. A person should read a part of the sample. The names come from outside, so the result would show access to kinds that the encoder can represent, and not that it would list them itself.

Alternatives: new instructions for the frozen encoder with fewer categories need more GPU time and have the same weak filter. The 138 reviewed categories of `training/slot-inventory.txt` are too few for the question of breadth.
