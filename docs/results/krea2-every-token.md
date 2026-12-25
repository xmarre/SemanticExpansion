# Sampling at every token reaches kinds behind the first token. The goal is still missed, and the encoder's own check does not carry

**No arm reaches the goal** of 1.5 times the effective number of valid visual kinds against the push at layer 11.

| 89 unseen categories, 16 seeds | Effective valid kinds | Against the push | Against first token T = 2 | Valid | Invalid |
|---|---:|---:|---:|---:|---:|
| Push at layer 11 (saved, the reference of the goal) | 2.31 | 1.00 | | 79% | 21% |
| First token T = 2 | 2.59 | 1.12 | 1.00 | 83% | 17% |
| Every token T = 1.5 | 2.56 | 1.11 | 0.98 | 82% | 18% |
| **Every token T = 2** | **2.87** | **1.24** | **1.10** [+0.11, +0.45 kinds] | 80% | 20% |
| Falling, 2 to 1 (secondary) | 2.79 | 1.21 | 1.08 [+0.06, +0.34] | 81% | 19% |
| Every token T = 2 with the answer check only | 2.73 | 1.19 | 1.05 [−0.09, +0.37] | 82% | 13% (5% prompt kept) |
| **Complete checked policy** | **1.01** | 0.44 | 0.39 | 35% | 7% (**58% prompt kept**) |

- **By the fixed rule, sampling behind the first token helps.** It gives 0.38 more different valid kinds in each category (3.1 to 3.5) for 3 points more invalid answers.
- **The gain is far too small, because the encoder is often almost sure.** In 24 of 89 categories the effective number is at most 1.5. There the strongest answer has a median probability of 92%: *Leotard* for a dancewear item, *Limestone* for a quarried product, in 16 of 16 seeds. A 1% gate and T = 2 cannot open such a distribution.
- **The question whether a prompt is open fails.** It calls 56% of the unseen categories and 55% of the open prompts closed.
- **The answer check is a weak filter with a price.** It removes a third of the invalid answers and also 14% of the valid ones, 17% of the rare ones.

[Protocol](../experiments/krea2-every-token.md), fixed before the run. Encoder only, 57 s of 120 s, 14.3 GB, all 177 prompts complete. No images, no training.

**Main limits.** Names judged by a language model, not images. Earlier research in this project has used the 89 categories; they are unused only in the first-token test. The threshold for openness rests on 12 fixed development prompts.

## 1. What sampling behind the first token adds

`every token, T 2` and `first token, T 2` have the same first token in every draw. So the whole difference comes from later tokens.

| Same first token, 1,424 pairs | Share |
|---|---:|
| Same answer | 72.5% |
| Another spelling or synonym | 8.9% |
| **Another valid visual kind** | **7.3%** |
| Another identity with the same picture | 0.1% |
| Invalid before, now valid | 1.1% |
| Valid before, now unreal or broken | 1.8% |
| Valid before, now too general | 1.4% |
| Valid before, now no member or against a condition | 0.8% |
| Valid before, now unfinished or cut short | 0.3% |
| Invalid both times | 5.8% |

- **The structural limit is real.** At T = 2 a category has 0.9 valid kinds that share their first token with another one, and 0.4 that share the first two. First-token sampling reaches none of them.
- **It was not the main limit.** The gain in different texts is 41% (4.8 to 6.7), in valid identities 16%, in visual kinds 12%.
- **Endings are no problem:** 0.9% unfinished. **Length is a small one:** 8% of the answers have more than four tokens, the limit of the [image test](krea2-recurrence-images.md). It should be eight.
- First-token sampling repeats its result of the [test before](krea2-first-choice.md) on other categories: 1.12 and 1.11 times the push.

## 2. All values

| | Push | First T 2 | Every T 1.5 | **Every T 2** | Falling | Checked answers only |
|---|---:|---:|---:|---:|---:|---:|
| Different texts | 5.0 | 4.8 | 5.8 | 6.7 | 6.2 | 5.7 |
| Different valid identities | 3.1 | 3.4 | 3.6 | 3.9 | 3.8 | 3.7 |
| **Different valid visual kinds** | 3.0 | 3.1 | 3.2 | **3.5** | 3.4 | 3.3 |
| Two seeds give two different valid kinds | 31% | 35% | 32% | 35% | 35% | 36% |
| Leading kind | 53% | 55% | 55% | 50% | 52% | 53% |
| Repeats the default | 55% | 56% | 55% | 48% | 50% | 50% |
| Too general | 11% | 8% | 8% | 9% | 8% | 8% |
| Rare kinds | 1.8% | 3.3% | 3.4% | 3.6% | 3.3% | 4.0% |
| Better / same / worse than the push, categories | | 35 / 25 / 29 | 32 / 23 / 34 | **43 / 20 / 26** | 38 / 26 / 25 | 33 / 29 / 27 |
| Better / same / worse than first token T 2 | | | 18 / 43 / 28 | **31 / 51 / 7** | 25 / 58 / 6 | 28 / 44 / 17 |

**Different valid kinds of `every token, T 2` by draws:** 0.8 (1), 1.2 (2), 1.9 (4), 2.6 (8), 3.5 (16), 4.4 (32), 4.9 (48). The curve still rises. More kinds exist in the distribution, but they are rare in it.

## 3. The encoder as its own judge

Values: log probability of *yes* minus *no*. The threshold comes from development answers (10% of the valid ones rejected there).

| Different answers of the evaluation prompts | Wrongly accepted |
|---|---:|
| Unreal or broken (310) | 20% |
| No member (185) | 36% |
| Breaks a condition (115) | 56% |
| Too general (134) | 62% |
| Another thing for a fixed prompt (53) | 32% |

| | Wrongly rejected |
|---|---:|
| Valid (1,094) | 14% |
| Valid and rare (82) | 17% |

| Separation of valid from | all invalid | too general | against a condition | no member | unreal |
|---|---:|---:|---:|---:|---:|
| One question for everything (used) | **0.81** | 0.70 | 0.67 | 0.82 | 0.90 |
| Member and conditions | 0.80 | 0.55 | 0.72 | 0.84 | 0.90 |
| A real name | 0.60 | 0.64 | 0.30 | 0.41 | 0.80 |
| More specific than the subject | 0.72 | 0.66 | 0.72 | 0.77 | 0.73 |
| No question: probability of the answer itself | 0.71 | | | | |

(1 is perfect, 0.5 is chance.)

- **It finds broken names well, conditions badly.** The conditions are what a diversity method needs most.
- **It does not reject rare kinds much more than others**, but the sample is small.
- **On fixed prompts the answer check helps:** valid answers rise from 73% to 88%. The unchecked encoder replaces *a dalmatian* by *Boston Terrier* and *a giant sequoia* by *Sequoia sempervirens*, the coast redwood.

**Is the prompt open?** Separation 0.68. The encoder leans to *yes* for 79% of all prompts, also for *a tyrannosaurus rex*, and slightly to *no* for *a reptile with a shell*. The calibrated threshold is therefore high and closes many open prompts. The probability of its strongest answer does no better (0.54): a sure default is as common for open prompts as for fixed ones.

## 4. Retries

| 1,424 seeds of the unseen categories | Every token T 2, answer check | First token T 2, answer check |
|---|---:|---:|
| Mean attempts | 1.24 | 1.18 |
| Accepted at attempt 1 / 2 / 3 | 84 / 52 / 42% | 88 / 52 / 38% |
| Prompt kept after three attempts | 4.5% | 3.7% |
| Candidates for 16 seeds | 19.8 | 18.9 |
| Different valid kinds | 3.35 | 2.87 |

- **At the same number of candidates, unchecked sampling finds more kinds:** 3.8 against 3.35. So the check buys fewer invalid answers. It does not buy variety.
- In the complete policy, 56% of the seeds keep the prompt because it counts as closed, and 1.7% because no draw passed.
- **Cost:** one additional encoder pass for each attempt, and one for the openness of the prompt. In this batched run, 12.5 s for all 34,161 draws of all arms and 35 s for 10,717 questions (four for each different answer, a policy needs one).

## 5. Stable choice

16 categories ran again, each alone in its batch. **4 to 6% of the answers changed**, with equal noise. The cause is rounding in the encoder that depends on the batch. So a semantic seed alone does not fix the choice. The chosen token sequence must be stored once for prompt, seed and policy, and reused in every pass.

## 6. Labels

One independent model labeled 1,738 answers in random order without arms or check values, after the policy was frozen and published. A second one repeated 30 prompts (354 answers): same letter 95%, same on valid or not 97%. For the 24 shared categories both give the same order of T = 2 before first token. Bare halves of *A or B* prompts (*Mackerel* for a tuna or mackerel) count as too general. This is strict and equal for all arms.

## 7. Which limit is left?

| Possible limit | Evidence | State |
|---|---|---|
| Kinds behind one first token | 12% more kinds when opened | Real, now removed |
| Ending, length | Below 1% broken; 8% longer than four tokens | No limit with eight tokens |
| Gate | A median of 5 first tokens inside. In sure categories it shuts everything else out. A wider gate adds invalid answers, as the ungated push showed before | Partly |
| **Shape of the preference** | 27% of the categories have almost one answer, with 92% probability | **Main limit** |
| Wording: *Which specific kind is it?* asks for one best answer | Not tested | **Probable cause of the shape** |
| Knowledge of the encoder | Not tested. The data do **not** show that it knows few kinds | Open |

**Independent draws answer the same question again and again.** Each draw asks for the best single answer and does not know the others. More noise mainly moves probability to wrong names. Published work on language models reports the same collapse for requests that ask for one answer, and more variety when one request asks for several answers together ([Zhang et al., Verbalized Sampling](https://arxiv.org/abs/2510.01171)).

## 8. Consequences

- **Every-token sampling at T = 2 with a 1% gate is the best training-free sampler so far.** Its gain does not yet justify images.
- **No small adapter for validity and openness yet.** Variety is the first missing part. An adapter that rejects answers cannot create it.
- **The openness question must not stand in front of the choice.** It removes more than half of the useful cases. The place in the prompt and an explicit setting by the user stay possible alternatives.

## 9. One recommendation

**Done, see the [result](krea2-enumeration.md): ask the frozen encoder once for several *different* kinds, and let the semantic seed pick one. One encoder-only run of at most 2 GPU minutes.** The encoder then sees what it has already named and must leave the default. That is sampling without repetition inside one answer.

| Arm | |
|---|---|
| Every token T = 2 | Reference |
| One request for 16 different kinds, strongest tokens, seed picks the position | Does the wording open the sure categories? |
| The same, sampled at T = 1 for each seed | Variety between lists |
| The first arm with the answer check | Invalid late positions |

On the same development categories and prompts and on all 132 unseen categories. Main value as here, with validity by position in the list. For fixed prompts, a list that only repeats the subject could also show that nothing is open.

**This stays inside the encoder:** the list is made anew for each prompt by the frozen encoder, no stored names, no other model. It is nevertheless closer to a prompt expansion than one internal choice, because several names exist before one is picked. Whether that is acceptable as a final mechanism is a decision about the project. As a test, it separates *wording* from *knowledge*, and nothing else does that so cheaply.

| Outcome | Next |
|---|---|
| At least 1.5 times the push, invalid answers at most 5 points more | Images from this policy |
| Many kinds, more invalid ones | The check gets a real task, learned if necessary |
| No more kinds | The encoder's knowledge or this kind of request is the limit. Then compare with kinds that Krea 2 draws by name |

## Repeat

`python -m semantic_expansion.slots.every_token measure`, `ask`, `calibrate`, `ask`, `judge`, then `limits.py`. Files: [`results/krea2-every-token/`](../../results/krea2-every-token/) with all draws, check values, labels of both raters, frozen policy and values for each category.
