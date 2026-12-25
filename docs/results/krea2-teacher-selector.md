# The encoder's first-token output is not a usable teacher for the selector

**The gate failed, so no selector was trained.** The mean code of all kinds, weighted by the encoder's own output, ranks valid above related wrong kinds in 0.633 [0.553, 0.709] of the pairs. The limit was 0.65. A blind reading of the teacher's own choices then showed a larger fault that the gate cannot see: **8% of them are valid and 71% are unrelated.** As training targets they would have replaced lists of which 98% were read as valid.

Exploratory. [Protocol](../experiments/krea2-teacher-selector.md), fixed before the gate. The reading was added after the gate and fixed before it was drawn. CPU only, about 46 seconds. No GPU, no images, no encoder pass.

## The gate

74 unseen categories. Mean over categories, 95% interval over categories.

| Point in the code space | Valid kind lies closer | Minus linear map |
|---|---:|---:|
| **Teacher-weighted mean, the gate** | **0.633** [0.553, 0.709] | **+0.126** [0.035, 0.223] |
| Linear map | 0.507 [0.419, 0.590] | |
| Teacher, judged pair left out | 0.618 [0.536, 0.699] | +0.112 [0.020, 0.210] |
| Teacher, trained kinds only | 0.632 [0.553, 0.708] | +0.125 [0.036, 0.219] |
| Teacher, shared first tokens not split | 0.637 [0.556, 0.714] | +0.130 [0.041, 0.226] |
| Teacher, common direction of all codes removed | 0.619 [0.540, 0.695] | +0.113 [0.017, 0.212] |
| First tokens alone, no code | 0.702 [0.622, 0.779] | +0.195 [0.099, 0.290] |

- **Verdict: failed, below the level.** The condition against the linear map held. The limit lies inside the interval, so the data do not show that the true value is below 0.65. The fixed rule decides by the mean.
- **The surrounding kinds carry most of the effect.** Without the judged pair, 0.618 of 0.633 remains. The code space can hold a part of the relation as a direction. The failure does not show that the code space is incapable.

## The teacher's own choices

One blind reading of 100 categories and 598 pairs together with the present flow, the linear map and listed kinds. The letters were published before the key.

| Share of the answers, unseen categories (60) | Valid | Sibling | Contradicts a word | Associated | Unrelated |
|---|---:|---:|---:|---:|---:|
| **Teacher**, 3 draws each | **0.08** [0.04, 0.13] | 0.08 | 0.01 | 0.12 | **0.71** |
| Present flow, 3 draws each | 0.22 [0.14, 0.31] | 0.42 | 0.12 | 0.07 | 0.17 |
| Linear map, no choice | 0.47 [0.33, 0.58] | 0.30 | 0.12 | 0.10 | 0.02 |
| Listed kinds, control of the reading | 0.98 [0.95, 1.00] | 0 | 0 | 0.02 | 0 |

- Teacher minus flow: −0.14 [−0.22, −0.06]. Teacher minus linear map: −0.38 [−0.51, −0.26]. **Fixed verdict: too noisy as a source of targets.**
- On 40 training categories, the teacher is valid in 22% [14, 29] and unrelated in 63%.
- An earlier reading had judged 96 of these pairs. Both readings agree on valid or not in 87 of them.

**Why it chooses so badly.** The first token of a name is often only a fragment. *Italian dessert* gives *affenpinscher*, probably through *affogato*. *Pakistani dish* gives *pakol*, a hat, probably through *pakora*. *Ballroom dance* gives *foxtail millet*, probably through *foxtrot*. These examples were picked after the key and only illustrate. A second possible cause is the weight itself: it is a ratio, so it can raise rare fragments. This reading does not separate the two.

**Why the ranking still looked good.** Two facts are true together. Within a few *related* candidates, the first token prefers the valid one in 70% of the pairs. Among 10,067 kinds, the many wrong ones take most of the weight. In the mean code, unrelated kinds point in many directions and partly cancel. A selector must commit to *one* kind, so it would learn them. **A good ranking of related pairs, or a good mean, does not show that single draws are valid.** Each future teacher needs the reading of its draws first.

## Limits of the first token, measured

| | Trained kinds | All kinds |
|---|---:|---:|
| Kinds | 10,067 | 14,001 |
| Different first tokens, so different scores | 3,747 (0.37 for each kind) | 4,469 (0.32) |
| Kinds that share their first token | 81% | 85% |
| Largest group | 84 | 116 |

| Teacher on training prompts, median | Whole categories (3,072) | Narrower requests (4,325) |
|---|---:|---:|
| Effective kinds | 67 | 44 |
| Effective first tokens | 33 | 20 |
| Largest share of one kind | 11% | 15% |
| Share of the ten largest kinds | 50% | 58% |
| Weight on first tokens of several kinds | 53% | 54% |
| Weight on first tokens of ten or more kinds, split / not split | 3% / 20% | 3% / 17% |
| **Weight on the listed kinds** | **12%** | **4%** |

- **Repeated first tokens do not dominate after the correction.** Without it, they would take 84% of the weight instead of 53%, and the large groups 20% instead of 3%. The correction shares the weight, but it cannot tell which kind of a group is meant.
- **The distribution is wide, but width is no merit here.** 67 effective kinds are mostly unrelated ones. The narrow choice of the encoder's free answers (2 to 5 effective kinds) is therefore not repeated, but at the cost of validity.
- **Explicit constraints are the strongest positive finding.** For *a dog breed bred to hunt game* the teacher ranks the kinds that fit above the others of the category in 0.704 [0.696, 0.712] of the pairs, over 1,022 training categories. With the whole category as the prompt it is 0.511. So the encoder does react to the added words, and even the first token shows it, as long as the candidates are already the right ones.

## What this changes

| Part | State |
|---|---|
| First-token score | **Fails as a source of targets**, measured without a code, reader or selector |
| Candidate kinds | The score has use only among candidates that already fit the topic |
| Geometry of the codes | Not shown to be the limit. It keeps a part of the relation |
| Concentration of the teacher | Not the main fault. It is too noisy, not too narrow |
| Training length, form of the selector | **Not tested**, because nothing trained |
| Supervision in general | **Open.** This is one teacher, not evidence against better targets |

- The statement "the relation is lost between the encoder and the code" stays limited to *related* candidates. The encoder's output does not give a better *open* choice than the linear map: it is much worse.
- The linear map finds a valid kind about twice as often as the flow, in both readings (47% and 51% against 22% and 24%). It has no choice and no diversity.
- The narrow miss of the gate is not what stands against the training. A value of 0.66 would have passed the gate and released a training on targets that are mostly unrelated. The gate was too weak for this question.

## Recommended next experiment

**Done: [result](krea2-whole-name.md).** The whole name beats the first token but misses the limit. The proposal was:

**One test of the whole name, without training.** The frozen encoder gives the probability of the complete name after the prompt, minus the mean over a fixed set of other prompts. It scores only candidates that already fit the topic: the 300 trained kinds nearest to the linear map's point, in the 60 read categories. A blind reading then judges 3 draws for each category against the first-token score on the *same* candidates and against an even draw from them.

| Outcome | Next |
|---|---|
| At least 0.5 valid, and better than both controls | It is a usable teacher. Train the two matched selectors with it |
| Better than an even draw, but not than the first token | The restriction to candidates does the work. Use the cheaper score with it |
| Otherwise | End the line of teachers from the encoder's likelihood. The next step is then new training text |

It needs encoder passes, which are not covered by any approval so far: about 100,000 short sequences, at most 5 GPU minutes by estimate, not measured. No training, no images, no download.

Kept as later directions: a separate score for compatibility, apart from the random choice of the kind.

## Limits

- One reading by one language model. It had no access to the key, but may know the background of the project. It accepted 98% of the listed kinds.
- The teacher could choose trained kinds only, the flow and the linear map all stored kinds. A valid kind that was never trained was out of its reach. This lowers its values somewhat. On training categories, where valid trained kinds always exist, it reaches 22%.
- One form of the weight was tested. A sharper one could be more often valid and less varied.
- The categories have informed earlier design. The 25 unseen categories without any reading were not used and stay reserved.

## Reproduce

`python -m semantic_expansion.slots.teacher_selector gate --base ... --widths ... --text-encoder ... --tokenizer ...`, then `choices` with the same paths, `draw-choices` and `score-choices`. Values: [`results/krea2-teacher-selector/`](../../results/krea2-teacher-selector/). The stored states are not in the repository.
