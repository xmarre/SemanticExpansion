# Krea 2's frozen text encoder: it knows many kinds and chooses few

**Result: the knowledge is there, and a text request can reach it at the place of the slots. The encoder's own choice is narrow, and it forms late in the network.** No training, no images. Protocol: [`krea2-encoder-knowledge.md`](../experiments/krea2-encoder-knowledge.md). Numbers: [`summary.json`](../../results/krea2-encoder-knowledge/summary.json), labels: [`labels.txt`](../../results/krea2-encoder-knowledge/labels.txt).

**The verdicts depend on labels that a language model wrote and no person checked.** With listed names only, no condition passes. The labels were committed before any count was read.

## Knowledge, choice and access

12 development categories, 128 draws each.

| Condition | Valid answers | Listed names only | Identities, median | Dominant identity, median | Effective identities, mean | Verdict |
|---|---|---|---|---|---|---|
| `krea-place`: `P,` | 8% | 3% | 2 | 67% | 3.5 | fail |
| **`krea-cue`**: `P, for example` | 34% | 16% | 3 | 84% | 2.6 | pass, narrow |
| `krea-cue-specifically` | 53% | 18% | 7 | 46% | 5.1 | **pass** |
| `krea-cue-photo` | 47% | 21% | 5 | 60% | 3.2 | pass, narrow |
| `krea-cue-light` | 37% | 19% | 3 | 60% | 3.0 | pass, narrow |
| `krea-header`: description | at least 18% | 18% | 2 | 91% | 2.3 | fail |
| `krea-ask`: instruction | 90% | 37% | 4 | 78% | 2.4 | pass, narrow |
| `chat-cue` | 39% | 15% | 4 | 75% | 4.5 | pass, narrow |
| `chat-ask` | 92% | 31% | 3 | 70% | 3.0 | pass, narrow |
| `chat-ask-other` | 98% | 30% | 4 | 77% | 2.1 | pass, narrow |

- **Knowledge: shown.** The list gives 13 valid identities in the median category. The model accepts 92% of the listed names and rejects 94% of names of another category.
- **Choice: narrow.** Asked for one member, it gives a valid kind in 90 to 98% of draws, but about 2 to 3 effective identities. With `krea-ask`, 128 of 128 answers for a two-wheeled vehicle are `bicycle`, and 127 of 128 for a pasta shape are `spaghetti`.
- **Access: open, but it depends on the request.** The fixed reading for `krea-cue` is "one dominant kind after a fixed request at the place of the slots". One of four wordings is varied, just below the 50% limit.
- **Krea 2's system text is not the barrier.** With and without it, the results are similar for the cue (34% and 39%) and for the instruction (90% and 92%).
- **Without a request, almost nothing is chosen** (8%).
- **Position and instruction are not separated.** `krea-ask` changes both. An instruction before the closing template tokens was not tested.

### Differences between categories

After the cue, the valid share is 92% for animal-drawn vehicles and 80% for two-wheeled vehicles, and 0 to 1% for a dress, a coat and a pasta shape. There the model continues with a description of the object. A mean over categories hides this.

### Meaning and wording

| | `krea-cue` | `specifically` | `photo` | `light` |
|---|---|---|---|---|
| Effective phrases | 4.2 | 15.6 | 7.2 | 6.7 |
| Effective identities | 2.6 | 5.1 | 3.2 | 3.0 |
| Agreement with `krea-cue` | 1 | 0.58 | 0.70 | 0.66 |

- Two halves of the same draws agree at 0.78 for `krea-cue`. The other wordings agree less with it, so wording and context change the choice beyond the sampling noise.
- A large part of the variation in phrases is variation of words and invalid text.
- Invalid answers after the cue: 63% wrong, mostly sentence parts and unrelated objects; 2% general.

### The two prompts of the image tests

| Prompt | Condition | Valid | Most frequent identities |
|---|---|---|---|
| `tropical plants` | `krea-cue` | 30% | banana 13, fern 8, coconut palm 7, palm 3 |
| | `krea-ask` | 100% | palm 68, Pandanus 28, coconut palm 23, banana 6 |
| | `chat-ask-other` | 100% | banana 121, palm 3 |
| `a geological formation` | `krea-cue` | 41% | rock outcrop 14, cliff 10, mountain 9, cave 7, canyon 6 |
| | `chat-ask-other` | 84% | canyon 102 |

**The encoder's favorite tropical plants are palms and banana.** A banana-like plant is also the dominant plant of the generic images. This is a parallel and no proof of a common cause. For the target domain, sampling the encoder's own distribution would mostly repeat the known narrow scene.

## Where the choice stands in the network

Next-token distribution read from each tap, at the position where a name starts:

| Tap | `krea-cue`: agreement with the last layer | Probability on own listed names | `krea-ask`: agreement |
|---|---|---|---|
| 2 to 23 | 0.3 to 2.8% | at most 0.1% | at most 0.1% |
| 26 | 12% | 5% | 0.3% |
| 29 | 25% | 12% | 0.3% |
| 32 | 33% | 15% | 0.4% |
| 35 | 59% | 22% | 19% |
| Last layer, not read by Krea 2 | 100% | 32% | 100% |

- After the cue, the choice can be read in the last four of Krea 2's 12 taps. After an instruction, it is visible almost only at tap 35.
- **At this position the state holds a distribution over kinds, and not one kind.** Sampling a word makes the choice.
- A token of a real name carries its identity from the first layer on. A row that lets the encoder choose has it in the late taps only. Whether the image model can use such a row is **not known**.
- A low value does not prove absence, because this reading is linear and made for the last layer.

**Chosen names against working states.** 74 different valid names were read after the cue and in the form that works in images. All 74 are recognized: distance 0.11 to the same name and 0.71 to the nearest other name. The cue does not disturb a name that stands as a word. This says nothing about rows without a word.

## The failed module again

| Possible failure | Judgement | Evidence |
|---|---|---|
| Pretrained knowledge | **Not the cause** | List, instruction and recognition |
| Access to it | **Partial cause, open** | A text request works at the place of the slots. A learned vector was not shown to work |
| Stochastic input | **Not isolated** | With the adapter off, the trained vectors reach no listed name. They were trained with the adapter |
| Adapter | **It learned a lookup** | Training names and no withheld name |
| Training objective | **Shown to be misaligned** | See below |
| Representation measure | **Blind to unlisted kinds, but not the main explanation** | See below |

**Objective.** The loss gives a withheld real name 0.728. The average of the category gets 0.368, and a target gets 0. These values compare complete sets in a balanced assignment. They are not a penalty for a single unlisted name: a repeated listed name costs almost as much ([check](krea2-tap-transfer.md#training-objective-corrected)). The misalignment is this: **whenever the right target is not known, the average is the cheapest answer.** A new category is such a case, so nothing rewards other knowledge of the encoder.

**Measure.** Each real name of 36 categories was read as if the lists lacked it:

| | Nearer to a name than to the average | Nearest name in the category | Distance to the average |
|---|---|---|---|
| Real names, left out, near and far | 24% and 26% | 52% and 59% | 0.63 and 0.59 |
| States of the module, near and far | 4% and 3% | 63% and 86% | 0.47 and 0.44 |

- The measure cannot recognize a valid unlisted kind. Its hit rate is about *listed* names only.
- The states of the module still differ from left-out real names. They are nearer to the average, and name-like states are 5 to 8 times rarer. If valid unlisted kinds behave like left-out names, they are at most about 12 to 19% of the states. This is a rough limit and depends on that assumption.
- The conclusion "no transfer of listed kinds" stands. "No kind at all" was too strong.

## Consequences for the architecture

1. **The encoder's native distribution is a poor teacher for diversity.** It is mostly valid and narrow. Copying it would replace one default by another.
2. **Its knowledge as a set is a useful teacher.** The list contains far more kinds than the draws. Offline lists for many categories, with equal weight for each kind, keep the validity and remove the preference. This is supervision and no runtime vocabulary.
3. **The objective must reward a clear choice inside the category, also for unlisted kinds.** Larger lists alone do not solve this. Several objectives were [compared later](krea2-tap-transfer.md#training-objective-corrected).
4. **The late choice is the central interface question.** A single added row without a word can carry an encoder-made choice only in the late taps. If the image model needs the early taps, an internal mechanism must feed the choice back as an input to a second pass, or write the early taps itself. The failed adapter had to do the second, which favors a lookup. This is a hypothesis.

## Recommended next experiment

**Done since: [late taps alone transfer a plant only in part](krea2-tap-transfer.md).** That result holds the current recommendation. The plan was:

**Can late taps alone carry a kind into the image?** It decides between two designs before any further training. It needs approval, because it generates images.

| Part | Content | Cost (estimate) |
|---|---|---|
| 1. States, no images | Real names with taps 26 to 35 from the name and taps 2 to 23 from a neutral word of equal length, and the reverse. Does the fused state still read as its name? | 2 to 3 min |
| 2. Images, Turbo | Added name rows for 2 plants that work by name: complete, late taps only, early taps only, neutral word. 4 forms × 2 plants × 4 seeds = 32 images | about 5 min with loading |

| Outcome | Consequence |
|---|---|
| Late taps carry the plant | One row can use a choice that the encoder makes. Train rows on such choices, with set-based targets |
| Only complete rows work | A row needs its identity from the input on. Study a feedback of the choice as a continuous vector, before any new slot training |
| Early taps carry the plant | The late choice is of no use. A module must write the early taps, so encoder knowledge has to come through targets only |

Part 2 with 8 pairs for each form detects only large effects. Not recommended now: training on the encoder's own distribution, the remaining slot arms, and names sampled at runtime.

## Run and limits

- 11.7 minutes with the models in use. This is **above the estimate of 5 to 8 and the budget of 10 minutes**. The repetition on 102 training categories did not run, so the result rests on 12 categories.
- Peak 22.1 GiB on the whole card. Model files and the folder of the slot run are unchanged.
- Labels: 2,935 answers. An answer with two alternatives counts as the first. Named persons count as their occupation. Models of one vehicle type count once if the type also occurs, which lowers the number of kinds for military vehicles.
- The control for a toy is weak: 31% of the names of the next category were rejected, because many of them are also toys.
- The FP8 file was expanded to bfloat16. Its effect on the probabilities is not measured.
- Predicting a name in the vocabulary does not show that the image model receives an identity.
