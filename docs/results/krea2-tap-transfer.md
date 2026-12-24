# Krea 2 Turbo: late taps carry part of a plant's identity, early taps none that is visible

**Result: a complete name gives its plant in 7 of 8 images, late taps alone in 2 of 8, early taps alone in 0 of 8.** By the fixed rules, the control is valid, `late` is **partial** and `early` shows **no transfer**. Exploratory: two plants, four seeds, labels blind to the arm by the model that designed the test.

Protocol: [`krea2-tap-transfer.md`](../experiments/krea2-tap-transfer.md). Data: [`results/krea2-tap-transfer/`](../../results/krea2-tap-transfer/).

## Images

![All 32 images: one row for each arm, one column for each plant and seed](../../results/krea2-tap-transfer/sheet.jpg)

`C` is a confirmed target plant, `pods` a cacao pod on a plant of another form, `–` an absent target. No target is probable, so confirmed and confirmed plus probable give the same counts.

| Added rows | Cacao 2104 | 2105 | 2106 | 2107 | Lantana 2104 | 2105 | 2106 | 2107 | Confirmed |
|---|---|---|---|---|---|---|---|---|---|
| `name`: all taps | C | C | C | – | C | C | C | C | **7 of 8** |
| `late`: taps 26 to 35 | pods | pods | – | – | C | – | – | C | **2 of 8** |
| `early`: taps 2 to 23 | – | – | – | – | – | – | – | – | **0 of 8** |
| `neutral` | – | – | – | – | – | – | – | – | **0 of 8** |

- `name` against `neutral`: 7 wins, 0 losses, p = 0.016. `late` against `neutral`: 2 wins, p = 0.5. `name` against `late`: 5 wins, 0 losses, p = 0.06. All two-sided sign tests.
- **For cacao, late taps brought the pods but not the plant.** In both images, ribbed pods hang from a plant with banana-like leaves. By the label rules such a blend is ambiguous and not confirmed.
- Not planned: counting pods and flowers on any plant gives 7, 4, 0 and 0 of 8 in the order of the table.

| Property, 8 images each | `name` | `late` | `early` | `neutral` |
|---|---|---|---|---|
| Related but wrong identity | 0 | 0 | 0 | 0 |
| Hybrid or malformed | 0 | **2** (cacao) | 0 | 0 |
| Morphology of the confirmed target correct | 7 of 7 | 2 of 2 | – | – |
| Category kept | 8 | 8 | 8 | 8 |
| Tall banana-like default plant present | 6 | 5 | 8 | 8 |
| Good technical quality | 8 | 8 | 8 | 8 |
| Content from the neutral phrase | 0 | 0 | 0 | 0 |
| Background kept / partly / replaced | 3 / 2 / 3 | 1 / 3 / 4 | 4 / 2 / 2 | reference |
| Arrangement kept / partly / replaced | 0 / 4 / 4 | 0 / 4 / 4 | 3 / 5 / 0 | reference |
| Croton, ti plant or Calathea confirmed (not planned) | 4 | 4 | 3 | **0** |

- One `late` image is a painted illustration. All others look like photographs.
- `late` changes the scene as much as the complete name, also where the target is missing. Missing targets are therefore not a missing effect.
- **Unplanned observation:** red and patterned foliage plants appear in 11 of 24 images with name taps and in 0 of 8 neutral ones. The same two or three kinds recur, so this looks like one new preference and not like wider coverage. A random change of equal length was not part of the image test, so an unspecific disturbance is not excluded.

## States

15 plants. Mean values. Position 0 is the neutral state, 1 the complete name.

| | `name` | `late` | `early` | `neutral` |
|---|---|---|---|---|
| Position after the projector | 1 | **0.63** | **0.37** | 0 |
| Position after the whole text stage, cacao and lantana | 1 | 0.59 and 0.59 | 0.37 and 0.40 | 0 |
| Distance to the complete name, relative | 0 | 0.58 | 0.77 | 1 |
| Nearest name is the right one | 15 of 15 | 15 of 15 | 15 of 15 | – |
| Reads as the name within the margin limit | 13 of 15 | **9 of 15** | 0 of 15 | – |
| Nearest category is the tropical plants | 6 of 15 | 6 of 15 | 6 of 15 | 0 |
| Late taps fit the early ones: error rank among natural names | 0.62 | **0.90** | 0.86 | 0.66 |
| Length after the projector: rank among natural names | 0.54 | 0.61 | 0.13 | 0.43 |

- **Late taps carry more of the name, but not all of it.** They make 63% of the way with 4 of 12 taps.
- **Longer names survive better.** With late taps, 8 of 9 names with three tokens read as the name, and 1 of 6 with two tokens. This matches lantana (three tokens) and cacao (two tokens). With two image plants it is a hint only.
- **The mixed states are unusual but not anomalous by the fixed rule.** Early and late taps fit together worse than in 90% of natural names. Only Monstera exceeds 99%. No single tap has an unnatural length, because each tap comes from a real token.
- The category measure is weak here: the complete names pass it in only 6 of 15 cases, because the word list has other plant categories.

### Does the fusion favor one group?

| | Early taps | Late taps |
|---|---|---|
| Relative change of the taps, neutral to name | 78% | 28% |
| Size of the fused change | 0.58 | 0.77 |
| The same with random changes of equal length | 0.60 | 0.73 |
| Way towards the name | 0.37 | 0.63 |

- **The late taps have more effect for each unit of change, for any direction.** The random control shows the same. The fusion does not amplify the direction of a name in particular.
- **Early and late effects almost add up.** The interaction is 0.17 of the whole change. Strong nonlinearity in this part is not a good explanation for the losses.
- **Single taps:** 29 and 32 give 0.30 and 0.28 of the way, 23 gives 0.18, 26 gives 0.10. **Tap 35 gives nothing** (–0.04), although the coming choice of the encoder is [most readable there](krea2-encoder-knowledge.md#where-the-choice-stands-in-the-network).

## What this shows

| Claim | State |
|---|---|
| Late taps of a read name can transmit identity | **Supported, incomplete.** 2 plants, and 2 more images with the pods |
| Late taps are enough in general | **Not supported** |
| Early taps are useless | **Not shown.** They add 37% of the way, and without them most targets are lost |
| Late semantic computation is useless | **Not shown** |

**Why `late` is only partial.** The simplest explanation is an incomplete signal: the state stops at 63% of the way, and the images show parts of the plant. A poor fit between the tap groups also remains possible. A blend of all taps at 63% would separate these two. It was not tested.

## Three kinds of states

| | 1. Before the choice | 2. After a real name | 3. Generated without a word |
|---|---|---|---|
| Content | A distribution over next tokens | One kind | Whatever the module writes |
| Early taps | Those of the last request token | The name tokens | Depends on the input vector |
| Rows | One, for all kinds | One for each name token | Free |
| Evidence in images | None | Complete: 7 of 8. Late taps: 2 of 8 | None |

This test is about column 2. **It gives an upper guide for column 1, and not a proof:** if the late taps of a finished name carry its plant only in part, an unfinished choice in the same taps will hardly do better. The two states also encode different things: the word to come, and the word just read.

| Missing between | Needed |
|---|---|
| 1 and an effect in the image | **Selection:** one kind out of the distribution, different for each seed. **Recoding:** from "next word" to "this word". **Early taps** that agree. **Several steps** for names with more than one token |
| 3 and an effect in the image | An input that the encoder reads as one kind, a test that recognizes kinds without a list, and complete, natural taps |

## Training objective, corrected

The earlier statement "a valid kind outside the list costs twice as much as no kind" was too general. It compared complete sets. The new check uses 46 groups of training categories. Half of the names are targets, the other half are valid kinds that the objective does not know.

| Answer | Balanced assignment, whole set | One state replaced | Nearest target | Energy distance |
|---|---|---|---|---|
| Unlisted valid names | 0.69 | 0.75 | 0.66 | **0.00** |
| One listed name, repeated | 0.59 | 0.59 | 0 | 0.49 |
| Average of the targets | **0.37** | **0.37** | 0.32 | 0.34 |
| Blends of two targets | 0.27 | 0.48 | 0.19 | –0.06 |
| Random, with the usual spread | 0.58 | 0.61 | 0.56 | –0.09 |
| Names of another category | 0.93 | 0.96 | 0.91 | 0.24 |

Lower is better.

- **The assignment has no special penalty for unlisted kinds.** It punishes every state that leaves a target uncovered. A repeated *listed* name also costs far more than the average.
- **The average is the cheapest answer whenever the right target is not known.** A new category is such a case. That is the actual misalignment.
- **A larger list does not change this.** More names in a category leave the average as the cheapest uncertain answer. More categories can help transfer, but not through this point.
- **An energy distance between sets repairs one part.** It rates unlisted names better than the average, one repeated name and another category in all 46 groups.
- **It does not repair specificity.** It rates blends (78% of groups) and random states with the usual spread (100%) better than real unlisted names. No tested distance does better on both.

**Consequence:** coverage can come from a comparison of distributions. "Is this one real kind?" needs a different signal. A candidate is the encoder itself as a reader: the state should give one clear answer to a fixed question, different seeds different answers, and all of them members of the category. This needs no name list. It is a hypothesis, and such a score can be fooled by unnatural states.

## Architectures compared

| Mechanism | For | Against | Position |
|---|---|---|---|
| Late-tap change alone | Late taps carry most of the effect | Only partial transfer even with ideal states. Hybrids | **Not as the only path** |
| **Continuous feedback and a second encoder pass** | Complete states work, and the encoder computes all 12 taps in agreement. The fed-back vector depends on the category, unlike the input vectors of the first module, which depend on the seed only | Unknown whether a vector between vocabulary entries reads as a kind | **Leading candidate** |
| Learned complete states | Can write all taps | Needs its own knowledge. The first module learned a lookup | Second. Possible as a small correction |
| Change of the selection inside the encoder | Works on the encoder's own narrow choice | Does not reach the image without feedback | **Part of the leading candidate**, for diversity |
| Distribution over kinds as an ordered list | The encoder lists 13 kinds and samples 2 to 3. In a list, each item has seen the earlier ones | Sampled words would be prompt expansion | Use the principle: later slots read the earlier ones and avoid them. Untested without words |

**Candidate design:** request rows after the prompt, a seeded shift of the choice state, a small map to an input vector, a second pass over the new rows, and complete taps from there. The rows stay ordinary conditioning.

**Boundary.** Feeding back one chosen token vector is prompt expansion, also without visible text. The design is internal only if the vector need not be a vocabulary entry.

## Recommended next experiment

**Done since: [soft choices near one token are read as a kind, a linear map is not](krea2-continuous-feedback.md).** That result holds the current recommendation. The plan was:

**Can a continuous vector, computed from the encoder's own state before the choice, be read as one valid kind in a second pass?** Inference only, no images, no gradient training. It needs approval.

| Form of the fed-back vector | Role |
|---|---|
| The vector of one sampled token | Reference. This is prompt expansion |
| Probability-weighted mean of token vectors | Blend control |
| Seeded soft choice at several sharpness levels | How much blending can be read as one kind? |
| **Linear map from the state before the choice** (closed-form fit on training categories, with a seeded shift) | The candidate without a vocabulary step |
| Random vector of equal length | Negative control |

For 12 development categories and the two target prompts, measure: valid kinds, specificity, different kinds over seeds, natural range of all taps and distance to the nearest vocabulary vector. **In the same run, test the encoder as a reader on known answers:** does it rate real unlisted names above averages, blends and random vectors? This is where all distances fail.

| Outcome | Next |
|---|---|
| The linear map gives specific and varied kinds | Image test of these states, then a small trained map with the reader as objective |
| Only sharp choices work | The choice needs a discrete step. Then decide openly whether an internal codebook is acceptable |
| Only token vectors work | Feedback without words is refuted in this form. Return to learned complete states |
| The reader fails on known answers | No training objective is ready. Do not train |

Estimate: 5 to 8 minutes of GPU time, with the same built-in stop. The last estimate for a language measurement was too low (11.7 minutes against 5 to 8), so a limit of 15 minutes is safer.

Lower value now: more plants for the late taps, and the blend at 63%. They would refine this result and not change the choice of the next design.

## Run and limits

- One process, 5.1 of 15 minutes with loading: 56 s loading, 32 s states, 206 s images. 32 images, no failures, no repetition. Peak 60 GiB on the whole card. Model files and the slot run are unchanged.
- The four arms of one plant and seed share noise, prompt rows, closing rows, token count, positions and mask. They were one batch.
- **Blinding was partial.** The labeler is the language model that designed the test. It knew both targets and the arms, but not the arm of an image. Both label sets were committed before the key was opened. No person checked them.
- The archive of the second pass revealed which images were neutral. The first pass was already fixed.
- Eight pairs detect only large effects. An arm with a true rate of 25% gives 2 of 8 most often, and one with 50% gives 2 or fewer in 14% of cases.
- No unchanged image was made for these seeds. The effect of the neutral phrase against the plain prompt is not measured.
- FP8 text encoder, expanded to bfloat16. One checkpoint, one prompt.
