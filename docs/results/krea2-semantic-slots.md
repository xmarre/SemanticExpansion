# Learned semantic slots on Krea 2: first trained module

**Result: the module learned its training names and did not transfer to unseen categories.** It carries the *category* of an unseen prompt over, but no listed kind. The measure cannot recognize a valid kind that the lists lack ([later check](krea2-encoder-knowledge.md#the-failed-module-again)), but the states also lie nearer to the category average than such names do. No image was generated. Protocol: [`krea2-semantic-slots.md`](../experiments/krea2-semantic-slots.md). Numbers, rounded: [`encoder-adapter.json`](../../results/krea2-semantic-slots/encoder-adapter.json) and [`first-part.json`](../../results/krea2-semantic-slots/first-part.json).

## Result of `encoder-adapter`

| Categories (12 each) | Hit rate | Hits | Names, median | In the category | Same, wrong prompt | Verdict |
|---|---|---|---|---|---|---|
| Seen in training | 30.7% | 236 of 768 | 4 | 77% | not measured | trained (limit 25%) |
| Development | 1.0% | 8 of 768 | 0 | 62% | 1% | undecided |
| **Unseen, near** | **0.8%** | 6 of 768 | 0 | 54% | 0% | undecided |
| **Unseen, far** | **0%** | 0 of 768 | 0 | 77% | 7% | undecided |

- A pass needs a hit rate of 25%, 3 names in the median category and a clear difference to the wrong prompt. The unseen categories are far below the first two limits.
- **"Undecided" means no evidence of transfer here.** This reading was fixed before the module was evaluated, because random states around a category centre get the same label ([below](#why-the-baselines-score-zero)). It does not open the image stage.
- The 14 hits outside training are one name each in three categories: a pasta shape (7), a military vehicle (1), a writing instrument (6).
- 0 of 12 far categories have a hit. The upper 95% limit for the share of such categories is 22%. A rare effect is not excluded.

### Training

| Step | Loss | Hit rate, seen | Hit rate, development |
|---|---|---|---|
| 500 (evaluated) | 0.299 | 31% | 1.0% |
| 1000 | 0.212 | 52% | 0.9% |
| 1500 | 0.182 | 58% | 0.8% |
| 2000 | 0.160 | 59% | 0% |

The fixed rule takes the step with the best development hit rate, which is step 500. The four development values rest on 0 to 8 hits, so this choice is mostly chance. It does not hide a better step: no step transfers on development categories, and more training raises only the seen categories. Near and far were read for step 500 only.

### Four separate properties

| Property | Seen | Development | Near | Far | Real names, near |
|---|---|---|---|---|---|
| Specificity: nearer to one name than to the category average | 38% | 4% | 4% | 3% | 100% |
| Compatibility: nearest name is in the category | 86% | 64% | 63% | 86% | 100% |
| Diversity: effective number of nearest names | 6.5 | 4.7 | 4.5 | 4.7 | 11.3 |
| Diversity: distance between seeds, real names = 1 | 0.34 | 0.35 | 0.30 | 0.31 | 1.0 |
| Similarity: median distance to the nearest name | 0.31 | 0.59 | 0.58 | 0.55 | 0.22 |

**None of these values shows what reaches the image transformer.** On unseen categories, 96% of the states are nearer to the category average than to any name. The number of nearest names is therefore no count of kinds there.

### What the module adds to the frozen encoder

| Form | Hit rate, seen | Hit rate, near and far | Compatibility, near and far |
|---|---|---|---|
| Trained module | 31% | 0.8% and 0% | 63% and 86% |
| Trained input vectors, adapter off | 0% | 0% and 0% | 16% and 13% |
| Before training | 0% | 0% and 0% | 0% and 0% |

- The adapter does almost all the work. It makes the encoder write a state that fits the category of the prompt, also for categories from domains that training never saw.
- This part is a real, transferable effect, and the linear prediction of the centre does not reach it (0% in the category). It has no direct use, because the prompt already names the category.
- The input vectors were trained together with the adapter. Their failure alone does not show what `encoder-inputs` would reach.
- No simpler form is indicated, because there is no transfer to preserve.

### Which failure is it?

| Explanation | Judgement | Evidence |
|---|---|---|
| Optimization failure | **Excluded** for the training task | Loss 0.84 to 0.16, below the category average (0.36). Finite values, no instability. The loss is almost flat after step 1,400 |
| Training categories not learned | **Excluded** for names used in training, at 31% (evaluated) to 59% (last step). **Not learned as sets:** 2,246 hits in all training categories, and 0 on the withheld fifth of the names | Expected with this loss, which pulls every seed to a listed name and so away from withheld ones |
| Diversity collapse | **Partial, not the main cause** | Seeds lie a third as far apart as real names, on seen categories too, where names are still reached. A collapse alone would give one clear kind. Here the states match no listed kind |
| No transfer to unseen categories | **Shown** at step 500 for this module, list and loss | 0.8% and 0%, against 31% on seen categories |
| Representation mismatch | **Not excluded, unlikely as main cause** | Real names pass the slot path (165 of 165). Most taps are in the range of real names. The first tap is 1.7 times too long, with 21% outside the range, and the last one has 10% outside |
| Too little supervision (102 categories) | **Cannot be separated** from a missing general operation | Needs many more categories. The loss is also misaligned: the category average is its cheapest answer whenever the right target is not known ([check](krea2-tap-transfer.md#training-objective-corrected)) |

**Interpretation (hypothesis).** The module learned a lookup: category in, one of the listed names out. For an unknown category it has no list and falls back to a typical member. The frozen encoder processes the slot rows, but nothing in the loss makes the module use what the encoder knows about an unseen category.

### Time, memory and stability

| Part | Time | Peak, whole card |
|---|---|---|
| Training, 2,000 steps (0.64 per second) | 51.9 min | 22.5 GiB |
| Checks at 4 steps, saving, loading | 3.8 min | |
| Evaluation, development | 2.0 min | 19.1 GiB |
| Evaluation, unseen | 2.7 min | 18.9 GiB |
| **Total, start to end of evaluation** | **60.8 min of 90** | |

The process itself used at most 14.1 GB allocated and 18.5 GB reserved. The largest gradient norm was 2.6, at step 30. No value was infinite or undefined. The first 100 steps repeat the losses of the earlier try to 6 decimals. The run was not interrupted, so the resume path was not used on the GPU. The hashes of both model files are unchanged.

## Revised assessment and next step

- **Encoder slots that are trained on name lists are not worth more runs in this form.** The result does not reject learned slots in general.
- **The three comparison arms are not recommended now.** `encoder-adapter-half` compares two values near zero on unseen categories, so it cannot show whether more categories help. `direct` can only store lists. `encoder-inputs` cannot store a list for each category and stays the only informative one, but it costs about an hour and has no positive sign.
- **The open premise was the encoder itself.** The design assumes that the frozen language model can supply kinds of an unseen category.

**This premise is now measured: [the encoder knows many kinds and chooses few](krea2-encoder-knowledge.md).** That result holds the current recommendation. The plan before it was to let the frozen encoder continue generic prompts of the 12 development categories with its own output matrix, which is [present in the local file](../architecture/frozen-text-encoder.md). Count valid and different kinds against the lists. No training, no images, no download. Estimate: below 10 minutes on the GPU. [Protocol](../experiments/krea2-encoder-knowledge.md).

| Outcome | Consequence |
|---|---|
| The encoder names several valid kinds per category | The knowledge is there, and selection is missing. The encoder can then supply training targets for many more than 102 categories. This tests "too little supervision" directly |
| It names one or two dominant kinds | Slots in this encoder inherit the same narrow choice. Prefer a route in the image transformer |
| It names no valid kinds | The premise of the design is wrong. Close encoder slots |

Sampling names with this model is [prompt expansion](../architecture/frozen-text-encoder.md#when-is-it-prompt-expansion). Here it is an instrument and a source of training targets, and not the mechanism. A later module needs new test categories, because near and far are now read.

## First measurements before training

| Part | Result |
|---|---|
| Can the measure separate real names? | Yes. All 138 categories were encoded, and the margin limit is 0.588 (at most 0.8 allowed). In another context, 95% of real names on the development categories are hits |
| Baselines without training | All three fail on the 12 development categories: no hit, no name |
| Gradient check | Failed first, passed after a change of the check |
| First training try of `encoder-adapter` | Stopped itself at step 100 of 2,000: projected 62 min, limit 60. No checkpoint. The complete run is above |
| Model files | Hashes unchanged after every part |

## Why the baselines score zero

A baseline has two parts: a category centre, predicted from the prompt, and a difference that is added to it.

| Form (development categories) | Hit rate | Names | In the category | Unlisted |
|---|---|---|---|---|
| Real names in another context | 95% | 11.8 | 100% | 2% |
| Predicted centre, any difference, four ridge strengths | 0% | 0 | 0% | 0% |
| True centre, copied difference (`moved`) | 11% | 1.0 | 22% | 11% |
| True centre, `gaussian` | 12% | 1.0 | 99.7% | 87% |
| True centre alone, no difference | 14% | 1.1 | 100% | 0% |

- **The predicted centre is wrong.** Its cosine with the true centre is 0.34 to 0.38, and a weaker ridge does not help. So the zero alone says little about differences between kinds.
- **The copied differences add nothing here.** Even with the true centre, which uses the answer, they reach no more names than the centre alone, and most states leave the category. This speaks against a *shared linear* difference in the fused states of these categories. It says nothing about a nonlinear operation through the encoder.

**Consequence for the stop rule.** "Undecided" compares the unlisted share with the `gaussian` baseline. That baseline is zero only because its centre is wrong. With a correct centre, random states around it are unlisted in 87% of cases. A high unlisted share is therefore no sign of valid kinds. This was found before any module was evaluated. **An "undecided" verdict is read as "no evidence of transfer" and does not open Stage C.** "Pass" is not affected.

## Gradient check

The slope of the slot inputs needs very small steps. The ratio of finite difference to gradient is 0.28 at 1e-5 of the parameter length, 0.948 at 1e-6, 0.996 at 3e-7 and 0.998 at 1e-7. The adapter factors agree from 3e-5 on. The gradient is therefore correct, and the first failure came from the step size. The bfloat16 gradient has a cosine of at least 0.999 with float32. All 165 real names passed through the slot path are read correctly.

One update at the planned rate lowers the loss of a real batch the most (0.879 to 0.800; smaller rates less). The rate stays unchanged.

## First training try, 100 steps

| Step | Loss | Gradient norm, mean / max | Steps per second | Allocated / reserved GB |
|---|---|---|---|---|
| 10 | 0.840 | 1.42 / 2.32 | 0.49 | 12.0 / 16.3 |
| 20 | 0.653 | 0.87 / 1.79 | 0.57 | 12.3 / 16.7 |
| 50 | 0.547 | 0.42 / 0.52 | 0.52 | 13.3 / 17.5 |
| 80 | 0.506 | 0.38 / 0.48 | 0.57 | 13.4 / 17.9 |
| 100 | 0.508 | 0.44 / 0.75 | 0.60 | 13.5 / 18.1 |

References for the loss: category average 0.362, another real name 0.751, the same name after another wording 0.017.

All values are finite. The loss is still above the category average. The whole card used at most 19.5 GiB, including other programs.

## Limits

- The word lists were written and audited by a language model. No person checked them.
- Every value describes encoder states after the fusion projector. None shows what the image model does with them.
- One initialization, one training seed, one loss. The lists hold 7 to 20 names for each category, so a valid name outside the list is not a hit.
- The specificity table and `parts` were defined before the run but have no pass limit. They describe the result.
