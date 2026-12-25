# A wider first token helps a little and does not reach the goal. The limit is the first token itself

**No family passes.** The goal was 1.5 times the effective number of valid visual kinds, with at most 5 points less validity.

| Family, setting chosen on development categories | Gain | Valid answers | Fixed / open prompts | Verdict |
|---|---:|---:|---:|---|
| Reference: present push | 1.00 (2.41 kinds) | 82% | 82% / 62% | |
| **Default lowered, 3/4** | **1.22** | 81% | 80% / 64% | Gain too small, the rest holds |
| **Sampled first token, T = 2, gate** | **1.11** | **86%** | 87% / 66% | Gain too small, the rest holds |
| Push two times as long | 1.27 | 67% | 64% / 36% | Fails everywhere |
| Push two times as long, default lowered 1/2 | 1.16 | 77% | 72% / 48% | Fails everywhere |

- **A push inside the encoder shows no advantage over plain sampling.** Lowered 3/4 against T = 2: +0.26 kinds [−0.19, +0.65], validity −5 points [−12, +1].
- **Sampling is much cheaper.** It needs the unchanged request once. The push needs a calibration of its strength for each prompt and a second pass for each seed.
- **The first token holds too few choices.** Half of the categories have at most 6 tokens inside the gate. Even if all of them were equally likely, the effective number would be 3.8.
- **39% of the valid kinds share their first token with another valid kind.** The strongest-token loop behind a first token gives only one of them. No policy for the first token alone can reach the others.

[Protocol](../experiments/krea2-first-choice.md), fixed before the run. One encoder-only run, 95 s of 120 s, 17.5 GB. No images, no training.

**Main limits.** The time limit stopped the run after **43 of 132** unseen categories, because the time for each prompt was underestimated. The 43 are a mixed but not independent sample (batches of one request length, several from one domain). Batch stability was not measured. Even so, the upper ends of the intervals stay below 1.5 times the reference for every family (lowered 1.37, sampled 1.26, push 1.47, both 1.38, against the reference mean). The unseen categories also informed earlier designs. All values are names judged by a language model, not images.

## 1. What each method does

`z0`: logits of the unchanged request. `z`: logits with the push. Gate: at least 1% of the probability of the strongest unchanged token.

- **Lowering acts on logits:** `z − k z0`, then the strongest token inside the gate. It does not act on probabilities or on selected answers.
- **It is not an independent method.** `z − k z0 = (1 − k)(z0 + (z − z0)/(1 − k))`. With a fixed gate, k = 3/4 is exactly the push of the logits made four times larger. A test checks this.
- **Sampling has the same form:** the maximum of `z0 + T · noise` (Gumbel). So all arms are the unchanged logits plus noise. They differ in its size, its source and the gate.
- **A larger change of the logits is not a longer push.** Lowered 3/4 keeps validity (81%). The push four times as long gives 49%. A long push damages the state of the encoder. A larger logit change inside the gate does not.

## 2. All settings, 43 unseen categories, 16 seeds

| | Effective valid visual kinds | Different valid visual kinds | Valid | Too general | No member, breaks a condition, or unreal | Repeats the default | Leading kind | Two seeds differ, both valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **push x1 (reference)** | 2.41 | 3.05 | 82% | 8% | 10% | 53% | 56% | 32% |
| push x2 | 3.06 | 3.70 | 67% | 10% | 23% | 27% | 40% | 28% |
| push x4 | 1.86 | 2.12 | 49% | 15% | 36% | 18% | 35% | 14% |
| push x2, gate | 2.81 | 3.44 | 78% | 8% | 14% | 35% | 49% | 33% |
| lowered 1/2 | 2.76 | 3.53 | 83% | 9% | 8% | 44% | 54% | 37% |
| **lowered 3/4** | **2.95** | 3.67 | 81% | 9% | 9% | 39% | 50% | **38%** |
| push x2, lowered 1/2 | 2.79 | 3.44 | 77% | 8% | 15% | 31% | 48% | 33% |
| sampled T 1 | 2.10 | 2.65 | **89%** | 6% | 5% | 71% | 67% | 29% |
| sampled T 1, gate | 1.94 | 2.42 | 89% | 6% | 5% | 73% | 69% | 28% |
| sampled T 1.5, gate | 2.39 | 2.93 | 86% | 8% | 5% | 62% | 60% | 34% |
| **sampled T 2, gate** | 2.68 | 3.26 | 86% | 8% | 6% | 57% | 56% | 36% |

**Different valid visual kinds after 1, 2, 4, 8 and 16 seeds**

| | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| push x1 | 0.82 | 1.24 | 1.75 | 2.33 | 3.05 |
| push x2 | 0.67 | 1.13 | 1.76 | 2.61 | 3.70 |
| lowered 3/4 | 0.81 | 1.29 | 1.92 | 2.72 | 3.67 |
| sampled T 2, gate | 0.86 | 1.30 | 1.88 | 2.55 | 3.26 |

**For up to four images there is almost no difference between the methods.**

## 3. Names, identities, pictures

| 16 seeds | Texts | Valid identities | Valid visual kinds | Rare kinds, share of seeds |
|---|---:|---:|---:|---:|
| push x1 | 5.1 | 3.6 | 3.1 | 9% |
| push x2 | **8.3** | 4.4 | 3.7 | 7% |
| lowered 3/4 | 6.1 | 4.2 | 3.7 | 10% |
| sampled T 2, gate | 4.9 | 3.9 | 3.3 | 12% |

Texts alone would show a gain of 1.6 for the longer push. The gain in visual kinds is 1.2. Most of the additional texts are other spellings, general terms or wrong answers. Rare but established kinds do not get lost in any method that keeps validity.

## 4. Redistribution or replacement?

**Lowering 3/4 redistributes, and does not simply crown a new leader.** The default falls from 53% to 39% of the seeds, the leading kind from 56% to 50%. The invalid part stays the same (10% to 9%).

- Kinds that come *only* from first tokens behind the original third rank: 0.8 with the reference, 1.7 with lowering, 1.3 with sampling at T = 2. So the gain is more than the second and third preference.
- **The gain is broad but not general:** lowering is better in 22 categories, equal in 12, worse in 9. Sampling at T = 2: 20, 9, 14. The best tenth of the categories holds 32% and 37% of the total gain.

## 5. Explicit conditions

**The longer push breaks prompts.** A golden retriever became a Labrador, a violin became a viola or cello.

**The other faults mostly exist without any change.** The unchanged encoder itself answers *Tachi* for a katana, *Tricycle* for a vehicle with exactly two wheels and *Pomegranate* for a fruit with a single large stone. No diversity method can repair a wrong preference by drawing from it. This also explains why the open prompts are only 62 to 66% valid.

- **Fixed prompts must not be expanded.** Of the 12, lowering keeps 80% and sampling 87%. The answer adds nothing there and can only do harm (*Viola* for a violin, *Sawfish* for a hammerhead shark).
- **Open prompts keep little variety:** 1.6 to 2.0 effective valid kinds.
- 12 prompts of each type show large faults only. They cannot prove that conditions are preserved.

## 6. What limits the choice (exploratory)

Exact values for sampling inside the gate, for tokens with a labeled completion (96% of the probability):

| | Effective, any number of seeds | Expected kinds in 16 independent seeds | In 16 evenly spread seeds |
|---|---:|---:|---:|
| T = 1 | 2.3 | 2.5 | 2.8 |
| T = 2 | 3.1 | 3.2 | 3.6 |
| T = 3 | 3.5 | 3.4 | 3.8 |
| All gated tokens alike | **3.8** | 3.5 | 3.9 |

- All arms together found 7.0 valid visual kinds in a category. A gated first token with the unchanged completion reaches **59%** of them.
- **Evenly spread seeds** divide the distribution into equal parts, one for each seed. They give about 14% more kinds without any change of validity or of the encoder. They help only for a set of consecutive seeds, not for one image.

## 7. Labels

An independent model labeled 1,549 different answers without arms, counts or the question. A second one labeled 30 of the 91 prompts again (469 answers): same letter 90%, same on valid or not 97%, same on whether two valid answers look alike 98%. On the 22 shared categories both label sets put the arms at almost the same values, for example lowered 3/4 at 2.65 and 2.75.

## 8. Reproducible choice

The repetition in other batches did not run. The lead of the first choice over the second is below 0.125 logits in 5 to 9% of the draws, so a few choices could flip with other batches. Sampling noise comes from the seed on the CPU and does not depend on the batch, but the logits do. **The remedy is the same for all methods:** choose once for prompt, semantic seed and strength, store the token sequence, and reuse it in every pass and refinement stage.

## 9. Consequences

- **Direct sampling from the unchanged encoder is the better basis.** It is simpler, cheaper, needs no calibration and loses no validity. The push at layer 11 is no longer needed as the source of variation, unless a later test shows a gain.
- **The first token alone is the wrong place to stop.** A choice at every token can separate kinds behind one first token.
- **The encoder needs a second judgment.** Its preference is sometimes wrong. The same frozen encoder could check a proposed answer against the prompt (yes or no, one token). That stays training-free. Whether this check is reliable is unknown.
- **A learned part is not justified yet.** If the check fails, the job for a small adapter is clear: conditions, expandable or not, validity. It is not the variety itself.
- **512-value codes** are not used here and are no condition for the next image test.

## 10. One recommendation

**Done, see the [result](krea2-every-token.md): sample at every token and let the encoder check its answers, one encoder-only run of at most 2 GPU minutes.** On the 89 unseen categories that this run did not reach, on the same development categories, and on 40 new fixed and open prompts.

| Arm | |
|---|---|
| First token T = 2, gate | Reference |
| **Every token T = 1.5 and T = 2, with a gate at each step** | Reaches kinds behind one first token |
| **The better one with the encoder's own check** | A rejected answer is drawn again, at most two times |

The check is measured first by itself: how many wrong answers does it reject, how many valid ones does it lose? For fixed prompts the same question decides whether to expand at all. Only four arms and no pushes, so the time for each prompt should fall to about one third (an estimate; the runner must time a first batch and keep the prompts that decide in front).

| Outcome | Next |
|---|---|
| 1.5 times more kinds and validity kept | Images from this training-free policy |
| More kinds, but the check is unreliable | The check is the task for a small adapter |
| No more kinds | The encoder knows few names in this form of request. Then another wording or a type before the name is the next question |

## Repeat

`python -m semantic_expansion.slots.first_choice measure`, `blind`, `judge`, then `reach.py`. Files: [`results/krea2-first-choice/`](../../results/krea2-first-choice/) with answers, first-token probabilities, both label sets, the guide of the raters, values for each category.
