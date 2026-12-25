# A change of preference carries over to other categories, but one state holds only a small part of it

**Result. The fixed verdict is *transfer*. The mean change of 212 other categories, added to one encoder state, raises the effective valid kinds from 2.90 to 3.22 (+0.32 [+0.05, +0.60]) without a loss of validity. A random change of equal length gives no gain and costs 6 points of validity. No name of an excluded kind enters.** In the narrow categories the gain is +0.35, while the complete request gives +2.00. **A fixed sentence that also names no kind gives at least as much: +0.52.** So a common preference change exists, but steering one state is not the mechanism to build.

One run of the frozen encoder, 90 s of 180 s with loading, no arm left out. No images, no training. 89 evaluation categories, 24 of them narrow. Protocol, fixed before the run: [preference shift](../experiments/krea2-preference-shift.md).

## 1. Main comparison

Effective valid visual kinds in 16 seeds. Main place: after block 23 of 36, chosen on development categories without labels.

| Arm | All 89 | Against ordinary | 24 narrow | Against ordinary | Valid |
|---|---:|---:|---:|---:|---:|
| Ordinary request | 2.90 | | 1.11 | | 80% |
| Random change | 2.89 | −0.01 | 1.14 | +0.03 | 74% |
| **Shared change, other domains** | **3.22** | **+0.32 [+0.05, +0.60]** | **1.45** | **+0.35 [+0.13, +0.57]** | **81%** |
| Own change (oracle) | 3.31 | +0.41 [+0.14, +0.68] | 1.64 | +0.54 [+0.28, +0.82] | 81% |
| Own change after the last block (oracle) | 3.62 | +0.72 [+0.29, +1.16] | 2.78 | +1.68 [+1.05, +2.33] | 79% |
| Complete request, both sentences | 3.72 | +0.82 [+0.34, +1.29] | 3.11 | +2.00 [+1.46, +2.60] | 77% |

| Fixed question | All | Narrow |
|---|---|---|
| Positive control works | yes | yes |
| Own change works at this place | yes | yes |
| Shared change beats ordinary and random, validity kept | yes, +0.33 [+0.10, +0.56] against random | yes, +0.31 [+0.01, +0.67] |
| **Outcome** | **transfer** | **transfer**, narrowly |

- **The effect is real but fragile.** The lower ends are close to zero. In the 65 other categories alone, the gain of +0.31 is not certain [−0.05, +0.69]. Drawing whole domains instead of categories gives the same reading.
- 40 categories gain more than 0.25 kinds, 25 stay, 24 lose. Among narrow ones 12, 9 and 3.
- **The default is weakened, not replaced:** its share falls from 48% to 40%. Another kind dominates in 8% of the categories, 6% before.
- First tokens outside the ordinary gate give 7% of all answers as valid kinds. Kinds never seen in 48 earlier single answers rise from 0.36 to 0.94 for each category.

## 2. What limits this place

- **The own change is hardly better than the shared one:** +0.09 [−0.07, +0.25], narrow +0.19 [−0.11, +0.51]. So at this place, a map that predicts each category's change *perfectly* has little to win. **This counts against an adapter on this one state, also a state-dependent one.**
- **One state after block 23 gives half of the complete effect, and a quarter in narrow categories.** The own change equals the donor state exactly. What differs is that later blocks and tokens still read the rows of the *ordinary* request.
- **Most of the effect is in the first token.** With the first token of the complete request and the ordinary context behind it, narrow categories reach 2.78 of 3.11. But at the end of the encoder the change is mostly specific to the category (section 4).
- Blocks 11 and 17 have almost no effect, not even with the own change. Block 29 resembles block 23.
- Same-domain donors do not help more than as many donors of other domains: −0.01 [−0.23, +0.20], 64 categories.

## 3. The earlier interaction is not confirmed

Now with equal sampling, seeds, length limit and answer format:

| Difference to ordinary, effective kinds | All | Narrow |
|---|---:|---:|
| Wish for variety alone | **+0.52 [+0.22, +0.82]** | **+0.74 [+0.35, +1.19]** |
| Excluded default alone | +0.10 [−0.33, +0.51] | **+1.02 [+0.35, +1.78]** |
| Both | **+0.82 [+0.34, +1.29]** | **+2.00 [+1.46, +2.60]** |
| **Interaction** | +0.20 [−0.19, +0.61] | +0.24 [−0.43, +0.98] |

The two effects **add up** within the uncertainty. The [earlier comparison](krea2-enumeration.md) had a certain gain only for both together, with unequal procedures and another wish. It does not show that one part needs the other.

- **The wish works alone here and names nothing.** Chosen sentence: *Think of 16 different specific kinds of it and choose one of them.* Answers show no list format (under 1%). Its validity is 80%, as before.
- **The right default matters where the encoder is narrow.** Right against unrelated default: +0.90 [+0.13, +1.69] in narrow categories, +0.18 [−0.26, +0.60] in all. An unrelated exclusion adds no certain gain to the wish.
- **Exclusion alone costs validity:** −6 points, narrow −11.
- With the default excluded, one *other* kind takes at least half of the seeds in 34 to 40% of the categories. Part of the gain replaces one favorite by another.

## 4. Geometry of the saved states

212 donors, 44 domains. Nothing was fitted.

| After block | 11 | 17 | 23 | 29 | 36 |
|---|---:|---:|---:|---:|---:|
| D: length of the mean against the mean length | 0.97 | 0.97 | 0.91 | 0.69 | 0.47 |
| E: the same | 0.87 | 0.89 | 0.79 | 0.51 | 0.26 |
| C: agreement of two donors (cosine) | 0.92 | 0.93 | 0.77 | 0.37 | 0.12 |
| C: effective rank without its mean | 14 | 22 | 32 | 62 | 119 |
| C with an unrelated default against C | 0.97 | 0.98 | 0.87 | 0.69 | 0.58 |

- **In the middle, the change is nearly the same everywhere.** Averaging does not cancel it, so its small effect does not come from cancellation. The usual length instead of the mean length changes nothing (3.20).
- **Toward the end it becomes specific**, the exclusion first. Shared preference and excluded identity separate with depth.
- A large common part is also what request length and format would give. The random arm does not exclude this. The changed answers show that the common part *also* changes the preference, not that this is all it holds.
- **The mean does not depend on single domains:** halves of the domains agree at 0.995, and leaving any one out changes nothing. Domains are separate, but some themes are neighbors (*regional dishes* and *savory dishes*).
- D and E point in different directions (0.18 after block 23). Shared D alone gives 3.02 kinds, shared E 3.00, both 3.22.
- Categories with alike ordinary states have alike changes (correlation 0.77 after block 23, mean removed). A map from the ordinary state is therefore plausible. Section 2 says that it would gain little *here*.

## 5. Conditions and fixed prompts

| | Ordinary | Shared change | Random | Wish | Both |
|---|---:|---:|---:|---:|---:|
| 20 prompts with a condition: kinds | 2.11 | **2.67** | 2.11 | 2.34 | 2.84 |
| ... valid | 71% | 74% | 72% | 70% | 71% |
| ... member that breaks the condition | 20% | 20% | 20% | 21% | 23% |
| 20 fixed prompts: valid | 77% | **64%** | 69% | **38%** | **25%** |

- **Conditions are kept as well as before, not better.** One answer in five breaks them in every arm. This weakness belongs to the encoder's answer itself.
- **Fixed prompts are damaged by every widening.** *A red panda* must not be widened. The user has to mark what may vary.
- In 13 of 129 prompts the default is already in the prompt text, 9 of them fixed. There the exclusion contradicts the prompt. Without the four such evaluation categories the results stay (+0.35 shared, +0.80 complete).

## 6. What "name-free" now means

| Claim | State |
|---|---|
| The preference change needs no excluded name | **Shown** for a gain of about 0.3 kinds, and for the fixed sentence |
| The choice works without discrete tokens | Not tested. The encoder still writes its answer token by token |
| Conditioning independent of the vocabulary | Not tested |

## 7. Integrated assessment

1. **Two separate needs.** A *general* widening is common to all categories, needs no name and can be moved. The *weakening of the own default* is specific. Narrow categories need it most: 1.84 kinds with the wish, 3.11 with the right default excluded as well.
2. **The encoder knows its own default.** It is its strongest answer. A second pass that excludes it uses the encoder's own tokens and no inventory, but it writes a discrete identity inside.
3. **One added vector is ruled out as the main route** at the four tested places, not as a principle. Changes over several positions, all blocks and attention to the context stay open.
4. **A better candidate follows from the data: context rows.** The wish names nothing. If it stands *before* the subject, its keys and values are the same for every prompt. They can be stored once and put in front as fixed internal rows, in all blocks. That is the untrained form of a small learned prefix. **Hypothesis:** its effect survives this position.
5. **Open doubt about the whole effect: is it more than heat?** The shared change and the wish both flatten the first choice (entropy 1.18 to 1.31 and 1.38). Their validity stays, which speaks against plain noise, but no arm with a higher temperature was run.

## 8. One recommendation

**Done, see [fixed internal rows against heat](krea2-stored-rows.md). Encoder only, at most 2 GPU minutes, no training: do fixed internal rows widen the choice on fresh categories better than a higher temperature?** About 90 categories that no label or choice has touched, without the reserved ones, and new fixed prompts.

| Arm | Question |
|---|---|
| Ordinary, T = 2 | Reference |
| Ordinary, higher T, with as many different answers as the rows on development categories | Is it only heat? |
| **Wish as stored rows before the subject** | Name-free, all blocks, the same for every prompt |
| Stored rows of a neutral sentence of equal length | Length and format |
| Stored rows, and the own default excluded in half of the seeds | What the specific part adds in narrow categories |

| Outcome | Next step |
|---|---|
| Rows beat heat and neutral rows | They become the training-free baseline, and a small trained prefix is the first adapter candidate |
| Rows equal heat | Use temperature. Work on the own default instead |
| Only the arm with the own default helps narrow categories | The mechanism needs the encoder's own first answer, as an internal second pass |

## Limits

- One run, one set of 16 seeds, one encoder in 8-bit precision, one request form. No image was made.
- The wish was chosen among three on development categories.
- 2,462 new answers were labeled blind and published before the scoring. A second rater repeated 520: same letter 95%, valid or not 97%. On its 17 evaluation categories the shared change is not certain with either label set, which is a matter of size.
- Raters had short notes about earlier tests in view, none about the source of these answers.
- The narrow group comes from an earlier run with other seeds, so its low ordinary value is not a selection effect of this run.

## Files

`results/krea2-preference-shift/`: run, answers, labels, `score.json`, `geometry.json`, `limits.py` with exploratory values. The states of all categories, requests and blocks (0.56 GB, sha256 `f16496ad4a7e…`) are kept locally and not in the repository. Code: `semantic_expansion/slots/preference_shift.py`.
