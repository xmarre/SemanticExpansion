# Review of evaluation cycles 3 to 6

**Four results hold: a stated style prevents the drawn look, `expand_member_check` gives better names but no more valid pictures, the 2048x2048 grid needs independent restart noise or one stage, and the double outlines at 4096x4096 come from enlarging latents.** The last one rests on one picture.

The reports are in `results/cycle3-eval` to `results/cycle6-eval`. For this review, the values marked "recomputed" were calculated again from the saved answers and labels. The others are quoted.

## 1. Drawn instead of photographic images

[Cycle 3](../../results/cycle3-eval/README.md), 16 images, two blind raters. Recomputed: both raters agree on 15 of 16.

- The same names give a photograph with one diffusion seed and a drawing with another. *Croissant, Toaster* and *Scones, Toaster* do both. So the look depends on names and diffusion seed together.
- Normal text without inserted tokens gives the same drawings. The insertion method is not the cause.
- Two insertions of neutral words of similar length stay photographs. The number of added words alone is therefore an unlikely cause, on two images.
- With "A photograph of" all four drawn cases become photographs and keep their names.

**Consequence:** state the style in the prompt. This closes the open question of the [second cycle](second-cycle.md).

## 2. Membership check

[Cycle 5](../../results/cycle5-eval/README.md), 20 prompts, 22 marked phrases, 16 seeds. Recomputed, with a sign-flip test over prompts that was formed for this review:

| Rater | Valid names, off / on | Different valid kinds in 16, off / on | p valid / p kinds |
|---|---:|---:|---:|
| A | 58% / 67% | 6.9 / 7.9 | 0.002 / 0.06 |
| B | 60% / 70% | 7.0 / 8.1 | 0.002 / 0.06 |

- Within 8 seeds the direction is the same, and neither value is significant (p from 0.10 to 0.16).
- **Images:** in the 32 changed pairs, valid kinds that also meet all conditions are 11 and 11 for rater A, 11 and 12 for rater B (recomputed). Over 80 draws, [cycle 6](../../results/cycle6-eval/README.md) counts 2 and 3 fewer different kinds with the check. This is a small difference on ten prompts. It shows no gain. It does not show harm.
- **Part of the gain is recovery of unfinished answers.** Without the check 13 of 352 answers are unfinished, with it none. Seven of the 13 places then hold a valid name (recomputed). This part does not need a membership check.
- Cycle 4 is superseded: 184 of its 244 scores were copies of another calculation, and its exclusion list differed from the node.

**Consequence:** the check stays optional and off. Recovery of unusable answers must work without it.

## 3. Unfinished answers

Recomputed from cycle 5 and the [anchored sequences](../../results/krea2-anchored/README.md):

- 13 of 352 answers (3.7%) and 17 of 768 (2.2%) are unfinished. They are spread unevenly: 7 of the 17 belong to *a cargo or working ship*.
- An answer has 9 steps, the end mark included. The 13 failures took 0.40 s in the median, like answers with 8 tokens (0.41 s). They therefore stopped at the limit and not earlier.
- Usable answers with 5, 6, 7 and 8 tokens: 30, 14, 14 and 8. The limit cuts the end of a normal distribution of lengths. The runs did not save the tokens of a failure, so names that were too long and sentences cannot be separated here.
- With a rate of 3.7% and independent phrases, 25 marked phrases leave at least one phrase unexpanded in about 61% of images.
- A colder continuation is no repair: at temperature 0 the unfinished answers rose from 0 to 6 of 64 (cycle 3, quoted).

## 4. Scale-Locked node

Separate from semantic expansion. Quoted, sheets inspected.

- **2048x2048:** with 4 steps in each stage, independent restart noise removes the grid without the softness seen before with 2 steps (two scenes, two seeds). A planner of 1.05 MP needs only one stage and also avoids it.
- **2496x1664:** the grid result transfers. Independent noise does not remove halos and doubled cables in the bridge scene. One stage does, but the planner size changed with it.
- **4096x4096:** *HARBOR* has double outlines directly after the bilinear enlargement of the latent image, before any further model step. More steps and another solver keep them. Enlarging the picture instead of the latent image, or release at 0.75, removes them.
- "Root cause" is justified for this picture. One scene and one diffusion seed do not support a general statement or a new default.

## 5. Changes to earlier statements

| Earlier statement | Now |
|---|---|
| The inserted name is the likely cause of the drawn look | Incomplete. Name and diffusion seed act together, and a prompt without a stated style allows it |
| Independent restart noise makes the image softer | Wrong as a general statement. Two steps for each stage were the reason |
| Coupled restart noise explains the patterns at large sizes | Only the 8-pixel grid. Double outlines have another cause |
| An unfinished answer is a rare detail | Not for prompts with many marked phrases |

## Limits

All raters are language models, partly of one family. Most scoring scripts of the cycles read files from the computer that ran them, so they do not run from the repository alone. The recomputed values used the committed answers and labels. Several measures and slices were formed after the results.
