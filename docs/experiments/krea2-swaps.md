# Krea 2 conditioning swaps

This experiment tests which internal text states can control the depicted concept, which ones a named concept needs, and whether unchanged generic runs choose the concept through the text rows. The sites and the facts behind the design are in [`krea2-conditioning.md`](../architecture/krea2-conditioning.md).

Status: the tools and their contract tests exist. This document contains no empirical results.

## Precondition

Swaps run only for concepts that the [baseline](krea2-baseline.md) shows to be accessible by name, judged by a calibrated judge. `run` refuses a plan with an empty `evidence` list. `check` needs neither, because it compares tensors and not images.

## Factorial design

Every prompt is `<generic>` or `<generic>, <addition>`. The tokens then fall into three groups:

| Group | Tokens | Carries the name at `taps` | Carries the name from `fusion.refiner.0` on |
|---|---|---|---|
| `category` | the generic words | no | possible |
| `name` | the comma and the addition | yes | yes |
| `suffix` | the 5 template tokens after the prompt | yes | yes |

Taking groups from a donor run gives all intermediate cases between the generic run (no group) and the named run (all groups).

| Claim | Arm | Reading |
|---|---|---|
| Sufficiency | Generic run plus one donor group | This group alone can produce the concept |
| Necessity | Named run with one group replaced by the group of a filler prompt with the same token count | The concept needs this group |

## Controls

| Control | Excludes |
|---|---|
| Identity swap | Errors of the tool. Must reproduce the unchanged image |
| Full replacement, before block 0 | Errors of the tool. Must reproduce the named image |
| Unrelated donor (`a rusty old metal bicycle`) | "Any strong foreign content does this" |
| Filler donor (`a small leafy plant`) | Effects of added tokens, prompt length and wording |
| Random change of equal length per token | Effects of perturbation size. Random directions rarely lie where natural states lie, so this control alone is weak |
| Tap order permuted | "Any mixture of these vectors works", without the layer structure |
| Donor from another seed, after block 0 | Transport of the donor's layout instead of its concept |

`unrelated`, `filler` and the concept name must have equal token counts. The runner checks this. A record states which properties are matched and which differ.

## Arms beyond single swaps

- **Same-prompt donor** (`block.NN.text`): text rows of a generic run enter another generic run with a different seed. No name is involved. After judging, compare how often the result shows the donor image's concept and how often it shows the recipient's. This is a sufficiency test with natural states, not a test of natural flow.
- **Text cut off from the image** (`cuts`): text rows cannot read image rows in any block, so they stay equal for all seeds. If the concept mix of the generic prompt stays the same, the choice does not need seed-dependent text rows. Methods that act on those rows would then create a new path and not use an existing one. Check image quality, because the cut is a strong change.
- **Image cut off from the name or suffix tokens** (`cuts`): removes the direct path only. The image can still receive the name through other text tokens.
- **Partial strength**: `strength` moves a state part of the way to the donor. Compare thresholds between common and rare concepts.

## Deterministic and stochastic change

The `mixture` option builds two arms from the same donor states at the suffix:

| Arm | Change |
|---|---|
| `mean` | The average of all donor states, equal for every image |
| `per-sample` | One donor state per image, drawn with a semantic seed that is separate from the diffusion seed |

| Observation | Consequence |
|---|---|
| `mean` widens coverage as much as `per-sample` | Per-image randomness is not needed at this site |
| Only `per-sample` widens coverage | Randomness, or another per-image signal, is needed at this site. `per-sample` uses concept names, so it is an upper reference and not a candidate method |
| `mean` gives hybrids or a new dominant concept | Averaging of states mixes concepts or replaces one bias with another |

## Natural flow

`capture` generates images with the unchanged model and stores the text rows and a 4×4 map of the image rows after selected blocks and steps. `probe` then predicts the judged concept of each image from each state with leave-one-out ridge classification and a permutation test.

- Compare text rows with image rows at the same block and step.
- Early prediction from image rows, with chance-level prediction from text rows, supports selection on the image side.
- A prediction shows that the information is present. Only a swap or a cut shows that the model uses it.
- One image can show several plants, so each concept is a separate yes/no question. A concept that appears in fewer than 5 images, or is absent from fewer than 5, is listed and not tested. For rare concepts use `--level group`, or report that the test is not possible.
- The tests over blocks and steps are many. Treat single small p-values as exploratory and confirm them on new seeds.

## Order and decision rules

1. `check` on Raw and Turbo. Stop if it reports a failure.
2. `run` at `taps` with `cuts` for two or three accessible concepts, on Turbo. This is the smallest set that separates name tokens, suffix tokens and the seed-dependent path.
3. `capture` and `probe` on the generic runs. This does not depend on step 2.
4. Repeat step 2 at `text_in` and at one or two blocks, and on Raw, only where step 2 leaves a question open.

| Result of step 2 | Next step |
|---|---|
| Suffix alone gives the concept, controls do not | The 5 suffix tokens are a small, fixed-size target present in every prompt. Test partial strength and mixtures there |
| Only the name tokens give the concept | A mechanism must add or rewrite content tokens. Test category tokens at `text_in` |
| Neither group alone, both together | The groups interact. Test the pair before any smaller target |
| Controls work as well as the treatment | The effect is not specific. No claim |
| Cut from the image leaves the concept mix unchanged | Seed-dependent text rows are not needed for the choice. Lower the priority of methods that act on them |

`score` counts an image as showing the target when the [calibrated judge](../judge-calibration.md) names it in the whole image or in any crop. The whole-image verdict alone is usually empty for scenes with several plants. The rate is a lower estimate, because the judge misses names. An unnamed image does not show that the concept is absent.

- **Sufficiency** is supported when the rate exceeds that of every content and perturbation control, with the 95% paired interval of each difference above zero.
- **Necessity** is supported when the rate falls below that of the random control and of the unchanged named prompt, with both intervals below zero.
- Both need stable image quality and no rise in hybrids. The identity judge measures neither, so they need the separate questionnaire or human review.

The arms share seeds, so the intervals are for paired rates. They are not corrected for judge error. Equal misses in both arms shrink a difference. An intervention that changes how recognizable a plant is could also create one, so inspect the comparison sheet. The judge's error on generated images must be measured before a claim. With 16 seeds only large differences are detectable: treat 16 as screening and confirm with new seeds.

## Limits

- Bird of paradise and traveller's palm are confusable for the judge. Do not use one as a control for the other.
- The unrelated donor may appear next to the plants. Judge the target concept, not the overall image change.
- The named text ends in a noun phrase and changes scale and framing as well as identity. The filler donor reduces this difference and does not remove it.
- The conditional pass is changed, the unconditional pass is not. On Raw, guidance multiplies the effect of the change. Turbo has no unconditional pass.
- Rounding in bfloat16 and different attention kernels can produce small differences between runs that are equal in theory. `check` measures them.

## Reproduction

The plan file `experiments/swaps-example.json` holds the pairs, sites, seeds, evidence and options.

```
python -m semantic_expansion.interventions.run plan --tokenizer <folder> --plan <plan.json>
python -m semantic_expansion.interventions.run check --variant turbo <models> --plan <plan.json>
python -m semantic_expansion.interventions.run run --variant turbo <models> --plan <plan.json>
python -m semantic_expansion.interventions.run capture --variant turbo <models> --hierarchies tropical-plants
python -m semantic_expansion.interventions.run probe runs/<capture run> <judgments.jsonl> --output results/<name>.json
python -m semantic_expansion.interventions.run score --variant turbo --concept-ids tropical-plants.alocasia --output results/<name>.json
```

`<models>` stands for `--weights <file> --text-encoder <file> --tokenizer <folder> --vae <file>`. The files are the same as for the baseline. All models must be local, and no command downloads anything. The transformer must be full precision. With a scaled FP8 text encoder the runs are marked `native_config: false`, because its rounding error is part of the states under test.

The example has 22 arms and 4 unchanged reference prompts. At 16 seeds that is 416 images per concept. Swaps after block 0 also run the donor trajectory, which doubles their transformer cost. Swaps before block 0 add one transformer call per batch. Models stay loaded between arms, and a repeated `run` continues unfinished work. After each concept, `run` writes a comparison sheet to `runs/`, with one row per arm and equal seeds in each column.
