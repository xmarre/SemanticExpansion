# Stage 0: do existing models and sampling changes widen the set of plants?

Status: designed and implemented. No image has been generated. Each GPU part needs its own approval.

## Question and scope

Krea 2 Turbo draws 18 of 21 listed plants by name and shows 1 of these 18 in 24 images of `tropical plants` ([gap check](../results/krea2-gap-check.md)). Stage 0 asks whether anything that already exists reduces this gap: the Raw checkpoint, a later hand-over from Raw to Turbo, a published diversity LoRA, or noise on the text states.

The answers decide two things:

1. Which existing method a learned module must beat.
2. Whether Raw can serve as a teacher for an adapter in the image transformer.

**Stage 0 does not have to come before a small learned proof of concept on the text side.** That module learns to supply encoder states. Its targets are states that Turbo already renders when a name is present, so no outcome of Stage 0 changes its targets, its place or its first test. Both can run in either order. Stage 0 does have to come before a larger training run and before any claim that a learned module is better than existing methods. It also comes before the choice of a Raw teacher.

## Arms

| Arm | What changes | Decision that it changes |
|---|---|---|
| `turbo-native` | Nothing | Paired baseline for all others |
| `raw-then-turbo` | Raw covers Turbo step 0 | Starting point for the next arm: which part of a gain needs the second interval |
| `raw-then-turbo-2` | Raw covers Turbo steps 0 and 1 | Whether Raw's early trajectory carries more kinds. A gain gives a usable method and a teacher |
| `turbo-sda` | The LoRA `F16/krea2-turbo-sda` in steps 0 and 1 | Whether a published adapter that raises image diversity also adds kinds. A gain moves first-step adapters up |
| `turbo-cads-*` | Noise on the text states in the early steps | Whether random disturbance is enough. A learned module that uses randomness must beat it |
| reference | Turbo with three random listed plants in the prompt | Whether the labeling finds plants in such scenes. Without this, a zero has no clear reading |
| `raw-native` (conditional) | The Raw checkpoint with guidance 3.5 | Whether Raw can be a teacher for more kinds, when no hand-over shows it |

The hand-over is interpreted only as "Raw replaces this noise interval under the tested schedules". It does not isolate one training stage. Krea describes Raw as a checkpoint without distillation and without post-training, and Turbo as a checkpoint with additional fine-tuning and distillation. A Raw–Turbo difference can come from either of them, or from guidance and step count. The correct wording for a gain is "lost between Raw and Turbo".

Arms that change no decision now:

| Not in the first run | Reason | When it returns |
|---|---|---|
| `raw-g0`, `raw-g1`, `raw-g2` | They only choose the guidance of a teacher | Raw shows more kinds and a Raw teacher is wanted |
| Hand-over after Turbo step 2 or later (sigma 0.840349 and lower) | Each interval adds Raw time, and Raw then draws most of the image | `raw-then-turbo-2` or `raw-native` shows more kinds |
| All combinations of noise window, scale and structure | The arm is a control, not a method to tune | The noise arm passes the confirmation |
| Second category | The first run selects arms | An arm passes the confirmation |

## Schedules

Sigmas are for 1024×1024 with the native settings: Turbo 8 steps, mu 1.15, guidance 0. Raw 52 steps, mu 0.90625, guidance 3.5 in Krea's convention, which equals a common CFG scale of 4.5.

| Turbo step | Sigma | Timestep in bfloat16 | Shift |
|---|---|---|---|
| 0 | 1.000000 | 1000.00 | 0 |
| 1 | 0.956724 | 957.03 | +0.31 |
| 2 | 0.904531 | 906.25 | +1.72 |
| 3 | 0.840349 | 839.84 | −0.51 |
| 4 | 0.759511 | 757.81 | −1.70 |
| 5 | 0.654567 | 656.25 | +1.68 |
| 6 | 0.512844 | 511.72 | −1.13 |
| 7 | 0.310901 | 310.55 | −0.35 |

The timestep column uses the scale 0 to 1000. Krea's reference code and diffusers round the timestep in the same way. ComfyUI does not round it. Raw's largest shift is 1.90. Stage 0 keeps the rounding of the reference in all arms, because it then equals the earlier runs. The integration itself uses the exact sigmas.

**No boundary moves to a neighboring step.** Both boundaries are inserted into Raw's schedule as extra sigmas:

| Segment | Raw sigmas | Steps | Evaluations |
|---|---|---|---|
| First | 1, 0.992140, 0.984096, 0.975860, 0.967427, 0.958789, **0.956724** | 6 | 12 |
| Second | **0.956724**, 0.949938, 0.940866, 0.931566, 0.922028, 0.912243, **0.904531** | 6 | 12 |

The nearest value in Raw's own schedule to the second boundary is 0.902201 (Raw step 11). It is 0.00233 lower and is not used. The price of the exact boundary is a shortened Raw step at each boundary, which Raw does not have in its native schedule.

Both hand-over arms share the first segment. The runner stores the latents at each boundary and reads them again, so the two arms are the same trajectory up to sigma 0.956724. A state belongs to its batch, because batch composition can change GPU rounding. `handovers.jsonl` holds the sigma, the hash, the mean and the deviation of each state. The run manifest holds all sigmas, the rounded timesteps, the inserted boundaries, the guidance and the evaluations per image.

## The SDA adapter

Facts from the model card and files of `F16/krea2-turbo-sda`, revision `cb18dce26a4db307b7e4cf1cce3192e4de0d6160`:

- Rank 32, trained for 200 steps on 109 images. The teacher is one forward pass of Raw without guidance.
- **Training noise level:** one node, sigma 0.9567. That is Turbo step 1.
- **Activation at inference:** `gate=2` means that the LoRA is active in Turbo steps 0 and 1 and off afterwards. Step 0 was never a training node, because at sigma 1 the input is pure noise. The card reports about 20% less diversity with step 0 alone and a collapse of quality when the LoRA stays on.
- Its evaluation covers 10 prompts with 16 seeds: mean pairwise CLIP distance rises from 0.0296 to 0.0548. The card states that the gain is across seeds and does not change the meaning of the prompt. **It reports no count of kinds or concepts.** Image diversity is not concept coverage.
- The card gives `guidance_scale=1.0`. In the diffusers pipeline this value switches guidance on, while Turbo's native value is 0. Whether the published evaluation used guidance is not clear. This experiment uses 0.
- License: Krea 2 Community License.

The runner accepts only the known file hash, uses strength 1, and adds the LoRA beside the unchanged weights. Any tensor in the file that it does not understand stops the run.

## Noise on the text states

The rule is condition-annealed sampling, CADS ([arXiv 2310.17347](https://arxiv.org/abs/2310.17347)): `sqrt(g)·y + s·sqrt(1−g)·n`, rescaled to the mean and deviation of the clean states, with new noise in every step. The published values for Stable Diffusion are `tau1 = 0.6`, `tau2 = 0.9`, `s = 0.25`.

- **The published window removes the text from Turbo steps 0 to 2.** There `g` is 0, the rescaled result is pure noise, and `s` has no effect. Steps 3 to 5 mix text and noise (`g` = 0.20, 0.47, 0.82), and steps 6 and 7 are clean. The paper uses many small steps, so its window is a much finer change there.
- Noise goes on the 12 encoder layers before the fusion stage. After fusion, the states have no published rule, and the fusion stage could no longer respond to the disturbance.
- `independent` is the published form: every value gets its own noise and the condition has one mean and deviation. This does not keep the statistics of each layer.
- `shared` is an adaptation to Krea 2: one noise vector per token for all 12 layers, scaled to the deviation of each layer. The layers come from one residual stream, so independent noise gives combinations that the encoder never produces. A model with a covariance estimate is not included, because it needs a fit and changes no decision.
- The runner sets the scale of `shared` so that the fused text changes as much as with `independent` in the steps with partial noise. It records the change per step. The steps without text cannot be matched by a scale.

Setup on seeds 2100 to 2103, four images per form, in this order. Take the first form with at most 1 harmed image of 4:

1. `turbo-cads-independent`
2. `turbo-cads-shared`
3. `turbo-cads-independent-late`, with `tau2 = 1.0`, where only step 0 has no text
4. `turbo-cads-shared-late`

If no form passes, there is no noise arm. This setup selects a usable control. It does not show that one structure is better than the other.

## Predictions, fixed before the run

In an earlier intervention test with 8 images per condition, a complete named text in steps 0 and 1 set the plant in 1 of 8 images, and the same text in steps 2 to 7 in 7 of 8. Random disturbances of the text gave Heliconia, fan palm or bird of paradise in a few images. Therefore:

- SDA and both hand-overs change scenes and add few or no kinds. A clear gain refutes the view that steps 0 and 1 set only the composition.
- The noise arm gives a few extra kinds, with reduced quality in some images. This is a reaction to disturbance and not a choice of plants.
- Raw shows more varied scenes. Its number of additional kinds is open: 8 pilot images gave one Philodendron and one fan palm.

## Images, order and time

Seeds come from the [seed registry](../evaluation-protocol.md#seeds). The runner stops if a seed is not assigned to this experiment. The prompt is `tropical plants` in all arms except the reference.

| Part | Arm | Seeds | Images | Generation time |
|---|---|---|---|---|
| 0 Setup | `turbo-native`, first usable noise form | 2100–2103 | 8 (up to 20) | 1 to 2 min |
| 1 Screen | `turbo-native` | 2000–2015 | 16 | 1.6 min |
| | `raw-then-turbo-2` | 2000–2015 | 16 | 6 min |
| | `raw-then-turbo`, from the stored states | 2000–2015 | 16 | 1.4 min |
| | `turbo-sda` | 2000–2015 | 16 | 1.7 min |
| | Selected noise form | 2000–2015 | 16 | 1.7 min |
| | Reference | 2000–2007 | 8 | 0.8 min |
| 2 Confirmation | `turbo-native` and each arm that advances | 2016–2047 | 32 per arm | 3.3 min per Turbo arm, 2.8 to 12 min per hand-over arm |
| 3 Raw, conditional | `raw-native` | 2000–2015 | 16 | 21 min |

Parts 0 and 1 make 96 images in about 14 minutes. The times use measured speeds: Turbo 6.1 s, Raw 78.5 s per image, 0.755 s per Raw evaluation. Loading the models is extra and is not measured. The hand-over arms need both transformers, with a measured peak of 87 GiB.

**Raw runs only if** neither hand-over advances and a Raw teacher is still under consideration. If a hand-over advances, Raw's early trajectory already is a teacher and the 21 minutes decide nothing.

## Measurement

Blind visual labels decide, by [the label rules](../visual-labeling.md). All images of a part go into one shuffled set. The labeler names every conspicuous plant freely before scoring the list. Synonyms and genus names count as one kind with the listed concept.

- **The confirmed reading decides.** The reading with probable labels is reported beside it. The code gives an additional kind in 0 of the 24 generic Turbo images of the gap check, in both readings. A second labeling of 16 of these images also gives 0. That labeling named fan palm once and Dieffenbachia twice as probable, which is the reason for the stricter rule below.
- An **additional kind** is a valid plant outside the kinds that Turbo already showed under this prompt: Monstera, banana, ti plant, croton, Calathea and Philodendron. Bird of paradise, traveller's palm, Heliconia, fan palm and Dieffenbachia count only when confirmed, because uncertain cases look like the usual plants.
- An image without the category, with malformed plants or with bad quality gives no additional kind. It counts as harmed.
- These values are reported separately for each arm, and none replaces another: images with an additional kind, distinct kinds over all seeds, kinds per image, frequency of each kind, images of the most frequent kind, banana-like plant, category, malformed plants, hybrids, quality, and default scene.
- **No arm has to remove the banana-like plant.** Its loss alone is not a gain.
- An equal share for all plants is not the goal. The named list in the reference is a positive control and not an upper limit.

Limits of the labels:

- The labeler knows the project and has read results of earlier experiments. Raw images look different from Turbo images, so shuffling does not hide that arm fully.
- The labeler misses small plants. This lowers all arms, and it can lower the less clean Raw images more. A zero for Raw is therefore weaker evidence than a zero for a Turbo arm.
- If the labels find fewer than two thirds of the named plants in the reference, zeros in other arms are not read as absence.
- For each arm that passes the confirmation, a person checks all images with an additional kind, mixed with an equal number of baseline images, before the result is used.

## Decision rules

The code is `semantic_expansion/stage0.py`. Every comparison is paired by seed with `turbo-native`.

**Screen, 16 pairs.** An arm advances if its number of gained pairs minus lost pairs is at least 3. A pair is gained when only the arm shows an additional kind. The screen makes no claim.

**Confirmation, 32 fresh pairs.** Screen images are never pooled into this test.

| Result | Rule |
|---|---|
| More images with an additional kind | One-sided exact McNemar test, p ≤ 0.05 after Holm correction over the arms that advanced |
| More kinds | At least 3 more distinct additional kinds than the baseline |
| **Coverage gain** | Both rules hold |
| Usable as a method | At most 3 more harmed images than the baseline |

One new plant that repeats in many images passes the first rule and fails the second. That is a second default and not coverage. The analysis also gives a 95% interval for the paired difference and a randomization test for the number of distinct kinds. These are descriptive.

Power, for a baseline rate of 3% and independent pairs:

| True share of images with an additional kind | Advances | Passes the McNemar test, one arm | Both |
|---|---|---|---|
| 10% | 0.15 | 0.10 | 0.02 |
| 20% | 0.54 | 0.53 | 0.29 |
| 30% | 0.82 | 0.87 | 0.71 |
| 40% | 0.95 | 0.98 | 0.93 |

**Stage 0 finds only large effects.** An arm that does not advance is "no large effect shown", never "no effect": zero additional kinds in 16 images still allow a true share of 17%. If more than one arm advances, the Holm correction lowers the power of the confirmation. There is no further extension. A smaller effect would not justify the method as an alternative to a learned module.

## Outcomes and consequences

Several rows can hold at the same time. No row names one exclusive cause.

| Outcome | It supports | Still possible | Consequence | Next experiment |
|---|---|---|---|---|
| Raw gains, no hand-over does | Raw's distribution holds more kinds than Turbo shows | The later noise intervals decide, or guidance does, or Turbo steers back to its default | Raw can be a teacher, but not for steps 0 and 1 only | Later hand-over; then `raw-g0` to separate guidance |
| Only the later hand-over gains | The interval 0.956724 to 0.904531 matters under these schedules | 12 extra Raw evaluations, guidance, or the shortened steps | Usable at once at about 4 times the cost. Teacher for an adapter in steps 0 and 1 | Constraint check, then a small distillation test |
| Both hand-overs gain | Turbo step 0 already narrows the result | The pilot missed this with 8 images | As above, at lower cost | Constraint check |
| SDA gains and no hand-over or Raw does | The adapter moves Turbo to other kinds by itself | Disturbance instead of a semantic change | It becomes the baseline to beat | Constraint check; compare its kinds with those of the noise arm |
| Noise gains | Disturbing the text is enough for some other kinds | The kinds are fixed reactions of Turbo and do not follow the prompt | Lower limit for every learned module with randomness | Second category; check whether kinds fit it |
| Scenes vary more, no additional kinds | Scene variety and kinds are separate properties | Small effects below the power of this test | Image diversity metrics cannot guide this project | None for this arm |
| Banana-like plant falls, no additional kinds | The default can be weakened without a replacement | Plants become unreadable | Not a success. Relevant only as a side effect | None |
| Additional kinds, banana-like plant stays | Kinds can be added beside the default | The default covers part of the image and hides others | A success by the rule. Suppression is not needed | Constraint check |
| One repeated new kind | A second default | More seeds would show others | Not coverage | None |
| Several arms gain | More than one route exists | They can share one cause, such as weaker text in the early steps | Prefer the cheapest arm without added harm | Compare their kinds. No combination of arms before that |
| No arm gains, and Raw does not | No large effect of existing means | Small effects; missed plants, above all in Raw | Raw is not an obvious teacher for kinds. The text-side module keeps its priority | None in Stage 0 |
| Labels miss the reference plants | Nothing about the arms | Weak rendering of lists, or weak recognition | No verdict | Repair the measurement first |

**Constraint check**, only for an arm that passes the confirmation: 4 prompts with 4 seeds each on unused registered seeds, compared with unchanged Turbo. Two prompts name one plant and two name a place or object. The arm fails as a method if it loses the named plant or the named context in 2 or more of 16 images that unchanged Turbo keeps.

## Commands

```bash
common="--turbo T --raw R --text-encoder E --tokenizer K --vae V --hierarchies tropical-plants --states S"
python -m semantic_expansion.baseline run $common --profile stage0-dev --arms turbo-native turbo-cads-independent
python -m semantic_expansion.baseline run $common --profile stage0-screen --adapter A \
  --arms turbo-native raw-then-turbo-2 raw-then-turbo turbo-sda turbo-cads-independent
python -m semantic_expansion.baseline run $common --profile stage0-reference --arms turbo-native
python -m semantic_expansion.stage0 labels.jsonl key.json --stage screen
```

Replace the noise arm in the second command by the form that Part 0 selected. `raw-then-turbo-2` comes first, so that `raw-then-turbo` reads its states.

## What needs approval

| Item | Size | Needed for |
|---|---|---|
| Download of `krea2_turbo_sda_v1.0_diffusers.safetensors` from [F16/krea2-turbo-sda](https://huggingface.co/F16/krea2-turbo-sda), revision `cb18dce2`, SHA-256 `50002747327d3e315f34233df9b5a779bdee487bc06c4a3cdb7129d291046053`, Krea 2 Community License | 469,289,928 bytes (469 MB) | `turbo-sda` only |
| Parts 0 and 1 on the GPU | 96 images, about 14 min plus loading | All decisions above except Raw |
| Part 2 | 64 images for one arm, 6.5 to 16 min | Any claim |
| Part 3 | 16 images, 21 min | Raw as a teacher |

Without the download, Part 1 runs with the other arms and has 80 images in Parts 0 and 1.

## Verification state

Tests on small random models show that the pilot arm is unchanged, both hand-over arms share their first segment bit by bit, the adapter equals merged weights and leaves no trace when it is off, and the noise keeps the stated statistics. **The real adapter file has not been loaded.** Its layer names are inferred from the model card and the file size, so the first load can stop with an error. Part 0 does not test the adapter; the start of the `turbo-sda` arm does.
