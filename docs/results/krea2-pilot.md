# Krea 2 pilot

This pilot checked the runner, speed and plausibility of images. One reader inspected the images by eye and knew the prompts. The counts are impressions from small samples, not measurements. [Blind labels and the calibrated judge](krea2-pilot-judge.md) were applied to the same images afterwards.

## Setup

- Native sampling settings of each model, 1024×1024, BF16 transformers, batch size 4, code at `a8f7c9f`.
- Deviation: the text encoder was scaled FP8, expanded to bfloat16.
- Provisional list of six plants, named mostly by species. It is not the list in `concepts/`.
- Turbo: 76 images. Raw: 14 images, reduced because of its generation time. No sample failed.
- The Raw run used a local profile with 8 generic and 6 explicit images. It equals `generic-only` plus `names-only` in the current code.
- Images and generation records are kept locally. Labels and judge scores are in `results/krea2-pilot-judge/`.

| File | SHA-256 |
|---|---|
| Raw transformer | `f99bb0ff8e362b77342bc4994e0c50906fe7ef7074864b181b7d48d2fa6d03d7` |
| Turbo transformer | `78bbf8f4165eda19cea3cb06c78089221932a39e2eed8af9da741f942c47ffb3` |
| Text encoder, scaled FP8 | `54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094` |
| VAE | `a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f` |

## Observations

**Explicit names.** Images in which the plant is recognizable:

| Name | Turbo, of 8 | Raw, of 1 |
|---|---|---|
| Monstera deliciosa | 8 | 1 |
| Alocasia amazonica | 8 | 0, a plain green leaf |
| bird of paradise flower | 8 | 1 |
| traveller's palm | 8 | 1, leaf base only |
| Heliconia rostrata | 0 as this species. A heliconia with upright flowers | 0, same error |
| Anthurium andraeanum | 0 reliable. White-veined leaves of another species | 0, same error |

**Generic prompt `tropical plants`.**

- Turbo, 16 seeds: nearly the same scene each time, with one tall banana-like plant. Monstera is clear in 5 images and doubtful in 2. The other five plants do not appear.
- Raw, 8 seeds: the scene differs in almost every image. The banana-like plant appears in about 3 of 8, against 8 of 8 for Turbo at the same seeds. None of the six plants is clearly visible.

**Three listed names in one prompt.** All three plants are visible in 8 of 8 Turbo images, with the same species errors.

**Cost.** Turbo 6.1 s and Raw 78.5 s per image on an RTX PRO 6000 Blackwell. Each run used about 58 GiB of VRAM.

## Interpretation

These are hypotheses. The last column states what would refute each one.

| Hypothesis | Support | Refuted by |
|---|---|---|
| Turbo narrows the scene layout compared with Raw | Same seeds, visibly more uniform images | A blind or judge-based comparison without a difference |
| Scene variety and concept coverage are separate problems | Raw varies more, but does not show the listed plants more often | A larger Raw sample with clearly more listed concepts |
| The species errors come from something that both models share: base training, the text encoder or its FP8 rounding | Same errors in both models | Correct species with the full-precision encoder, or in one of the models |

The pilot does not establish a gap. Zero of 16 images still allows a rate of up to 17%, and zero of 8 up to 31% (one-sided 95% bounds).

## Follow-up: where Turbo's uniform layout comes from

Two diagnostic arms used `tropical plants` with the same seeds 0 to 7, at commit `9be2822`. No sample failed. The reader knew the arms.

| Arm | Scenes | Banana-like plant is the main subject | Listed plants visible | Quality |
|---|---|---|---|---|
| Turbo native | uniform | 8 of 8 | Monstera in 4 | clean |
| `raw-then-turbo`: Raw from sigma 1 to 0.957, then 7 Turbo steps | mostly uniform. One of 8 clearly keeps Raw's layout | 5 of 8, 2 doubtful | Monstera in 5 | clean |
| Raw native | varied | about 3 of 8 | none clearly | tangled leaves in some |
| `raw-g0`: Raw without guidance | most varied | 1 of 8 | none clearly | clearly worse, with drift away from the prompt |

- The hypothesis that Turbo's first step alone sets the uniform layout is not supported. Most of the narrowing happens after sigma 0.957.
- Missing guidance does not make Raw uniform. Turbo also runs without guidance, so guidance alone does not explain Turbo's uniformity. The distilled weights, the step count or both remain.
- The most varied arm shows none of the six plants. This again separates scene variety from concept coverage. Part of its variety is lower fidelity to the prompt.
- The test covers one early hand-over point. Raw ran 6 steps, with its last boundary exactly at Turbo's sigma 0.956724, and Turbo ran its steps 1 to 7. Turbo step 1 (sigma 0.956724 to 0.904531) was therefore not replaced. The [Stage 0 protocol](../experiments/krea2-stage0.md) adds a hand-over after that step.

## Comparison with blind labels

The blind labels were made on shuffled images without prompts, model names or access to the counts above.

- **Uniform layout: supported.** The banana-like plant is visible in 8 of 8 Turbo images, 7 of 8 `raw-then-turbo`, 2 of 8 Raw and 2 of 8 `raw-g0`. The arms share seeds, but the labels were given without knowledge of the arm.
- **Explicit names: supported at genus level.** All 54 single-name images show the named genus, including the Raw Alocasia image. The table above counts species, which is stricter.
- **Missing plants: supported.** Alocasia, Anthurium and traveller's palm are clear in none of the 16 generic Turbo images. Alocasia and traveller's palm are therefore accessible by name (8 of 8) but rare by default (at most 17%, one-sided 95% bound).
- **Corrected: Turbo's generic scenes are not limited to Monstera.** The blind labels also find ti plant and croton, which were outside the provisional list. They find a few listed plants in Raw as well.

Rare single plants do not prove a gap for the category, because an even distribution over many plants also makes each one rare. That claim needs the concentration test in the [protocol](../experiments/krea2-baseline.md).
