# Krea 2 baseline

This experiment measures what the unchanged Krea 2 Raw and Turbo models show for generic, explicit and expanded prompts. It decides whether there are capabilities that an explicit name reaches and a generic prompt does not express.

Status: a pilot has run on both models. See [pilot results](../results/krea2-pilot.md). The [category test](../results/krea2-gap-check.md) supports the gap for Turbo and `tropical plants`. A [second test](../results/krea2-second-gap-check.md) covers landforms and another wording. A [third test](../results/krea2-phrase-check.md) uses two other wordings for landforms. The larger profiles have not run.

## Questions

1. **Explicitly accessible capability.** Does the model render a concept correctly when the prompt names it? This is a lower bound on model knowledge. A failed name does not show that the knowledge is absent.
2. **Default expression.** How often does the same concept appear under the generic prompt?
3. **Gap.** Which accessible concepts are rare by default?

Questions 1 and 2 follow the split between default-mode diversity and generalization capacity in DIMCIM (arXiv 2506.05108), applied to subordinate concepts and not to attributes.

## Native settings

Source facts from [krea-ai/krea-2](https://github.com/krea-ai/krea-2) at `db3984f`:

| | Raw | Turbo |
|---|---|---|
| Steps | 52 | 8 |
| Krea guidance `g` in `cond + g*(cond - uncond)` | 3.5 | 0 |
| Common CFG scale `1 + g`, used by ComfyUI | 4.5 | 1 |
| Time shift `mu` at 1024×1024 | 0.90625, from resolution | 1.15, fixed |
| Documented resolution | up to 1K | 1K to 2K |

- Both arms use 1024×1024. It is inside both documented ranges and gives both models 4096 image tokens. Turbo's README example uses 2048×2048, so a conclusion about Turbo at 2K needs its own run.
- The script defaults of `inference.py` are 28 steps and `g = 4.5`. The README recommends 52 and 3.5 for Raw, and this experiment uses the README values.
- Krea describes Raw as a base for fine-tuning and does not recommend it for inference. Raw is measured here because it shows the distribution before distillation.
- Quantized transformers are rejected. They can change internal representations, and their effect on this measurement is unknown. A scaled FP8 text encoder is accepted and expanded to bfloat16, but its rounding error stays in the text conditioning. Such a run is marked `native_config: false`. The main result needs the full-precision encoder, or a measurement that shows equal results.
- The rotary frequencies of the text encoder stay in float32, as in diffusers and ComfyUI. Krea's `inference.py` casts the whole encoder to bfloat16, which by PyTorch's module rules also rounds these frequencies. The effect on images is not measured.
- Noise comes from a CPU generator per image in float32 and is then cast. Krea's script draws bfloat16 noise on the GPU. The distribution is the same up to rounding, but a seed gives a different image than in Krea's script or in ComfyUI.
- The timestep is rounded to bfloat16 before its embedding, as in Krea's script and diffusers. ComfyUI embeds it in float32. The shift is at most 1.72 of 1000 for Turbo (step 2) and 1.90 for Raw. The first step is exact. The [Stage 0 protocol](krea2-stage0.md#schedules) lists the values. The effect on images is not measured. ComfyUI also uses `mu = 1.15` for both models by default, so its default Raw schedule at 1024×1024 differs from Krea's.

## Prompts

| Condition / context | Text | Purpose |
|---|---|---|
| `generic` / `bare` | `tropical plants` | Default expression |
| `generic_paraphrase` / `bare` | other wordings that name no concept | Sensitivity to wording |
| `explicit` / `bare` | the concept name | Explicitly accessible capability |
| `explicit` / `in-category` | generic prompt, then the concept name | The same capability with the category words present. It also gives a donor for swaps of the name and suffix tokens |
| `explicit` / `name-first` | the concept name, then the generic prompt | Tests word order. The text encoder is causal, so only this order lets the category tokens carry the name |
| `expanded` / `krea-expander` | output of Krea's published expansion prompt, one per seed | Practical baseline |
| `expanded` / `oracle-list` | generic prompt with three random listed concepts, one draw per seed | Reference that uses the answer key |

Krea's expansion prompt tells the language model not to invent specific details. It may therefore add style and lighting and name few concepts. `named_concepts` records which expansions name one, so the two effects can be separated.

## Arms

| Arm | Native | Purpose |
|---|---|---|
| `raw-native`, `turbo-native` | yes | Main result, each compared with its own explicit prompts |
| `raw-g0`, `raw-g1`, `raw-g2` | no | Effect of guidance. Lower guidance is known to widen distributions, so a later mechanism must beat it |
| `raw-then-turbo` | no | Raw covers the noise interval of Turbo step 0, from sigma 1 to 0.956724, in 6 Raw steps, and Turbo runs its steps 1 to 7. The boundary is inserted into Raw's schedule, so the last Raw step is shorter. Tests whether the first distilled step narrows the distribution. The hand-over matches sigma because the two time shifts differ |

A Raw–Turbo difference combines weights, step count and guidance. `raw-native` against `turbo-native` does not isolate distillation. `raw-g0` removes the guidance difference but takes Raw outside its documented settings.

## Measurements

Two instruments share the work, because the identity judge finds a named plant that is the subject but misses most plants in wide generic scenes ([validation on pilot images](../results/krea2-pilot-judge.md)):

- **Explicit prompts:** the identity judge.
- **Generic, paraphrase and expansion prompts:** blind visual labels, following the [evaluation protocol](../evaluation-protocol.md#wide-generic-scenes). Judge verdicts are not a coverage result here.

- **Explicit success** per concept: identity rate under explicit prompts, corrected for judge error.
- **Default rate** per concept: share of generic images in which the blind labels call the concept clear. Report the share that is only possible separately.
- **Concentration**: effective number of concepts and of visual groups, and the share of the most frequent group, from the blind labels.
- **Hybrids, unidentifiable subjects and valid members outside the list**, each as its own share.
- **Quality and constraints**, so that broken images do not count as variety.

General diversity metrics such as CLIP distance or LPIPS are not evidence of concept coverage.

## Stopping rules

- Run the pilot for the two native arms first. Stop and correct the setup if the pilot shows broken images or failed samples.
- Run the diagnostic arms only in categories where the native arms show a gap.
- Do not generate held-out categories in this experiment.

## Sample size and decision rules

These rules are fixed before generation.

- The `core` profile makes 8 explicit images per concept: 4 with the name alone and 4 with the category words. Report both wordings, and pool them for this rule.
- With 8 explicit images, a concept is *accessible* when the lower end of its 95% Wilson interval exceeds 0.5. This requires at least 7 of 8 correct before correction for judge error. A concept that misses the rule is *not shown to be accessible*. That is not proof of absence.
- With 64 generic images, zero occurrences give a one-sided 95% upper bound of 4.6% for the default rate.
- Zero occurrences alone do not show a gap. In a category with 100 valid members, an even distribution also gives most of them zero in 64 images. The gap claim therefore needs concentration: the generic distribution must be more concentrated than the `oracle-list` reference at an equal number of images, and accessible concepts must be among the missing ones.
- The `pilot` profile checks timing, the runner and plausibility. It supports no coverage claim.

### Smallest test for a whole category

The `gap-check` profile and `python -m semantic_expansion.gap_check` ask one question: does the generic prompt leave out most plants that the model draws by name? The profile makes 24 generic images with seeds 16 to 39, which the pilot did not use, and 2 images per non-withheld concept with the prompt `<generic>, <name>`. For `tropical-plants` this is 24 + 42 = 66 images. Blind labels score all of them. The following rules are fixed before generation.

- A concept counts as *drawn by name* when it is clear in both of its images. Two images are weak evidence for one concept. The claim concerns the share over all 21 concepts and not single ones.
- **Reference:** each generic image keeps its number of clear, drawn-by-name concepts, but the concepts are drawn evenly without replacement. The number of distinct concepts over 24 images gives the reference distribution.
- **Gap supported:** at least 14 of 21 concepts are drawn by name, and the distinct concepts in the generic images are fewer than half of these and below the 2.5% limit of the reference.
- **Gap refuted:** at least 14 concepts are drawn by name, and the generic images show at least half of them.
- **Not testable:** fewer than 14 concepts are drawn by name, or the generic images contain fewer than 10 clear labels. The second case means that the images show unlisted or unidentifiable plants, which is reported as its own result.
- Other outcomes are undecided. Add generic seeds only in that case.

At the pilot's label density (11 clear labels in 16 images), an even distribution over 21 concepts shows about 12 distinct concepts in 24 images, and at least 7 in 97.5% of simulations. The pilot images showed 3 in 16. Pilot images are reported separately, because they suggested the hypothesis.

Limits: the result covers the wording `tropical plants`, Turbo and the encoder precision of the run. An even distribution is a reference for concentration and not a claim about what a natural photo collection contains. A list made by people also includes concepts that rarely grow together in one scene. With a scaled FP8 encoder, the result describes that configuration. Generic and named prompts use the same file, so the comparison stays fair, but full precision needs its own check before a claim about the native configuration.

### Second category and second wording

The first category test covers one category and one wording. One further run of 80 Turbo images tests both limits. The rules are fixed before generation.

```
python -m semantic_expansion.baseline run --label second-gap-check --designs landforms=gap-check tropical-plants=gap-wording --arms turbo-native ...
```

| Part | Images | Question |
|---|---|---|
| `landforms`, `gap-check` | 24 for `a natural landform`, 32 for 16 non-withheld concepts with 2 seeds each | Does the gap exist in an unrelated domain? |
| `tropical-plants`, `gap-wording` | 24 for `plants of the tropics` | Does the gap depend on the words `tropical plants`? |

- `landforms` is the only other development hierarchy for which the judge supports coverage comparisons without larger samples. Chairs need at least 96 seeds. Validation and held-out hierarchies stay unused.
- `plants of the tropics` is preferred to `tropical foliage`, because "foliage" legitimately excludes flowers and fruit.
- The category rules above apply to `landforms` with 16 concepts: at least 11 must be drawn by name.
- The wording uses the 19 plants that the first test drew by name, and the same limits for its own 24 images. `gap_check --named-from` applies them.
- Report the wording result alone and the number of distinct plants in both wordings together. If the second wording shows other plants than the first, the wording selects a different narrow default. If it shows at least half of the 19, the gap belongs to the wording `tropical plants` and not to the category.
- A landform image often holds one subject. Landforms outside the list, such as an ordinary mountain, stay unlabeled. If they leave fewer than 10 clear labels, the result is "not testable", and their share is reported.

### Four label levels

Each listed concept gets one level per image, by the same visual criteria whether or not the prompt names it: confirmed, probable, ambiguous or absent. [visual-labeling.md](../visual-labeling.md) defines the levels and the diagnostic features. These uses are fixed before the 80 images have labels.

| Reading | Counts in named images | Counts in generic images | Role |
|---|---|---|---|
| `primary` | confirmed | confirmed | Decides the result |
| `lenient` | confirmed, probable | confirmed, probable | Checks that strict labels do not create the gap |
| `against-gap` | confirmed | confirmed, probable, ambiguous | Upper limit for the default. It treats the two conditions differently on purpose, so it is no estimate and gives no verdict |

- A result is called *robust* when `primary` and `lenient` agree. A disagreement is reported as such and not resolved by choice.
- `against-gap` is reported beside them. It counts one ambiguous plant for every lookalike, so also report the number when each undecided object counts once.
- The wording test takes the plants drawn by name from the `primary` reading of the relabeled first test.
- For the first test, four-level labels were requested after its result was known. The original rule and labels stay the reported result, with the revised labels beside them.
- These levels measure single concepts. Repetition of a whole scene, with the same co-occurring plants and arrangement, is a separate question and does not enter these rules.

### Near-zero coverage, and how the model reads the category

The category rules above need at least 10 clear labels in generic images, so they give no verdict when a default shows almost nothing from the list. This separate rule covers that case. It applies to runs that are generated after it was written. The verdicts of the earlier tests stay as they are, and applying the rule to their images is exploratory.

Every generic image gets one more blind label, *category reading*: does the main subject belong to the category, listed or not?

| Label | Landforms |
|---|---|
| `member` | A relief form is the main subject and its outline is mostly visible, listed or not, for example a hill, cliff, valley, headland or shore platform |
| `borderline` | Such a shape is present but not the main subject, or only a small part of it is visible |
| `other` | Ordinary ground, loose stones, water or vegetation without a distinct landform. This includes small streams, pools and ordinary shorelines, which go into the note |

The unit is one generic image with its own seed. Let *S* be the number of images with at least one confirmed concept that is drawn by name, and *M* the number of `member` images. All bounds are one-sided 95% Clopper-Pearson bounds.

1. **Scope.** The rule applies when the generic images hold fewer than 10 confirmed labels of concepts drawn by name, and at least two thirds of the tested concepts are drawn by name. With 10 or more labels, the category rules above apply.
2. **Near-zero coverage** holds when the upper bound of *S* is below 20%. For 24 images this means *S* of 0 or 1. If *S* is 2 to 4, another 24 seeds may be added once, and near zero then means at most 4 of all 48. Over both stages, a true share of 20% passes with probability 0.048, and a true share of 5% with 0.92. The first stage alone passes at 5% with 0.66, so a miss there is not evidence of coverage.
3. **Reading.** The category is *recognized* when the lower bound of *M* is above 50% (at least 17 of 24), and *read as something else* when the upper bound of *M* is below 50% (at most 7 of 24). Between these limits the reading is undecided. The scope and the reading use only the first 24 images. Added seeds serve only the coverage count.

| Coverage | Reading | Verdict |
|---|---|---|
| near zero | recognized | Accessible listed concepts are nearly absent by default, although the model recognizes the category |
| near zero | read as something else | The phrase does not reach the category. No claim about its members |
| near zero | undecided | Near-zero coverage, cause open |
| not near zero | any | Low coverage, undecided. This is not a refutation of the gap |

- Repeat the rule with confirmed and probable labels in both *S* and the list of concepts drawn by name. The verdict is *robust* when both agree.
- Report `borderline` images separately. They never count as `member`.
- The definition of `member` can decide the verdict, because a wide glossary also lists stream channels and tide pools. Report the reading a second time with images of streams, pools and shores counted as members (`extra.broad_member`). If the two readings differ, the verdict depends on the definition, and the report says so.
- The definitions in the [evaluation protocol](../evaluation-protocol.md) and the [labeling rules](../visual-labeling.md) are the shared source for this rule.
- "Nearly absent" describes the output. It does not say where in the model the concepts are lost. Suppression needs the same result for category paraphrases that name no listed concept, and a causal test.
- Do not pool wordings for a verdict.

**What a mechanism must do from this start point.** An entropy-based count is weak when almost nothing is identified. The primary measure is therefore the paired difference in *S* at equal seeds against the unchanged model, with one-sided exact McNemar test at 5%. The mechanism must also add at least 3 distinct confirmed concepts, so that one new fixed plant or landform is not a success. This shows an effect. Acceptance still needs all conditions of the shared protocol.

### Geological wordings

One small run asks whether `a natural landform` failed because of how Turbo reads the phrase. Turbo makes 24 images with seeds 16 to 39 for each of two phrases that name no listed concept:

- **Primary:** `a geological formation`, a common name of the category without the words "natural" and "landform".
- **Secondary:** `a large geological landform`, which keeps "landform" and adds the scale that was missing in the streams and tide pools of the first phrase. "Large" may favor mountains, so its result is not a neutral default. It is reported with its own numbers and does not change the verdict of the primary phrase.

`a landscape shaped by nature` is left out, because it asks for a landscape and not for a landform. The 13 landforms that the first landform test drew by name are the reference, so no named images are generated again.

The blind set also holds the 24 earlier images of `a natural landform` and 8 earlier named images. The named images check the reading label: at least 7 of 8 must be `member`, or the reading label is not used. This control shows whether clear members are recognized. It does not show whether other images are rejected. The labeler has seen these 32 images before, so their readings are not fresh.

| Outcome for a phrase | Meaning |
|---|---|
| At least half of the 13 landforms appear | `a natural landform` failed because of its wording. The category itself is expressed broadly |
| Category recognized, coverage near zero or concentrated under the rules above | The gap holds although the category is understood. Landforms are a valid test case for a mechanism |
| Both phrases are read as something else | Landforms do not suit gap claims with such phrases. Use another category |
| The two phrases differ | The wording selects the default. Report both, and do not choose the phrase that fits a hypothesis |

| Observation | Consequence |
|---|---|
| Named concepts render well, generic images concentrate on a few | Accessible capabilities are not expressed by default. Continue with conditioning swaps |
| Named concepts render poorly | The category has no verified target, so a gap claim is not possible. Test other names or contexts, or use another category |
| Raw is broad and Turbo is narrow | Target the distilled model, and test the first step before the text path |
| Raw is broad only at low guidance | Guidance is a strong baseline, and the text encoder is a less likely cause |
| Generic images are broad in both models | The premise fails for that category |

## Known confounders

- A bare species name changes subject scale, background and photographic style as well as identity. The `in-category` context reduces this difference but does not remove it.
- The judge may name a familiar concept when an image is ambiguous. That inflates common concepts.
- Listed concepts were chosen by people. Coverage of the list is not coverage of the model's knowledge.
- On 106 pilot images the judge found 53 of 59 clear plants when one was named, but 3 of 24 in generic scenes. Comparing judge verdicts between the two conditions would therefore create a false gap.
- The blind labels come from a vision model. A person checked only [30 selected images](../results/human-label-check.md), and small or occluded plants can be missed.
- Batch composition can change GPU rounding. The image records keep batch id and size. The baseline does not couple samples.

## Resources

| Item | Estimate | Basis |
|---|---|---|
| Transformer weights, GPU | 23.9 GiB each in bfloat16 | 12,820,073,036 parameters in the diffusers model definition |
| Text encoder weights, GPU | about 9 GiB | 4B-class model in bfloat16, not measured |
| Arms with one transformer | one 48 GB GPU is likely enough | weights above plus activations, not measured |
| `raw-then-turbo` | both transformers resident, about 57 GiB of weights | sum of the rows above |
| Transformer evaluations per image | Raw 104, Turbo 8 | steps, doubled when guidance is on |

Measured on an RTX PRO 6000 Blackwell with batch size 4: Turbo takes 6.1 s per image and about 58 GiB of VRAM in total. Raw takes 78.5 s per image.

Raw is therefore too slow for the full profile. Turbo carries the full measurement. Raw answers one narrow question with few images: is the generic distribution already concentrated before distillation? Turbo images with the same seeds are the comparison. Add Raw images only where that question stays open.

## Reproduction

Install a CUDA build of PyTorch, then `pip install -e ".[krea2]"`. The Raw and Turbo transformer weights need acceptance of Krea's license on Hugging Face. The loader accepts Krea's original files, ComfyUI repackaged files with the same tensors, and diffusers folders, all in BF16 or F32. The text encoder and VAE can be ComfyUI files. A single text encoder file needs a Qwen tokenizer folder, such as `comfy/text_encoders/qwen25_tokenizer` in ComfyUI. Nothing is downloaded unless `--allow-download` is given.

```
python -m semantic_expansion.baseline plan --profile pilot
python -m semantic_expansion.baseline expand --text-encoder <model folder>
python -m semantic_expansion.baseline run --arms turbo-native raw-native --turbo <file> --raw <file> --text-encoder <file> --tokenizer <folder> --vae <file> --profile pilot
```

`run` writes images and contact sheets to `runs/`, which Git ignores. It copies the manifest, prompts, image records and a timing summary to `results/krea2-baseline/<run_id>/`. `runs/<run_id>/progress.txt` shows the image count, speed and time left after each batch. A repeated `run` command continues an interrupted run. It refuses to mix different code commits, weights or settings in one run directory.
