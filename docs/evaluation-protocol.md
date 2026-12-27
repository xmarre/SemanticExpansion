# Evaluation protocol

This protocol measures each property separately. No combined score exists, because a gain in one property can hide a loss in another.

## Dimensions

| Dimension | Question | Measured by | Error known? |
|---|---|---|---|
| Identity | Which listed concept does the image show? | `siglip2-so400m14-384` | Yes, on real photos |
| Coverage | How many concepts does the prompt reach? | Identity verdicts, corrected for judge error | Yes, through identity |
| Rendering fidelity | Are the visible cues of the concept correct? | Questionnaire, cue by cue, with foil cues | No |
| Context preservation | Does the image meet every other requirement and exclusion? | Questionnaire, one question per constraint | No |
| Hybrid concepts | Does one object merge two kinds? | Questionnaire | No |
| Image quality | Are there visible rendering errors? | Questionnaire, 0 to 3 | No |
| Overhead | Time and memory | Run records | Not applicable |

CLIP distance, LPIPS, FID and Vendi score may describe general variation. They are not evidence of concept coverage, because layout, color and defects also change them.

A result about a dimension with unknown error is exploratory. Before it supports a claim, a judge must answer the questionnaire on labeled photos and on a human-reviewed sample of generated images.

## Identity judge

The judge compares an image with the names of all listed concepts and returns raw match scores. The rule names a concept only when its probability among the listed concepts and its raw score pass two thresholds. Otherwise it returns `ambiguous` with the two or three concepts it cannot tell apart, then the visual group, then the category. Only a named concept counts toward coverage.

- The rule has three parameters. They are fitted on half of the development photos, then frozen for all hierarchies.
- The fit maximizes correct naming, with at most 10% false naming of concepts that are not on the list. That case is simulated: the true concept is removed from the list, and the rule is applied again.
- The judge sees only pixels. It does not receive the prompt, condition, intervention or file name.
- Each image is judged as a whole and in four corner crops that each cover 60% of the width and height. The whole-image verdict usually names nothing when a scene shows several kinds. Concepts named only in crops are secondary entities.
- Identity is measured at the level of the listed concept. Most listed plants are genera, so a wrong species of the right genus counts as the correct identity. When a prompt names a species, test the species with the cue questionnaire, using cues that separate it from other species of the genus.
- The judge weights are independent of the Krea 2 transformer. Qwen3-VL starts its vision encoder from SigLIP 2 weights ([arXiv 2511.21631](https://arxiv.org/abs/2511.21631)), but Krea 2 uses only the text part for conditioning.

Measured error per hierarchy, and the hierarchies that this judge cannot score, are in [judge-calibration.md](judge-calibration.md).

## Coverage statistics

The unit of observation is a view: the whole image or one crop. `metrics.arm_verdicts` collects the views, and all views of one seed are resampled together. Let `p` be the estimated distribution over listed concepts and `other`. It describes the share of views that show a nameable concept, not the share of images.

| Metric | Definition |
|---|---|
| `effective_concepts` (primary) | Exponential of the entropy of `p` over listed concepts |
| `expected_distinct_20` | Expected number of different listed concepts in 20 views |
| `identified_share` | Probability that a view shows any listed concept |

- `p` is the maximum-likelihood distribution given the verdict counts and the confusion matrix. Without this correction, random judge errors look like coverage.
- Concepts that the judge names in fewer than 30% of their reference photos count as `other`. Their verdicts look like `other`, so the correction could otherwise invent coverage from unnamed images. List them with every result.
- Report `identified_share` next to every coverage number. Coverage over few identified images is not comparable.
- Report verdicts for concepts without reference photos separately. The correction treats them as `other`.
- Intervals resample seeds, or batches when a method couples samples, and also resample the confusion matrix.
- A view that mixes several kinds often names none, so a method that puts more kinds into one image can lower `identified_share`. When it falls, inspect the unnamed views before rejecting the method.
- Compare arms at equal image counts, because both raw and corrected coverage depend on sample size.
- Use one primary comparison per experiment. Apply Holm's correction across hierarchies.

## Wide generic scenes

The identity judge recognizes a plant that is the subject of an image, but it misses most plants in wide scenes ([krea2-pilot-judge.md](results/krea2-pilot-judge.md)). Two rules follow:

- **Framing confound:** a method that only moves the camera closer raises judge coverage. Judge coverage alone never supports a claim about generic prompts.
- **Primary coverage data:** blind visual labels. Shuffle the images of all arms, hide prompt, arm and judge scores, and label each image by [visual-labeling.md](visual-labeling.md). Compute coverage from the confirmed labels, repeat it with probable labels added, and report the share of images where one plant is the subject. The judge's raw scores, compared between equal seeds for one concept, are supporting evidence.

`metrics.compare_arms` marks an estimate as insufficient when fewer than 10 seeds have a named concept.

## Presence and assemblage

A concept can be accessible by name and still appear only inside a fixed scene. Report concept presence and the surrounding assemblage as separate outcomes: a new plant in an unchanged scene is a gain in coverage, not in scene variety.

### Scene repetition

Scene distance is the mean image distance between seeds of one prompt. Two forms exist, and they answer different questions:

| Form | Question |
|---|---|
| Raw distance between seeds | How different are the images of this prompt? |
| Normalized concentration: raw distance divided by the distance between images that name different concepts of the category | How narrow is the prompt relative to the spread of its category? |

- Always report both forms together, with sample size, uncertainty, and the numerator and denominator of the normalized form. A category with very different members lowers the normalized value although its raw distance is large, so the two can point in different directions without contradiction.
- State which form a rule uses, and do not call a prompt "repetitive" from the normalized form alone.
- Neither form measures concept coverage. They never replace the confirmed labels, never count as a coverage gain and are never the target that a mechanism is tuned on.

### Context effects

A prompt that adds a setting, such as a greenhouse, can show new concepts for two reasons: its words prime the concepts directly, or the changed scene brings them in. A difference between such prompts supports only this claim: prompt context changes coverage. The claim that scene variety causes coverage needs an intervention that changes the scene without adding words that relate to concepts, and one that adds the words while the scene stays fixed.

### Category interpretation

Low coverage of a category prompt has two rival explanations: the model suppresses members of the category, or it reads the category phrase differently than the list does. Before low coverage is called suppression, test paraphrases of the category that name no listed concept, and report three shares of the generic images: a listed concept, a valid member outside the list, and no identifiable member.

### Near-zero coverage

Entropy and concentration are not defined well when generic images hold almost no listed concept. The normal rules need at least 10 confirmed labels of concepts that are drawn by name. Below that number this rule applies, for images generated after the rule was fixed:

- **Unit:** one generic image with its own seed. `S` counts the images with at least one confirmed concept that is drawn by name.
- **Near zero:** the one-sided 95% exact upper bound of `S` is below 20%: at most 1 of 24. If `S` is 2 to 4, 24 further seeds may be added once, and the limit is then 4 of 48. Over both stages, a true share of 20% passes with probability 0.048 and a true share of 5% with 0.92.
- **Reading:** `category_reading` of the first 24 images. The category is recognized with at least 17 members, read as something else with at most 7, otherwise undecided.
- **Scope:** decided on the first 24 images and not changed by added seeds.
- **Verdict:** near zero and recognized means that accessible listed concepts are nearly absent by default. Near zero and read as something else gives no claim about the members. A result above the limit is undecided and not a refutation.
- **Mechanism:** compare `S` at equal seeds with the unchanged model by a one-sided exact McNemar test at 5%, and require at least 3 additional distinct confirmed concepts. Such a small set shows an effect. The conditions below still decide acceptance.

Do not pool wordings, and repeat the verdict with probable labels included.

## Counting rules for interventions

These rules apply to every analysis that is fixed from contract version 2.0 on. Earlier protocols keep their own rule, and a corrected count stands beside the original one.

### Donors do not count

A donor is a concept or name whose text or states reached the image, in any step and at any site. It cannot show that the mechanism found something new.

- Neither the donor nor any member of its family counts as a new concept in that image. This holds for listed concepts and for open-vocabulary names.
- The family is the botanical family for plants (`semantic_expansion/contracts/families.tropical-plants.json`) and the `group` of the concept in other hierarchies. A donor without an entry stops the check. Pineapple, for example, belongs to the bromeliads.
- `contract.new_concepts` returns three counts: all, without the donor, and without the donor family. **The last one decides.** Report the others beside it, because a family is a broad unit: durian also excludes cacao and hibiscus.
- An arm that is meant to supply no listed concept lists its texts in `name_free_texts`. The plan check refuses a text with the name of a listed concept or of a known relative. It knows only the names in the contract files, so read the texts as well.
- The exclusion applies per image. A donor of one image can count in an image that did not receive it.

### Two readings, two verdicts

Run the same rule on confirmed labels and on confirmed-plus-probable labels. Report both verdicts side by side and state when they differ. The plan names the reading that decides before any image exists.

### Independent properties stay independent

Report these properties of an arm or control as separate values, each with its count and its limit:

| Property | Example of a value |
|---|---|
| Strength | Distance of the image latents, relative to the treated arm |
| Damage | Images without good quality, hybrids, malformed plants |
| Category | Images that keep the category |
| Coverage | Images with new concepts |

A control can be weak and damaging at once. One label such as `weak` that replaces the others hides this, and it can turn a control that failed twice into one that failed once. If a rule needs one word, it lists every limit that was crossed.

### Scripted verdicts and corrections

- The analysis code applies the fixed rule to the unchanged labels, and its verdict stays in the results.
- A correction found after the run is a second, named output with its reason, the affected images and its own verdict. It never overwrites the first one.
- The text of a result says which verdict is effective and why. A correction that exists only in prose is not enough: the code must reproduce it.
- A correction that is made after the outcome was known is exploratory. It can weaken a claim, and it cannot create a confirmatory one.

## Seeds

`semantic_expansion/contracts/seeds.json` is the registry of image seeds.

| Seeds | Purpose | State |
|---|---|---|
| 0 to 39 | Development | Used, outcomes known |
| 40 to 47 | Calibration | Used for activations. Images exist for 42 only, from the first campaign of the ComfyUI node |
| 48 to 63 | Development | Claimed by the full baseline profile, not run |
| 101 to 102 | Development | Used by the first campaign of the ComfyUI node |
| 1000 to 1015 | Calibration | Used for activations, no images |
| 2000 to 2015 | Confirmatory | Reserved for Stage 0, first stage |
| 2016 to 2047 | Confirmatory | Reserved for Stage 0, confirmation of selected arms |
| 2048 to 2099 | Confirmatory | Reserved for later tests |
| 2100 to 2103 | Calibration | Reserved for Stage 0 setup and strength |
| 2104 to 2107 | Development | Used by the encoder-layer test of semantic slots |
| 2108 to 2110 | Development | Used by the image tests with rebuilt states |
| 2111 to 2115 | Development | Used by image tests of slots, selectors and encoder choices |
| 2116 to 2119 | Development | Reserved for semantic slots |
| 2120 to 2122 | Development | Used by the three-arm test of named kinds and neutral insertion |
| 2123 to 2124 | Development | Reserved for the test of prompts with many marked phrases |
| 2125 to 2199 | Development | Reserved for later runs |
| 2200 to 2203 | Development | Used by the checks of the ComfyUI node, its anchored seeds, inserted names and the patterns at 2048x2048 |
| 3000 to 3127 | Held-out | Reserved for one frozen candidate |
| 3301 to 3302 | Development | Used by non-square images at high resolution |
| 4105 to 5007, with gaps | Development | Used by image tests of candidate checks. The registry lists the exact seeds |
| 5501 to 5502 | Development | Used by images at 4096x4096 |

- A seed outside the table is not free. Register it first.
- Arms of one experiment share seeds on purpose, so that they can be compared as pairs. A development run may also pair with the seeds of an earlier experiment, and names it in `paired_with`.
- A confirmatory or held-out result needs seeds whose images nobody has seen. After the run, the state changes to `used`. A committed plan may name reserved seeds of its own experiment. Committed results may name only seeds with the state `used` or `claimed`.
- An arm that is selected because of its result on some seeds is confirmed on other seeds. Do not pool both sets for the confirmatory test.
- New seeds alone do not make a test independent. Prompts, concepts, thresholds and the choice of site were developed on the older seeds, and a result with the same plants says nothing about other plants.
- The registry holds the seeds that committed files name. A run that was never committed is not visible to it.
- Seeds of added states and random directions are a separate namespace. Record them beside the image seed.
- A seed for random draws of an analysis, a training or a language model gets the field name `draw_seed`. The check reads every field `seed`, `diffusion_seed` or `diff_seed` as an image seed. The registry lists the older files that used `seed` for draws, each with its exact value. Every other value in these files is still checked.

## Acceptance of a mechanism

Observational results show that a gap exists. They do not select a mechanism. The choice of a mechanism for use needs an intervention that raises coverage under this protocol. When a module may be trained is set by the [gates for learned modules](research-contracts.md#gates-for-learned-modules): a small feasibility test comes before such a result, and larger training comes after it.

Conditions 1 and 2 use judge verdicts only when their support is sufficient. For wide generic scenes they use the blind labels.

A mechanism is accepted on a hierarchy only when all conditions hold:

1. The interval for the difference in `effective_concepts` against the unchanged model lies above zero.
2. `identified_share` does not fall by more than 0.05.
3. Every constraint has a satisfaction rate at most 0.05 below the unchanged model, at the lower end of its interval.
4. Hybrids and severe artifacts (2 or 3) rise by at most 0.05 each, at the upper end of the interval.
5. Explicit prompts still give their named concept at the same rate, within 0.05.

It is rejected when condition 1 fails at the planned sample size, or when any other condition is clearly violated. An interval that includes both outcomes is inconclusive. Compare the accepted mechanism with the expanded-prompt baseline and with the strongest known diversity baseline at equal image counts.

## Domain shift

Error on real photos does not transfer automatically to generated images. Before the first coverage claim:

1. Judge the explicit-prompt images. Their confusion matrix combines rendering and judge errors, so it gives a lower bound on judge accuracy.
2. A person labels a random sample of at least 100 generated images without seeing the prompt, stratified by verdict.
3. If the judge's error in that sample lies outside the interval from real photos, calibrate on the generated sample and use that matrix.
