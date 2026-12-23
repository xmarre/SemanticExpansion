# Why Turbo repeats one plant scene

Evidence class: exploratory analysis of existing images. The questions came from looking at these images, and no rule was fixed beforehand. One category, small samples, scaled FP8 text encoder.

Generic Turbo images for `tropical plants` repeat an assemblage: a tall banana-like plant behind, Monstera or red foliage in front, dark forest or a pale wall. This report asks what kind of regularity that is.

**Short answer.** The images fit one fixed anchor plant plus companions that vary about independently. They show no sign of a joint distribution in which plants depend on each other. The repetition is not special to the category words: Turbo draws a narrow scene for every prompt tested. The assemblage is a default that other words displace, not a hard lock.

## Terms

| Term | Definition | Measured by |
|---|---|---|
| Accessibility | The plant appears when the prompt names it | Blind labels, named prompts |
| Default rate | The plant appears under the generic prompt | Blind labels, generic prompts |
| Co-occurrence | Two plants, or a plant and a setting, appear together more or less often than their separate rates predict | Joint count against the product of the rates |
| Assemblage lock-in | The default plants and layout stay although the prompt asks for something else | Default scene in images with a name or another setting |

A plant can be accessible and still have a default rate near zero. A constant scene can exist without any co-occurrence effect, because a plant that is in every image cannot depend on another one.

## Rival explanations

| Explanation | Prediction | Finding |
|---|---|---|
| The noise seed sets the scene | Images with the same seed share the scene across prompts, and seeds differ | Not the main cause. The anchor is in 40 of 40 seeds. The seed sets the background in part, and its effect is small once a plant is named |
| The category words have a special, learned prototype | The generic prompt varies less than other prompts | Not supported. It is no more uniform than the others |
| Turbo has a narrow output for every prompt | Specific prompts and other wordings repeat their own scene just as closely | Supported for all 12 prompts with at least 4 seeds |
| Plants form a joint distribution | Companions depend on each other or on the setting | No dependence found, but only strong dependence was detectable |
| One fixed anchor, independent companions | The anchor is constant, the companions vary independently | Fits all generic Turbo images |

These explanations can overlap. A narrow output for every prompt includes a prototype for each prompt. The finding is that the category prompt is not an exception.

## Images and measure

- 284 different images from three runs: [pilot](krea2-pilot.md), [gap check](krea2-gap-check.md), and the name-and-suffix and category swap screens. 40 of them are generic Turbo images with seeds 0 to 39.
- **Scene distance:** mean Euclidean distance between SigLIP 2 patch features at equal positions on a 9×9 grid. Lower means more alike in content and position. Two images of different bare names have a distance of 24.8 on average.
- The distance measures repetition and says nothing about coverage. It is not calibrated against human judgment. A single object on a plain wall also lowers it, so compare prompts with similar scenes.
- Plants come from the first blind labels. No person has checked all of them. The pilot and gap-check labels were made in separate sessions, so compare the anchor counts of these two sets with care.

## Findings

### 1. Every Turbo prompt repeats its own scene

| Images of one prompt | Distance between seeds | n |
|---|---|---|
| `tropical plants`, Turbo | 17.6 ± 0.2 | 40 |
| `lush tropical vegetation`, Turbo | 17.7 ± 1.2 | 4 |
| Six bare plant names, Turbo | 15.9 to 18.0 | 4 each |
| `tropical plants, an Alocasia plant` / `tropical plants, a bird of paradise plant`, Turbo | 16.9 ± 0.3 / 14.6 ± 0.5 | 10 each |
| `an Alocasia plant,` / `a traveller's palm,` before `tropical plants`, Turbo | 15.9 ± 0.3 / 13.2 ± 0.4 | 8 each |
| `tropical plants`, Raw for the first step, then Turbo | 17.6 ± 0.5 | 8 |
| `tropical plants`, Raw | 19.4 ± 0.3 | 8 |
| `tropical plants`, Raw without guidance | 23.4 ± 0.7 | 8 |

- The errors are jackknife errors over seeds.
- Part of the value for Raw without guidance is lower fidelity to the prompt.
- `lush tropical vegetation` gives another repeated scene, a valley with palms. The assemblage therefore belongs to the wording and not to tropical vegetation in general. Only 4 seeds support this.
- Raw named prompts have one image each, so it is unknown whether Raw also repeats a scene for each name.

### 2. The companions look independent

40 generic Turbo images:

| Pair | Both | Expected if independent | Fisher p |
|---|---|---|---|
| Monstera (20) and red foliage (13) | 5 | 6.5 | 0.50 |
| Monstera (20) and bright wall or sky (12) | 5 | 6.0 | 0.73 |
| Red foliage (13) and bright wall or sky (12) | 5 | 3.9 | 0.48 |
| Banana-like plant (40) and any other plant | not testable | | |

- Red foliage is ti plant or croton. Other limits for "bright" give the same reading.
- For Monstera and red foliage, only 3 or fewer or 10 or more joint images would give p below 0.05. Weak dependence stays possible.
- The images change between wall and forest without a visible change of the plants. This suggests that the setting does not choose the plants, but the two settings are close to each other.

### 3. A name displaces the default scene in part

Distance to the generic Turbo scene, always to other seeds. Six species names:

| Prompt form | Distance to the generic scene |
|---|---|
| Name alone | 24.0 |
| Name, then category | 21.5 |
| Category, then name | 20.7 |
| Category alone | 17.6 |

- With the category first, all six names lie closer to the generic scene than the name alone does. On average the category covers about half of the distance.
- In the gap check, the banana-like plant is in 24 of 34 images that name a plant with clearly different leaves. It is absent from at least one image of Anthurium, bird's nest fern, bromeliad, cacao, fan palm, hibiscus and lantana.
  These images use two seeds: 13 of 17 with seed 16 and 11 of 17 with seed 17.
- For Alocasia at equal seeds, the plant is in 7 of 8 images with the category first and in 1 of 8 with the name first (6 against 0 changed pairs, p = 0.03). This is one plant, and the two prompts also differ in a line break.
- The default scene is therefore a weight that competes with the name. It is not a fixed background.

### 4. The seed changes details, not the assemblage

Distance to the generic image with the same seed and with other seeds, 8 seeds:

| Prompt or change | Same seed | Other seeds |
|---|---|---|
| Random change of the category tokens, two sets | 12.4 and 10.5 | 17.7 and 17.5 |
| Suffix tokens from a named prompt, two plants | 14.1 and 13.9 | 17.9 and 17.7 |
| `tropical plants, an Alocasia plant` | 19.6 | 20.4 |
| Name before the category, Alocasia | 21.2 | 21.4 |
| Name before the category, traveller's palm | 20.4 | 20.4 |

The seed keeps the layout while the text states stay almost the same. With a name, a smaller seed effect remains. It includes the background: in the gap check, 5 of 21 named images with seed 16 have a bright wall or sky, and 1 of 21 with seed 17. The named images of the gap check use only these two seeds, so they are 42 images but only 2 samples of noise. The banana-like plant is in all 80 images whose generic token states were changed, including the 16 with added name tokens.

## What stays open

- **Turbo or both models?** Raw shows the banana-like plant in 2 of 8 generic images against 8 of 8 for Turbo at equal seeds. The anchor is thus much stronger in Turbo. Whether distillation amplified a preference that Raw already has cannot be decided from 8 images.
- **Learned from data?** No training data was examined. "Learned prototype" stays an interpretation.
- **Does the setting gate the plants?** The existing images vary the setting too little. The [setting test](../experiments/krea2-scene-settings.md) asks this directly.

## Check on a second wording and a second category

The [second category run](../experiments/krea2-baseline.md#second-category-and-second-wording) also gives 24 images for `plants of the tropics` and 56 landform images. These rules were fixed before the image key was known.

| Question | Value | Reading |
|---|---|---|
| Does the other wording repeat the same scene? | `r` = (distance between the two wordings at different seeds − mean of their two spreads) / 3.7 | Below 0.25: same scene. Above 0.5: another scene. Between: undecided |
| Does Turbo repeat a scene for landforms as strongly as for plants? | `q` = spread of `a natural landform` / distance between images that name different landforms at different seeds | At most 0.88: as strongly as plants (0.83). At least 0.95: no. Between: undecided |

The value 3.7 is the distance between images that name different plants at different seeds (21.3) minus the spread of `tropical plants` (17.6). The limits are conventions.

## Consequences

- Score three things separately for every mechanism: added plants, the anchor plant, and the scene distance between seeds. A mechanism can improve one and leave the others.
- Less repetition is no evidence for more plants. Raw varies more and does not show more listed plants in the pilot.
- A mechanism that only removes the category prototype may expose the next narrow scene, because Turbo repeats a scene for each prompt.

## Reproduction

`results/krea2-scene-repetition/` holds the image index with labels and hashes, the distance matrix and the analysis.

```
python -m semantic_expansion.scene_repetition results/krea2-scene-repetition
```

This recomputes every number from the matrix. `--images <folder> --checkpoint <SigLIP 2 file>` measures the matrix again from the images, which are not in the repository.
