# Why Turbo repeats one plant scene

Evidence class: exploratory analysis of existing images. The questions came from looking at these images, and no rule was fixed beforehand. One category, small samples, scaled FP8 text encoder.

Generic Turbo images for `tropical plants` repeat an assemblage: a tall banana-like plant behind, Monstera or red foliage in front, dark forest or a pale wall. This report asks what kind of regularity that is.

**Short answer.** The assemblage behaves like a default scene of the category: a second wording, `plants of the tropics`, gives the same scene. It consists of one nearly constant anchor plant and companions that vary without detectable dependence on each other. The category is not an exception, because other plant prompts repeat their own scenes just as closely. The default competes with other words and is not a hard lock.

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
| The noise seed sets the scene | Images with the same seed share the scene across prompts, and seeds differ | Not the main cause. The anchor is in 40 of 40 seeds of `tropical plants`. The seed sets the background in part, and its effect is small once a plant is named |
| The category words have a special, learned prototype | The generic prompt varies less than other prompts | Default scene shared by two wordings: supported. More uniform than other prompts: not supported |
| Turbo has a narrow output for every prompt | Specific prompts and other wordings repeat their own scene just as closely | Supported for the 13 plant prompts with at least 4 seeds. `a natural landform` varies more |
| Plants form a joint distribution | Companions depend on each other or on the setting | No dependence found, but only strong dependence was detectable |
| One fixed anchor, independent companions | The anchor is constant, the companions vary independently | Fits all generic Turbo images |

These explanations can overlap. A narrow output for every prompt includes a prototype for each prompt. The finding is that the category has a default scene, and that this is not special to the category.

## Images and measure

- 364 different images: [pilot](krea2-pilot.md), [gap check](krea2-gap-check.md), the name-and-suffix and category swap screens, and the second category run. 40 of them are generic Turbo images with seeds 0 to 39.
- **Scene distance:** mean Euclidean distance between SigLIP 2 patch features at equal positions on a 9×9 grid. Lower means more alike in content and position. Two images of different bare names have a distance of 24.8 on average.
- The distance measures repetition and says nothing about coverage. It is not calibrated against human judgment. A single object on a plain wall also lowers it, so compare prompts with similar scenes.
- The *anchor* is the tall banana-like plant. It counts when the labels leave it undecided between its lookalikes, and also when they identify it as banana, bird of paradise, traveller's palm or Heliconia.
- Plants come from the first blind labels, and for the second category run from the levels confirmed and probable. No person has checked all of them. The pilot and gap-check labels were made in separate sessions, so compare the anchor counts of these two sets with care.

## Findings

### 1. Every plant prompt repeats its own scene on Turbo

| Images of one prompt | Distance between seeds | n |
|---|---|---|
| `tropical plants`, Turbo | 17.6 ± 0.2 | 40 |
| `plants of the tropics`, Turbo | 18.8 ± 0.4 | 24 |
| `lush tropical vegetation`, Turbo | 17.7 ± 1.2 | 4 |
| Six bare plant names, Turbo | 15.9 to 18.0 | 4 each |
| `tropical plants, an Alocasia plant` / `tropical plants, a bird of paradise plant`, Turbo | 16.9 ± 0.3 / 14.6 ± 0.5 | 10 each |
| `an Alocasia plant,` / `a traveller's palm,` before `tropical plants`, Turbo | 15.9 ± 0.3 / 13.2 ± 0.4 | 8 each |
| `tropical plants`, Raw for the first step, then Turbo | 17.6 ± 0.5 | 8 |
| `tropical plants`, Raw | 19.4 ± 0.3 | 8 |
| `tropical plants`, Raw without guidance | 23.4 ± 0.7 | 8 |

- The errors are jackknife errors over seeds.
- Part of the value for Raw without guidance is lower fidelity to the prompt.
- `lush tropical vegetation` gives another repeated scene, a valley with palms. The assemblage therefore does not cover every wording about tropical plants. Only 4 seeds support this.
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

The seed keeps the layout while the prompt keeps the same scene. With a name, a smaller seed effect remains. It includes the background: in the gap check, 5 of 21 named images with seed 16 have a bright wall or sky, and 1 of 21 with seed 17. The named images of the gap check use only these two seeds, so they are 42 images but only 2 samples of noise. The banana-like plant is in all 80 images whose generic token states were changed, including the 16 with added name tokens.

## What stays open

- **Turbo or both models?** Raw shows the banana-like plant in 2 of 8 generic images against 8 of 8 for Turbo at equal seeds. The anchor is thus much stronger in Turbo. Whether distillation amplified a preference that Raw already has cannot be decided from 8 images.
- **Learned from data?** No training data was examined. "Learned prototype" stays an interpretation.
- **Does context change the plants?** The later [setting test](krea2-scene-settings.md) is undecided by its fixed rule. It shows that the anchor plant stays in 31 of 32 images when beach, living room, farm or greenhouse replace the scene. The anchor is therefore tied to the category words and not to the default scene.

### 5. A second wording keeps the scene and changes the companions

The rules for this check were fixed before the image key was known. `r` is the distance between the two wordings at different seeds, minus the mean of their two spreads, divided by 3.7. The divisor is the distance between images that name different plants (21.3) minus the spread of `tropical plants` (17.6). Below 0.25 means the same scene, above 0.5 another scene. The limits are conventions.

**Result: the same scene, r = 0.18.** 24 images per wording, seeds 16 to 39:

| | `tropical plants` | `plants of the tropics` |
|---|---|---|
| Anchor | 24 | 22 |
| Monstera, confirmed | 14 | 3 (Fisher p = 0.002) |
| Ti plant, confirmed or probable | 7 | 14 (p = 0.08) |

- The anchor and the arrangement survive the new wording, and the mix of companions shifts. This again separates the anchor from the companions.
- At the same seed, the two wordings are closer (16.6) than two seeds of one wording (17.6 and 18.8). All 4 images with a bright background for the second wording also have one for the first. The seed therefore sets the layout and background within the default scene, and the text sets the scene.
- Anchor and ti plant occur together in 14 images, against 12.8 expected (p = 0.16). Again no dependence is shown.

### 6. Landforms: repetition only in a relative sense

`q` is the spread of the generic prompt divided by the distance between images that name different concepts. At most 0.88 was fixed to mean "as strongly as plants", at least 0.95 "no".

**Result: q = 0.84 for landforms and 0.83 for plants, so the rule says as strongly.** Read this with care. The spread of `a natural landform` is 22.7 ± 0.4, much wider than for any plant prompt, and several images change to an illustrated style. `q` is low because images of named landforms differ even more. By eye, the images share a motif of grassy, rocky ground with water, but not one arrangement. A narrow scene is therefore not a general property of every Turbo prompt.

## Consequences

- Score three things separately for every mechanism: added plants, the anchor plant, and the scene distance between seeds. A mechanism can improve one and leave the others.
- Report the raw scene distance and the normalized `q` together. For landforms they lead to different readings. Neither is a target to optimize in place of concept coverage.
- These results are observational. They select no mechanism and justify no adapter training.
- Less repetition is no evidence for more plants. Raw varies more and does not show more listed plants in the pilot.
- A mechanism that only removes this default scene may expose the next narrow one, because Turbo repeats a scene for each plant prompt.
- Rewording changes the companions and not the scene. A larger set of plants and a different scene may need different changes.

## Reproduction

`results/krea2-scene-repetition/` holds the image index with labels and hashes, the distance matrix and the analysis.

```
python -m semantic_expansion.scene_repetition results/krea2-scene-repetition
```

This recomputes every number from the matrix. `--images <folder> --checkpoint <SigLIP 2 file>` measures the matrix again from the images, which are not in the repository.
