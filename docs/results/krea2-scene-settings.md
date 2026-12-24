# Does prompt context change plant coverage on Turbo?

Evidence class: empirical result for one category, one model and four settings. Rules, analysis code and the hash of the image key were committed before the labels existed ([protocol](../experiments/krea2-scene-settings.md)).

**Result: undecided by the fixed rule.** Three missing plants are confirmed, each in one of 32 setting images. The rule needs at least 4 for "context changes coverage" and at most 1 for "plant set is fixed". The tall banana-like plant stays in 31 of 32 setting images although the scene changes completely.

## Corrected reading

Added after an independent review. The verdict stays **undecided**. `analysis.json` holds the first outcome, `analysis_corrected.json` the corrected one.

The code used one fixed set of missing plants for both levels of labels. The set is now derived from the gap check at the level of each reading. For confirmed plants it is the same 17. When probable plants count everywhere, coconut palm joins, because it is probable by name, and calathea leaves, because it is probable in a generic image.

| Reading | First outcome | Corrected |
|---|---|---|
| Confirmed plants (decides) | undecided | undecided |
| With probable plants (sensitivity) | undecided | **context changes coverage** |

- The sensitivity result changes because calathea no longer counts in the control, which then has 1 missing plant and not 2. Coconut palm appears in no image and has no effect.
- **This is a weak hint and no result.** One label in the control decides it. Four of the five plants come from the greenhouse and the fifth, a banana, from the farm. The labels are not blind to the setting. It does not reopen the follow-up.

## Setup

- `tropical plants` with four setting phrases and one control phrase, seeds 16 to 23, 40 images, none failed.
- Krea 2 Turbo with native sampling settings, 1024×1024, BF16 transformer, scaled FP8 text encoder, batch size 4, code at `7547c57`. Median 6.1 s per image.
- Labels follow [visual-labeling.md](../visual-labeling.md). The labeler saw no prompts, but every image shows its setting, and the labeler knew which settings were planned and the hypothesis. The labels are therefore not blind to the condition.
- Records, labels, key and analysis: `results/krea2-scene-settings/`.

## Plants

| Context, 8 images each | Anchor | Missing plants confirmed | Only probable | Other confirmed |
|---|---|---|---|---|
| in a photograph (control) | 8 | none | Calathea, fan palm | Monstera 3, ti plant 1 |
| in a greenhouse | 8 | croton 1, fan palm 1 | tree fern, bromeliad | Monstera 3 |
| on a beach | 7 | none | none | Monstera 2 |
| in a living room | 8 | none | none | Monstera 2 |
| on a farm | 8 | banana 1 | none | none |

- The *anchor* is the tall banana-like plant. All three definitions of it lead to the same verdict: 30, 31 and 31 of 32.
- Counting probable plants as well gave "undecided" in the first analysis. See the corrected reading.
- Coconut palm is neither confirmed nor probable in any image, also on the beach. Palm fronds stay ambiguous there.
- Living-room images contain potted plants outside the list, for example fiddle-leaf-like plants. The context therefore changes the plants to some degree. The list does not count them.
- No image was marked as too small to label. The [identity judge](krea2-pilot-judge.md) names a plant in only 2 of 40 images. It misses most plants in wide scenes, so this is no evidence of absence.

## Scene

| Context | Spread between seeds | Spread / 23.5 | Distance to the scene without a phrase |
|---|---|---|---|
| no phrase | 17.9 ± 0.4 | 0.76 | 17.9 |
| in a photograph (control) | 16.8 ± 0.6 | 0.72 | 17.9 |
| in a greenhouse | 17.3 ± 0.7 | 0.74 | 19.1 |
| on a beach | 18.5 ± 1.1 | 0.79 | 21.7 |
| in a living room | 19.3 ± 1.0 | 0.82 | 24.2 |
| on a farm | 17.4 ± 0.3 | 0.74 | 21.6 |

The [scene distance](krea2-scene-repetition.md#images-and-measure) is the raw value, with the jackknife error over 8 seeds. The divisor 23.5 is the distance between images of different settings at different seeds. Neither value measures coverage.

- The control phrase leaves the scene unchanged. Beach, living room and farm move it clearly, and each setting repeats its own scene.

## Interpretation

- **The anchor goes with the category words and not with one scene.** Forest, wall, beach, living room and farm all keep it. This corrects the simpler reading of a single default scene: the anchor plant survives when setting, background and companions change.
- **A changed scene is not enough for coverage in these contexts.** Croton, fan palm and banana appear once each. The other 14 missing plants, among them orchid, bromeliad, hibiscus, papaya and cacao, are confirmed in no image. For one plant, zero of 32 still allows a rate of up to 9% (one-sided 95% bound).
- **Context effects are not excluded.** The rule did not reach "plant set is fixed", and the greenhouse is the most likely place for a small effect.
- The run gives no evidence about the path. It cannot separate setting words from the scene that they create.

## Consequences

- The follow-up that separates words from scene has no effect to explain, so it does not run.
- More greenhouse seeds could turn "undecided" into a verdict, but the best case is a small effect. An intervention on the category representation tells more.
- This run gives no support for scene variety as a route to coverage. A method can be tested for whether it displaces the anchor. That is a separate result from adding plants, because beach and living room change almost everything else and keep it.

## Reproduction

```
python -m semantic_expansion.setting_check results/krea2-scene-settings/blind_labels.jsonl results/krea2-scene-settings/blind_key.json --distances results/krea2-scene-settings/distances.npz --output results/krea2-scene-settings/analysis_corrected.json
```
