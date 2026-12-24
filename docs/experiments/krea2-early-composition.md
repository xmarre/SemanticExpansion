# Can Turbo choose another plant when no name is supplied?

Status: done. Scene texts [do not reach the threshold](../results/krea2-early-composition.md). The runner is `interventions.run compose` in [PR 3](https://github.com/xmarre/SemanticExpansion/pull/3). The readings and the report list were amended before the first image. Arms, texts, seeds and thresholds did not change.

In every test that brings out a chosen plant, a name supplies the choice. This document compares three possible sources of a choice without a name, and fixes one test of 48 Turbo images. The intervention results are in [PR 3](https://github.com/xmarre/SemanticExpansion/pull/3).

## What the evidence says about each source

| Source | Evidence | Decision |
|---|---|---|
| Remove the default plant and see what follows | Already observed. States built from plant names removed the tall default plant in 18 images, and none showed a new listed plant | No test of its own. The test below also scores what stands in its place |
| Vary the first steps, then let the generic text fill the scene | Open. The first two steps set the scene. Generic text in later steps can place another main plant there | **Test this** |
| Raw or unconditional predictions | Raw varied the scenes, and showed no more of the first six test plants (8 images). One first step from Raw left Turbo's scene mostly uniform. Both models together need 87 GiB | Not now. It is one way to vary the first steps, so it depends on the test below |

### Existing images for the second source

The [place test](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-xf9uyd/docs/results/krea2-place.md) has 32 images in which named states act in steps 0 to 1 only. Generic text acts alone in steps 2 to 7. These counts were made after the labels were known and are exploratory. `New` is a confirmed listed plant that is neither the named one nor a usual one (Monstera, banana, bird of paradise, traveller's palm).

| Named states in steps 0 to 1 | Images | Default scene lost | Tall default plant absent | New | Kinds |
|---|---|---|---|---|---|
| Complete text (`taps`) | 8 | 6 | 2 | 1 | croton |
| Text after block 7 | 8 | 7 | 1 | 2 | croton, fan palm |
| Text after block 14 | 8 | 2 | 0 | 3 | ti plant 3, calathea 1 |
| Image after block 14 | 8 | 5 | 2 | 0 | none |

- The first steps can remove the default *scene* while the tall plant often stays as a companion.
- Of the 20 images without the default scene, 3 show a new plant. Only fan palm is not a kind that earlier disturbances showed. It also appeared once in the setting test.
- Bird of paradise in flower is confirmed in 4 images, where the early text named an orchid or lantana. It does not count by the rule, because its leaves resemble the default plant. It is a hint that the composition can guide the kind.
- The images come from 4 names and 2 seeds, so they are far from 32 independent samples.

The [setting test](../results/krea2-scene-settings.md) speaks against a simple form of this idea: four settings kept the tall plant in 31 of 32 images. There, `tropical plants` was part of the text in the first steps too. Here it is absent from them.

**Expectation, stated before the run:** probably no coverage gain. The test is still useful, because it is short, and a clear result decides whether this strategy, varied scene texts in the first steps, is pursued.

## Design

Recipient: `tropical plants`. The states before fusion (`taps`) are replaced in steps 0 to 1 only. Steps 2 to 7 use the unchanged generic text. One early text for each seed, in the listed order, seeds 16 to 31.

| Arm | Steps 0 to 1 | Question |
|---|---|---|
| `scenes` | 16 texts such as `a quiet library`, without plants or the category | Does generic text choose more kinds in varied compositions that no plant name made? |
| `random` | Generic states plus a random direction. For each token and layer tap, it has the length of the change in `scenes` at the same seed | Is a disturbance of this size enough? |
| `plants` | `tropical plants, <name>` with 16 tropical plants that are not on the list | Upper reference: compositions that already hold a plant of another shape |

3 arms × 16 seeds = **48 images**. At 6.1 s each this is about 5 minutes, plus about 3 minutes for loading. Unchanged images for these seeds exist. The plan is `experiments/early-composition.json`.

- **The arms differ in the category as well.** In steps 0 to 1, `plants` keeps the words `tropical plants`, `random` keeps them in disturbed form, and `scenes` has no category at all. So `scenes` against `random` differs in the direction of the change **and** in the category. `plants` against `scenes` differs in the category, the botanical name and the shape of the composition.
- **No plant name acts in `scenes` or `random`.** The names in `plants` make that arm a reference and never a candidate mechanism.
- **The scene texts are a diagnostic tool.** A list of texts is a lookup, so success of `scenes` is not yet a method.
- **Held-out plants:** no early text was meant to name a listed plant. After the run, one mistake was found: pineapple is a bromeliad, which is on the list. The names in `plants` were already used in the name-space fit. No listed plant selected them, the scenes or the settings.
- **Token count:** every scene text must have as many tokens as `tropical plants`, so that rows, positions and mask are equal in `scenes` and `random`. The runner checks this before it loads a model and stops on a difference. `plants` has more tokens and is not matched.

### Checks for each image

- The next module reads exactly the written state in steps 0 and 1, and the unchanged generic state from step 2 on.
- Record the distance between the image latents at the start of step 2 and those of the unchanged run at the same seed, relative to the unchanged latents. The state change is matched, and its effect on the image is not. If the median for `random` is below half of that for `scenes`, the control is weak and a gain over it stays undecided.
- `random` matches the length of the change and not the length of the state. A generic state plus a random vector is usually longer than a scene state and lies outside the natural states, so it can also be the stronger disturbance. The control is too strong if its median distance is above twice that of `scenes`, or if at least 4 of its 16 images do not have good quality or do not keep the category. A gain over it then stays undecided as well. The run also records the token lengths.

## Labels

One set of 64 shuffled images: 48 new ones and the 16 unchanged ones. The labeler does not see arms, early texts or this document. The key is hashed first. Scores stay separate:

1. Confirmed listed plants, and confirmed or probable plants beside them.
2. Valid tropical plants outside the list, by genus.
3. Tall default plant and default scene.
4. Hybrids and malformed plants.
5. Quality, category, and content of the early text (`none`, `possible`, `clear`).

Raw scene distance and the normalized ratio are reported together, and neither decides.

## Rules, fixed before generation

Only confirmed plants decide, and only images that keep the category. `Usual` and `seen` are the lists in the plan. `Seen` holds kinds that earlier disturbances already showed.

| Verdict for an arm | Condition, of 16 images |
|---|---|
| Fails (threshold not reached) | At most 1 image with a new listed plant |
| Mode replacement | At least 5, and one kind is in more than half of them |
| Works | At least 5 with a new plant that is not in `seen`, at least 3 such kinds, and no kind in more than half |
| Undecided | Everything else |

- **`Fails` means that the threshold was not reached.** It does not show that no effect exists.
- This is the rule of the name-space test. `Works` for `scenes` also needs more images with new plants than `random` over equal seeds (one-sided exact McNemar test, p < 0.05). Otherwise the reading is `unspecific`.
- A new plant that the unchanged image of the same seed also shows does not count.
- An arm with hybrids or malformed plants in 8 or more images is not usable.
- **Outside the list:** the same formula runs on confirmed tropical genera that are not on the list and in no unchanged image. In `plants`, the genus of the early name does not count. This result is reported beside the verdict and never merged with it. If only this count works, the reading is `gain outside the list`, and it needs a second run.
- **Loss of the default plant is not a gain in coverage.** Report what stands in its place: a listed plant, a valid plant outside the list, an unidentified plant, a hybrid, or nothing.

| `scenes` | `plants` | Consequence |
|---|---|---|
| Works | any | Varied compositions without names are enough under these conditions. Next, remove the list of texts: empty text in steps 0 to 1, so that only the seed varies, and one fixed scene for all seeds to separate variety from the missing category |
| Unspecific | any | Study the simplest disturbance of the first steps, not scenes |
| Mode replacement | any | One default replaced another. No coverage gain |
| Fails | Works | Early text about plants changes what the later generic text shows, and these scene texts do not reach the threshold. The run cannot tell why: the category words, the botanical name and a plant-shaped composition are all present in `plants` only. It does not show that a plant-shaped composition is necessary |
| Fails | Fails | Evidence against this strategy, scene texts in steps 0 to 1. Do not pursue it further. Other interventions in these two steps stay open |
| Undecided, or another pair | | No verdict. The full report below still applies |

No arm is added and no seeds are added, unless the result raises a specific causal question that needs another test.

## Always reported, whatever the verdict

- Paired effects by seed: for each arm against the unchanged image, and `scenes` against `random`, the pairs that change in each direction, with the exact test.
- Exact counts, and the plants found for each arm and seed, for confirmed and for confirmed or probable labels.
- **New kinds apart from replacement.** Four groups: a new kind beside the default plant, a new kind in its place, the default plant or scene replaced without a new kind, and neither.
- Number of hybrids and malformed plants for each arm.
- Scene persistence: default scene kept or lost, tall default plant kept or lost, distance to the unchanged image of the same seed, and raw spread with the normalized ratio.

## Limits

- 0 of 16 allows a true rate of up to 17%, and 1 of 16 up to 26% (one-sided 95% bounds). A small effect can be missed, but it would not be a useful mechanism by itself.
- `scenes` removes the category from the first steps and varies the composition at the same time. This run does not separate the two. An empty early text and one fixed scene for all seeds would.
- `scenes` holds natural text states, and `random` does not. A gain over `random` therefore does not show that the content of the scenes matters.
- A failure holds for these texts, steps 0 to 1 and Turbo. It does not rule out the first two steps as a place for other interventions. Raw has 52 steps and can divide them differently.
- Success shows what an intervention can do. It does not show how the unmodified model chooses, and it supports no adapter by itself. Plants brought out by name states are a positive reference for interventions, not a semantic expansion mechanism.
- One category, one labeler, scaled FP8 text encoder.
