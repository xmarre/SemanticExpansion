# Does prompt context change plant coverage?

Status: done. The result is [undecided](../results/krea2-scene-settings.md).

Turbo repeats [one plant assemblage](../results/krea2-scene-repetition.md) for `tropical plants`. This test asks whether words for a setting bring out plants that no word names. A positive result shows that prompt context changes coverage. It does not show that the visual scene causes the change, because the setting words can raise particular plants directly.

## Design

The `scene-settings` profile makes 40 Turbo images: 5 prompts with seeds 16 to 23. The [gap check](../results/krea2-gap-check.md) supplies the images without a phrase at the same seeds.

| Prompt | Purpose |
|---|---|
| `tropical plants in a greenhouse` | Setting |
| `tropical plants on a beach` | Setting |
| `tropical plants in a living room` | Setting |
| `tropical plants on a farm` | Setting |
| `tropical plants in a photograph` | Control: added words without a setting |

```
python -m semantic_expansion.baseline run --label scene-settings --designs tropical-plants=scene-settings --arms turbo-native ...
```

Expected time: about 4 minutes for images at 6.1 s each, plus about 3 minutes for loading.

## Rules, fixed before generation

The anchor is the tall banana-like plant. For the rules, an image shows it when `banana_like_plant` is set, or when banana is confirmed or probable. A confirmed banana can therefore count both as a missing plant and as the anchor. The labeler does not know the arm, but knows the hypothesis of a repeated assemblage.

Blind labels follow [visual-labeling.md](../visual-labeling.md). Only confirmed plants decide, and confirmed plus probable is reported beside them. The *missing plants* are the 17 that are confirmed in both named images and in no generic image of the gap check: all non-withheld plants except Monstera, bird of paradise, Philodendron and coconut palm.

| Result over the 32 setting images | Condition | Consequence |
|---|---|---|
| Context changes coverage | At least 4 missing plants, from at least 2 settings, and at most 1 in the control | Prompt context changes coverage. The path stays open, see [the follow-up](#follow-up-after-a-positive-result) |
| Plant set is fixed | At most 1 missing plant, and the banana-like plant in at least 24 of 32 | These four contexts do not widen coverage, and the anchor survives them. This gives no support for scene variety as a route to coverage |
| Only the scene moves | At most 1 missing plant, and the banana-like plant in fewer than 24 of 32 | The anchor depends on the scene, the coverage does not. Removing the anchor is not enough |
| Undecided | Everything else | Report the counts. Add seeds only for the setting that is close to a limit |

- Report coconut palm separately. It is only probable by name, and a beach is its usual place.
- Report the raw scene distance within each prompt, and beside it the distance divided by that between different settings. The two can lead to different readings. Neither replaces the plant counts. It shows whether each setting is again one repeated scene.
- Report images in which the plants are too small to label. A setting can move the camera away, and missing labels are then no evidence for missing plants.

### Amendments before any label existed

The conditions in the table are those of the first version. These points were changed or added later, and none of them depends on an image of this run:

- The anchor definition was made explicit before generation. While images were being generated, a wider definition was considered, which also counts identified bird of paradise, traveller's palm and Heliconia. It is reported beside the rule as a sensitivity result and does not decide.
- The consequences were narrowed from claims about the scene to claims about prompt context.
- The analysis code and the SHA-256 of the image key were committed before the labels: `624b14466890e1c2bf011f982aaacfdfcdc2d22b1c5fd10d2cf0485b7959f9b7`.

## Follow-up after a positive result

A setting can act on two paths: its words raise certain plants directly, or the scene that they create does. This design separates the paths. It is run only if context changes coverage, and only for the settings and plants that appeared.

| Arm | Early steps | Later steps | Question |
|---|---|---|---|
| Scene without context words | Prompt of the setting alone, such as `a greenhouse` | `tropical plants` | Is a scene enough, when no prompt joins the setting and the plants? |
| Context without setting tokens | `tropical plants`, with the category states taken from `a greenhouse,` on the line before | The same | Are category states that have read the setting enough? |
| Scene control | Prompt of an unrelated scene | `tropical plants` | Does any change of the early steps have this effect? |
| References | `tropical plants` and `tropical plants in a greenhouse`, unchanged | The same | Baseline and positive control |

- The scene arm is informative only if the setting is visible in its final images. The context arm is informative as a direct path only if the setting is not visible.
- A result for the scene arm alone supports mediation by the scene. A result for the context arm alone supports direct priming. If both work, both paths exist. If neither works, the setting tokens themselves are needed, and the paths stay unresolved.
- The hand-over step is fixed on seeds that are not used for the result.

## Limits

- Setting words can raise plants directly, without a scene in between. This design cannot separate that from an effect of the scene.
- A negative result covers these four contexts and not every context.
- Eight images per setting show only frequent plants. A plant with zero in 8 can still have a rate of up to 31% (one-sided 95% bound).
