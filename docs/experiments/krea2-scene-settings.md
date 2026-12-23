# Does the setting gate the plants?

Status: designed, not run.

Turbo repeats [one plant assemblage](../results/krea2-scene-repetition.md) for `tropical plants`. This test asks whether its missing plants are tied to the missing settings. If a new setting brings out plants that no word names, plants and settings form a joint distribution, and more varied scenes would also widen coverage. If the plants stay the same, scene variety and plant coverage need separate mechanisms.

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

The anchor is the tall banana-like plant. An image shows it when `banana_like_plant` is set, or when banana, bird of paradise, traveller's palm or Heliconia is confirmed or probable. A confirmed plant can therefore count both as a missing plant and as the anchor. The labeler does not know the arm, but knows the hypothesis of a repeated assemblage.

Blind labels follow [visual-labeling.md](../visual-labeling.md). Only confirmed plants decide, and confirmed plus probable is reported beside them. The *missing plants* are the 17 that are confirmed in both named images and in no generic image of the gap check: all non-withheld plants except Monstera, bird of paradise, Philodendron and coconut palm.

| Result over the 32 setting images | Condition | Consequence |
|---|---|---|
| Setting gates plants | At least 4 missing plants, from at least 2 settings, and at most 1 in the control | A joint distribution exists. Methods that vary the scene early can also widen coverage and move up in priority |
| Plant set is fixed | At most 1 missing plant, and the banana-like plant in at least 24 of 32 | The category words carry the plants whatever the scene. Scene-diversity methods are not a route to coverage |
| Only the scene moves | At most 1 missing plant, and the banana-like plant in fewer than 24 of 32 | The anchor depends on the scene, the coverage does not. Removing the anchor is not enough |
| Undecided | Everything else | Report the counts. Add seeds only for the setting that is close to a limit |

- Report coconut palm separately. It is only probable by name, and a beach is its usual place.
- Report the scene distance within each prompt. It shows whether each setting is again one repeated scene.
- Report images in which the plants are too small to label. A setting can move the camera away, and missing labels are then no evidence for missing plants.

## Limits

- The setting is given in words. A success shows that a different scene brings other plants. It does not show that an internal change of the scene does the same.
- Setting words can also raise plants directly, without a scene in between. This design cannot separate the two.
- Eight images per setting show only frequent plants. A plant with zero in 8 can still have a rate of up to 31% (one-sided 95% bound).
