# Identity judge on Krea 2 pilot images

Evidence class: empirical result, small sample. The question is whether the judge calibrated on real photos can score generated images.

## Method

- **Images:** 106 images of the Krea 2 pilot runs `pilot.turbo-native` (76), `mini.raw-native` (14), `generic-only.raw-then-turbo` (8) and `generic-only.raw-g0` (8). They were generated at 1024×1024 and judged from 768 px JPEG copies.
- **Reference labels:** a vision model labeled all images before any judge score existed. The images were shuffled, without prompt, model or file name. Each image has clear and possible listed plants. No person has checked the labels.
- **Judge:** `siglip2-so400m14-384`, version 1, with the whole image and four crops.
- **Mapping:** the pilot prompts use species names. They were mapped to the listed genera, so species errors are not counted here.
- **Data:** `results/krea2-pilot-judge/`.

## Agreement with the blind labels

"False" counts named plants that are neither clear nor possible in the image.

| Images | Clear labels | Found by the judge | False |
|---|---|---|---|
| Prompt names one plant (54) | 59 | 53 | 0 |
| Prompt lists three plants (8) | 24 | 16 | 0 |
| Generic prompts (44) | 24 | 3 | 2 |

- **Named plants are accessible.** The judge found the named genus in 47 of 48 Turbo images and in 6 of 6 Raw images. The blind labels found it in all 54.
- **Generic scenes are nearly invisible to the judge.** It named nothing in all 16 Turbo images for `tropical plants`, although the blind labels show Monstera in 6 of them. Coverage estimates from these verdicts have no support.
- **Smaller crops do not repair this.** Nine crops of 40% size also found 3 of 24 clear plants in generic scenes. They raised the result for listed plants from 16 to 20 of 24. A lower threshold finds more, but adds false names, mostly Philodendron and Calathea.
- **Raw scores of one plant still carry information.** In generic images the highest Monstera score separates the 11 images with clear Monstera from the 29 without it completely (area under the curve 1.00). For ti plant the area is 0.86 (6 against 35 images).

## Score change when the plant is named

Turbo, 8 name-prompted images per plant against the generic image with the same seed. The pairs use only 4 different seeds.

| Plant | Name scores higher | Difference | Highest generic score | Lowest named score |
|---|---|---|---|---|
| Alocasia | 8 of 8 | 3.0 to 7.1 | −1.0 | 0.3 |
| Traveller's palm | 8 of 8 | 5.7 to 8.2 | 0.1 | 5.4 |
| Monstera | 8 of 8 | 3.0 to 6.4 | 1.5 | 2.4 |
| Bird of paradise | 7 of 8 | 0.0 to 5.7 | 2.2 | 2.2 |

The bird of paradise score is also raised by the large banana-like plant in the generic scenes.

## Generic prompt by model, blind labels

`tropical plants`, seeds 0 to 7 for every arm.

| Arm | Banana-like plant visible | Clear listed plants, images |
|---|---|---|
| Turbo | 8 | Monstera 4, ti plant 2, croton 1 |
| Raw for the first step, then Turbo | 7 | Monstera 5, ti plant 3 |
| Raw | 2 | Philodendron 1, fan palm 1 |
| Raw without guidance | 2 | none |

- Turbo shows the banana-like plant more often than Raw (8 against 2 of 8, two-sided Fisher p = 0.007).
- The plant could be banana, a large bird of paradise without flowers, or Heliconia. The visible cues do not decide this, so it counts as possible and not as clear. The judge's ambiguous verdicts name the same three.
- Alocasia, Anthurium and traveller's palm are clear in none of the 16 Turbo images for `tropical plants`, and the bird of paradise flower does not appear. With 16 images, a true rate of up to 17% remains possible (one-sided 95% bound).
- Raw varies more, but shows fewer clear listed plants in this sample. Eight images are too few to rank the models by coverage.

## Consequences

- Use the judge to verify explicit prompts and to compare the raw score of one plant between equal seeds.
- Do not use its verdicts to measure coverage of generic scenes. Use blind labels until another judge passes the same test.
- A replacement judge must find clearly more than 3 of the 24 clear plants in these generic images without more false names, and then pass on images that did not help to choose it.
