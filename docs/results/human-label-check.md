# Human check of 30 visual labels

Evidence class: empirical result for 30 hand-picked images and one person. The questions, the key and the reading rules were fixed before the first answer ([protocol](../human-label-check.md)). The reviewer saw no prompt, arm or existing label, but knew the project.

**Result.** No confirmed or absent label is contradicted. The reviewer sees the concept in 7 of the 12 images with an uncertain label, so "confirmed" is stricter than this person's reading. By the fixed rule, confirmed-plus-probable counts now stand beside confirmed counts as a main result. No gap verdict is reversed.

## Answers

| Existing label | Images | Yes | Unsure | No |
|---|---|---|---|---|
| Confirmed | 15 | 15 | 0 | 0 |
| Probable | 4 | 4 | 0 | 0 |
| Ambiguous | 8 | 3 | 3 | 2 |
| Absent | 3 | 0 | 0 | 3 |

- The five clear cases all agree, so the task was understood.
- **Probable:** coconut palm by name (6), Monstera (17) and ti plant (28) in generic scenes, butte (29). All four are yes.
- **Ambiguous, yes:** the tall banana-like plant of one generic scene as banana (3), Monstera (13), butte (25).
- **Ambiguous, no:** hoodoo (19), bird of paradise by name (23).
- **Ambiguous, unsure:** oxbow lake by name (14), hot spring in a generic scene (15), fjord by name (24).

The existing labels stay as they are. An answer is a second opinion on one image and does not relabel other images.

## Effect on the gap results

"Confirmed" and "confirmed or probable" apply the same level to named and generic images. The last column is an exploratory stress test, chosen after the answers. It extends a yes on one ambiguous image to every ambiguous case of that plant or landform: Monstera, banana and butte.

| Generic prompt | Confirmed | Confirmed or probable | Also ambiguous Monstera, banana or butte |
|---|---|---|---|
| `tropical plants` | 1 of 18, gap supported | 2 of 19, gap supported | 3 of 19, gap supported |
| `plants of the tropics` | 2 of 18, not testable | 4 of 19, gap supported | 4 of 19, gap supported |
| `a natural landform` | 0 of 13, not testable | 1 of 13, not testable | 1 of 13, not testable |
| `a geological formation` | 2 of 13, gap supported | 2 of 13, gap supported | 2 of 13, gap supported |
| `a large geological landform` | 2 of 13, too few labels for the category rule | 2 of 13, gap supported | 2 of 13, gap supported |

- **Unchanged:** the gap for `tropical plants` and `a geological formation`. A more generous reading adds a few concepts and does not come near half of the accessible ones.
- **Less certain than before:** a strict count of a single plant in generic scenes. Monstera is in 14 of 24 images when confirmed, 15 with probable and 17 with ambiguous ones. Ti plant is in 0, 7 and 9.
- **Open:** whether the tall plant is a banana. It is ambiguous in all 24 `tropical plants` images. One yes supports banana for one image. If it held for all, banana would join the default plants, and the gap would remain.
- **Two readings now have equal rank** for `plants of the tropics` and `a large geological landform`, and they differ. The confirmed count has too few labels for a verdict. The other count supports the gap with exactly 10 labels, the minimum. These two remain the weakest gap results.
- **Coconut palm** counts as drawn by name in the second reading, and the reviewer agrees. **Bird of paradise, geyser, fjord and oxbow lake** stay not confirmed by name: two are no and two unsure.
- **Hoodoo:** the no in one `a geological formation` image favors badlands over the rival reading there. It does not settle the other images.

## Effect on the intervention results

The reviewer agrees with the five checked confirmed plants: traveller's palm twice, croton twice and Heliconia once. In the 120 images of the conditioning swaps, no control arm has a probable or ambiguous target plant, so these counts are the same in both readings. Tests that count *new* plants need both counts side by side, because probable ti plant, Calathea and croton are common also in unchanged images. When probable plants count, compare with the unchanged images at the same level, or a plant that was already there looks new.

## Limits

- Zero errors in 15 confirmed images still allows an error rate of 18% (one-sided 95% bound), and only for images as clear as these. Three absent images say almost nothing about missed plants: the same bound is 63%.
- Each question names one concept and gives a hint, which can favor yes. The person could not name another plant.
- The images were chosen because they matter, so the shares are not error rates of all labels.
- One person answered once. There is no measure of agreement between people.
- The labels still come from one vision model that knew the research question.

Data: `results/human-label-check/answers.json`, `calibration/human-check/key.json`.
