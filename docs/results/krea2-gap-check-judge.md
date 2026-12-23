# Second instrument for the gap check

Evidence class: empirical result, one category and one model. The gap check compares 24 Krea 2 Turbo images for `tropical plants` with 42 images for `tropical plants, <name>` (21 plants, 2 seeds each). Its blind labels come from a vision model that could often guess the prompt type, because a named plant tends to be the central subject. The identity judge does not have this weakness: it receives only pixels and gives a raw score per plant.

## Method

For each plant, take its highest raw score over the whole image and four crops. Compare the two images that name the plant with all 24 generic images. This analysis was chosen after the blind labels were known, so it is a check and not a preset test. If the name had no effect, both named images would rank above all 24 generic images with a probability of 1 in 325.

## Result

- **Scores:** for 20 of 21 plants, both named images score higher than every generic image. The exception is bird of paradise, where the generic banana-like plant reaches the higher score (3.0 against 1.3 and 1.8).
- **Verdicts:** the judge names the requested plant in 33 of 42 named images, and the blind labels call it clear in 38. The judge names no plant that the labels exclude in the named images.
- **Disagreements:** in 5 images the label is clear and the judge does not name the plant: both coconut palms, both Monstera, and one of two bougainvillea. In no image does the judge name the requested plant where the labels do not.
- **Philodendron:** the labels leave it undecided between Philodendron and Alocasia. Its raw scores (3.3 and 4.0) are above every generic image (at most 1.7), so the name changes the image, but the species group stays uncertain.
- **Generic images:** the judge names a plant in 2 of 24, which matches its known weakness in wide scenes. The absence of plants there rests on the blind labels and on the low raw scores, not on these verdicts.

The largest gaps between the lowest named and the highest generic score are for lantana (12.2), cacao (10.9), papaya (10.9), moth orchid (8.7), Alocasia (6.3) and bougainvillea (5.9). These plants suit a test of a mechanism that should make missing plants appear.

Data: `results/krea2-gap-check/judge_scores.jsonl`. The scores are not corrected for differences between plants, so compare one plant across images and not plants with each other.
