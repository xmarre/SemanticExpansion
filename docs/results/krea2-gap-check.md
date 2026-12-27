# Does the generic prompt leave out plants that Turbo can draw?

Evidence class: empirical result for one category, one model and one wording. Rules, seeds and analysis were fixed before labels existed ([protocol](../experiments/krea2-baseline.md#smallest-test-for-a-whole-category)).

**Result: gap supported.** Turbo draws 19 of 21 listed plants when the prompt names them. For `tropical plants`, 24 images clearly show 1 of these 19. With four label levels, two readings have equal rank: 1 of 18 when only confirmed labels count, and 2 of 19 when probable labels count too. Both support the gap.

## Setup

- Krea 2 Turbo with native sampling settings, 1024×1024, BF16 transformer, scaled FP8 text encoder expanded to bfloat16.
- 24 images for `tropical plants` with seeds 16 to 39, which the pilot did not use. 42 images for `tropical plants, <name>`: 21 non-withheld concepts with seeds 16 and 17. No sample failed.
- One vision model labeled 768 px copies under random names, without prompts, records or key. The key's hash was recorded first. A named plant is often the central subject, so the labels are not perfectly blind to the prompt type.
- Records, labels, key and analysis: `results/krea2-gap-check/`.

## Findings with the first labels

These are the labels that the fixed rules used.

| | Clear in the images |
|---|---|
| Named plants drawn in both images | 19 of 21 |
| Not drawn by name | Philodendron: an arrow-leaved aroid that could also be Alocasia. Bird of paradise: no flower, so its leaves cannot be told from banana or Heliconia |
| Generic prompt, plants that are drawn by name | Monstera in 14 of 24, no other |
| Generic prompt, other listed plants | ti plant in 8 of 24. It is a withheld concept, so it was not tested by name |
| Generic prompt, a tall banana-like plant | 24 of 24 |

- **Concentration.** If the same number of labels were spread evenly over the 19 plants, 24 images would show 10 distinct plants on average, and at least 8 in 97.5% of simulations. None of 100,000 simulations showed only 1.
- **Missing plants.** Orchid, bromeliad, hibiscus, bougainvillea, papaya, cacao, lantana and Anthurium are absent at every level of both label sets. For each one, a default rate of up to 11.7% remains possible (one-sided 95% bound).
- **Independent check.** The [identity judge](krea2-gap-check-judge.md) never sees prompts. For 20 of 21 plants, both named images score higher than all 24 generic images. Bird of paradise is the exception. This comparison was chosen after the labels were known. The judge's verdict names the plant in 33 of 42 images, the blind labels in 38.
- **One scene template.** Generic images repeat the same arrangement: tall banana-like leaves behind, Monstera or other foliage below. The banana-like plant is also visible in 29 of the 42 images with a named plant. A name mostly adds its plant to this scene.

## Findings with four label levels

A person reviewed overviews of all 66 images. The review found the gap convincing, but asked for the same morphological criteria in named and generic images and for separate levels of certainty. The images were then labeled again ([criteria](../visual-labeling.md), [details](krea2-gap-check-relabel.md)). This revision was made after the first result was known, and the second labels are not blind.

| Reading | Drawn by name | Of these, shown by default | Even spread would show |
|---|---|---|---|
| First labels, fixed rule | 19 of 21 | 1 | 10.1, at least 8 in 97.5% |
| Confirmed in both conditions | 18 of 21 | 1, Monstera | 9.9, at least 8 in 97.5% |
| Confirmed or probable in both conditions | 19 of 21 | 2, Monstera and Calathea | 11.0, at least 8 in 97.5% |
| Upper limit: any uncertain form counts, only in generic images | 18 of 21 | 10, or 8 if one undecided banana-like plant counts once | no verdict |

- **The two readings with equal criteria agree, so the gap is robust to the label threshold.** They have equal rank as main results, because a person read probable labels as present ([human check](human-label-check.md)).
- **The upper limit does not exclude broader content.** If every uncertain form were the plant it resembles, the default would show about half of the plants. Alocasia-like leaves, Calathea-like patterns and palm fronds may be real occurrences in the background.
- **The tall banana-like plant stays undecided.** The person read it as banana in the one generic image of the check that asked about it. If it were a banana in every image, the default would show 3 of 19 with probable labels, and the gap verdict would stay. This stress test was chosen after the answers.
- Coconut palm is only probable by name, because no named image shows coconuts.
- Labels at genus level say nothing about the correct species, for example of Heliconia and Anthurium.

## What this does and does not show

- The missing plants are accessible with explicit words and rarely or never expressed without them. Lack of knowledge does not explain their absence in Turbo.
- An even distribution is a reference and not a target. Real photos of tropical plants are also uneven. The result shows that Turbo's default is far narrower than its accessible range.
- Two images per name are weak evidence for one plant. The claim concerns the share of 21.
- Raw was not tested here, so the result does not say whether distillation causes the gap. In the [pilot](krea2-pilot.md), 8 Raw images were more varied but did not show more listed plants.
- One other wording and one other category are in the [second test](krea2-second-gap-check.md). Other resolutions and the full-precision encoder are untested. In the pilot, a paraphrase led to coconut palms, so wording can shift which plant dominates.
- The labels come from one model. A person checked 30 selected images ([human check](human-label-check.md)): all 15 confirmed and all 3 absent labels agree, and the person also saw the concept in 4 of 4 probable and 3 of 8 ambiguous cases. These images cover all tests together and are too few for an error rate.
- The repeated scene is an observation. Whether it is a learned prototype of the category, and how it relates to access to single plants, needs its own test.

## Consequences

- The premise of the project holds for this case, so tests of model-internal mechanisms have a measured target.
- A mechanism should be tested on plants that are drawn by name and absent from all generic images at every level, not on Monstera, banana or bird of paradise.
- `tropical plants` at seeds 16 to 39 is a baseline for later mechanisms. Coverage must rise above 1 of 18 (confirmed) and 2 of 19 (confirmed or probable), with blind labels and without loss of explicitly named content.
