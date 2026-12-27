# Visual labels and judge scores for the conditioning-swap images

120 Krea 2 Turbo images from the conditioning-swap tests were labeled with the
four levels in [`visual-labeling.md`](../visual-labeling.md). File names carried
no information about the arm. This page describes the images only. It does not
map them to arms.

- Labels: `results/krea2-swaps/blind_labels.jsonl`
- Judge scores: `results/krea2-swaps/judge_scores.jsonl` (highest raw score of
  each concept over the whole image and four corner crops)

## Agreement on the two target plants

| Plant | Confirmed images | Judge names it, confirmed images | Judge names it, other images | Lowest score, confirmed | Highest score, other |
| --- | --- | --- | --- | --- | --- |
| Alocasia | 24 | 24 | 0 of 96 | 4.01 | 0.47 |
| Traveller's palm | 8 | 8 | 0 of 112 | 4.34 | 0.87 |

No other image has either plant at the probable level. Scores were computed with
the calibrated rule unchanged, and were read after the labels were fixed.

Monstera is different: 45 images are confirmed by eye and the judge names none.
Its raw scores rank confirmed images above the others in 90 % of pairs, but the
ranges overlap (confirmed −3.85 and up, others up to 1.13). Monstera appears as a
small foreground plant here. Use visual labels for plants of that size.

## Added-token images

A second set of 56 Turbo images was labeled in the same way. Data:
`results/krea2-swaps/added-tokens/`. This section also does not map images to
arms.

| Plant | Confirmed images | Judge names it, confirmed images | Judge names it, other images |
| --- | --- | --- | --- |
| Heliconia | 5 | 5 | 0 |
| papaya | 4 | 4 | 0 |
| cacao | 4 | 4 | 0 |
| lantana | 4 | 4 | 0 |
| moth orchid | 3 | 3 | 2 |
| traveller's palm | 2 | 0 | 0 |
| Monstera | 18 | 0 | 0 |

- The two other moth-orchid verdicts are one image at the probable level and one
  orchid of another genus. The judge has no concept for other orchids, so check
  its orchid verdicts by eye.
- The two traveller's palms are cropped views in which only the stalk base shows
  the kind. The judge named all 8 full fans in the first set, so its result
  depends on the framing.
- One image shows a hybrid: orchid flowers on a thick bract spike.

## Limits

- The labeler is a model (`claude-opus-5-6`), not a botanist. Identity is at
  genus level where the species is not visible.
- The labeler did not know the arms, but knew the aggregate visual result of the
  first tests during part of the labeling.
- An image dominated by one potted plant shows by itself that the plant was
  probably conditioned on. Blinding to the arm cannot hide this.
- Hybrids were checked systematically only in the added-token images.
