# Identity judge: measured error

Evidence class: empirical result on real photos. None of these numbers comes from generated images.

- Judge: `siglip2-so400m14-384`, version 1. Records: `calibration/siglip2-so400m14-384/`.
- Rule: temperature 0.656, minimum probability 0.975, minimum raw score −3.38. It was fitted on 363 development photos with at most 10% false naming of unlisted concepts, and it is the same for every hierarchy.
- Photos: 2,483 in `calibration/reference_photos.jsonl`. No photo served both to fit the rule and to measure error.

## Error on single-subject photos

Rates have 95% Wilson intervals. "Unlisted named" is the rate of naming a listed concept when the true one is removed from the list. "Best match correct" ignores both thresholds. A usable concept has reference photos and is named in at least 30% of them.

| Hierarchy | Split | Photos | Named correctly | Named wrongly | Unlisted named | Best match correct | Usable concepts |
|---|---|---|---|---|---|---|---|
| `chairs` | development | 66 | 0.61 (0.49 to 0.71) | 0.00 (0.00 to 0.06) | 0.00 (0.00 to 0.06) | 0.98 | 11 of 18 |
| `landforms` | development | 100 | 0.89 (0.81 to 0.94) | 0.00 (0.00 to 0.04) | 0.09 (0.05 to 0.16) | 0.97 | 14 of 21 |
| `tropical-plants` | development | 174 | 0.85 (0.79 to 0.90) | 0.01 (0.00 to 0.03) | 0.07 (0.04 to 0.12) | 0.97 | 28 of 28 |
| `birds` | validation | 336 | 0.76 (0.72 to 0.81) | 0.00 (0.00 to 0.02) | 0.02 (0.01 to 0.05) | 0.95 | 23 of 24 |
| `fabrics` | validation | 208 | 0.17 (0.12 to 0.23) | 0.00 (0.00 to 0.03) | 0.00 (0.00 to 0.03) | 0.91 | 2 of 21 |
| `buildings` | heldout | 231 | 0.81 (0.75 to 0.85) | 0.01 (0.00 to 0.03) | 0.12 (0.09 to 0.17) | 0.97 | 18 of 22 |
| `desert-plants` | heldout | 238 | 0.54 (0.47 to 0.60) | 0.05 (0.03 to 0.08) | 0.17 (0.13 to 0.22) | 0.83 | 13 of 17 |
| `hairstyles` | heldout | 178 | 0.27 (0.21 to 0.34) | 0.03 (0.02 to 0.07) | 0.12 (0.08 to 0.18) | 0.68 | 7 of 21 |
| `wild-mushrooms` | heldout | 280 | 0.66 (0.60 to 0.71) | 0.01 (0.00 to 0.03) | 0.17 (0.14 to 0.22) | 0.89 | 17 of 20 |

The judge seldom names a wrong listed concept. Its main errors are missed names, and false names for concepts that are absent from the list.

## What the judge can support

| Use | Hierarchies |
|---|---|
| Coverage comparisons | `tropical-plants`, `landforms`, `birds`, `buildings`, `wild-mushrooms` |
| Coverage comparisons with at least 96 seeds per arm | `chairs`, `desert-plants` |
| None with this judge | `fabrics`, `hairstyles` |

- **Fabrics:** the best match is correct in 91% of photos, but 81% of the photos fall below the raw-score floor. The floor fitted on plants, chairs and landforms is too strict for textures.
- **Hairstyles:** the best match is correct in only 68% of photos. Better thresholds cannot repair this.
- **Desert plants:** 37% of photos give an `ambiguous` verdict. The true concept is among the candidates in 94% of those. Saguaro, barrel cactus, hedgehog cactus and agave are not usable.
- **Pagodas:** when a building of another kind is not on the list, the judge most often calls it a pagoda (22 of 231 photos). Do not base a claim on pagodas alone.

The thresholds stay as they are for held-out hierarchies. A new rule for `fabrics` or `hairstyles` needs new photos, because these results are already known. The held-out set still contains an unseen category (`desert-plants`) and unseen domains (`buildings`, `wild-mushrooms`).

## Sample size

`python -m semantic_expansion.power` simulates a true change from 4 to 8 equally frequent concepts, with one view per seed (20 repeats). It is planning data.

| Hierarchy | Power, 48 images per arm | Power, 96 images per arm |
|---|---|---|
| `tropical-plants`, `landforms`, `birds` | 1.00 | 1.00 |
| `buildings` | 0.95 | 1.00 |
| `wild-mushrooms` | 0.90 | 1.00 |
| `chairs` | 0.60 | 0.90 |
| `desert-plants` | 0.55 | 0.95 |

With 20 repeats, a power value is uncertain by up to about 0.2. Smaller changes need more images.

## Scenes with several kinds

`python -m semantic_expansion.judge.scenes` builds 40 collages of four different plants from the photos and judges each collage as a whole and in four overlapping crops.

| Measure | Result |
|---|---|
| Whole collage: names nothing | 0.975 |
| Crops: share of the four plants that at least one crop names | 0.44 |
| Crops: false plants per collage | 0.00 |
| Crops of 60 single-plant photos: true plant named | 0.88 |
| Crops of 60 single-plant photos: false plants per photo | 0.02 |

A whole-image verdict is therefore blind to mixed scenes, and an unnamed scene does not show that listed plants are absent. The crops recover part of the content and add almost no false plants. Collages separate plants cleanly, so recall on real or generated scenes is probably lower. Do not report how many kinds one image contains from these verdicts.

## Limits

- **Domain:** a first check on 106 generated plant images is in [krea2-pilot-judge.md](results/krea2-pilot-judge.md). Named plants are recognized well, wide generic scenes are not. Landforms are checked on 56 generated images in [krea2-second-gap-check-judge.md](results/krea2-second-gap-check-judge.md): named landforms are mostly recognized, but 7 of 24 generic images get an unsupported name, mostly hot spring. Other hierarchies are not checked on generated images.
- **Labels:** a vision model reviewed 1,629 of the photos for visible cues, without access to judge scores. No person reviewed them. The 854 bird, mushroom and desert plant photos rely on iNaturalist community identifications and were not checked for visible cues.
- **Unclear plants:** on 309 plant photos that do not show the listed cues well, such as bark or bare stems, the judge names 52% correctly and 1% wrongly. They are excluded from the table.
- **Few photos per concept:** some concepts have only 2 to 6 photos, so their own error rates are weakly known. A usable concept can still be missed often: the judge names Alocasia in 5 of 8 clear photos and bird of paradise in 2 of 6. For a question about one concept, include explicit-prompt images as a positive control and compare raw scores between matched seeds. The coverage intervals include this uncertainty.
- **Overlap with training data:** SigLIP 2 may have seen some of these public photos during training. That would make the error look smaller than it is.
