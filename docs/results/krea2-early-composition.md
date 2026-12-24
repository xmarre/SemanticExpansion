# Krea 2 Turbo: other scenes in the first steps, the same plant

Evidence class: exploratory, one category, 16 seeds per arm, labels blind to the arm. Rules and readings were fixed before the first image ([protocol](../experiments/krea2-early-composition.md)).

**Result: scene texts without plants in steps 0 to 1 do not reach the threshold.** No image of 16 shows a new listed plant, with strict or with broader labels. The fixed rule gives `fails` for scenes and `undecided` for the two other arms, so the table of consequences gives **no verdict on the pair**.

**The clearest observation:** the scene follows the early text completely, such as a church, an office or a dune, and the later generic text still puts the tall banana-like plant into 14 of the 16 images. The default plant does not need the default scene, and it does not need the category in the first two steps.

## Corrected reading

Added after an independent review. The first outcome above and in `analysis.json` is unchanged. The corrected values are in `analysis_corrected.json`.

| Point | First outcome | Corrected |
|---|---|---|
| `plants`: the bromeliad is the pineapple that the early text named | 2 of 16, `undecided` | **1 of 16, `fails`** |
| `plants`, with probable plants | 5 of 16 | 4 of 16, `undecided` |
| Random control | `weak` | **weak and damaging**: 0.43 of the latent change, and 7 of 16 images with reduced quality. The single word hid the damage |
| `random`: images with a new plant and good quality | not reported | 2 of 5 |
| `scenes`: images that the category filter lets count | 2 of 16, given only in the table | The filter leaves 2 of 16. Without the filter the count is also 0 of 16 |

- **The pair is now `fails` and `fails`.** By the table of the protocol this is evidence against this strategy: scene texts in steps 0 to 1. It is no evidence against other interventions in these steps.
- **`scenes` is a poor test of early diversity by itself.** It takes the category out of the first steps, and 14 of 16 images keep it only in part. `random` keeps the category and gives 5 of 16, but it is not matched, it damages images, and the gain over the unchanged images is not significant. Whether a well-matched disturbance of the first steps widens coverage is **open**.
- **Rule of the correction:** `without_donor_family` of the [shared contract](../evaluation-protocol.md). In an image whose early text names a plant, no plant of the same botanical family counts as new, listed or not. It removes only the bromeliad. The one new genus outside the list, Aglaonema, stays, because its early text, coleus, belongs to another family.
- **The corrected outcome is the effective one.** The first outcome stays as the record of the rule that was fixed before the run.

## Setup

- 48 images, seeds 16 to 31, code at `620ed37` ([PR 3](https://github.com/xmarre/SemanticExpansion/pull/3)), none failed. Krea 2 Turbo in BF16, 1024×1024, 8 steps, guidance 0, `mu` 1.15, scaled FP8 text encoder, NVIDIA RTX PRO 6000 Blackwell. 8.5 s per image on average.
- Text states before fusion are replaced in steps 0 to 1. All checks passed: the written state arrived exactly, and steps 2 to 7 read the unchanged generic state.
- One vision model labeled 64 shuffled images: the new ones and the 16 unchanged ones. The hash of the key was sent first, and the analysis code was committed before the key was applied. The labeler had seen in shared notes that a test of early composition was approved. It did not know the arms.
- Data: `results/krea2-early-composition/`. Recompute both readings with `python -m semantic_expansion.early_composition results/krea2-early-composition`. The code that wrote `analysis.json` is at `995da36`.

## Counts

`New` is a confirmed listed plant that is not usual (Monstera, banana, bird of paradise, traveller's palm) and not in the unchanged image of the same seed.

| Of 16 images | Unchanged | Scenes | Random | Unlisted plants |
|---|---|---|---|---|
| **New listed plant, confirmed** (first outcome) | | **0** | **5** | **2** |
| Kinds | | none | calathea 2, Heliconia, ti plant, fan palm | bromeliad, croton |
| New, with probable | | 0 | 7 | 5 |
| Kinds, with probable | | none | ti plant 5, calathea 2, Heliconia | ti plant 3, bromeliad, croton |
| Fixed rule | | fails | undecided | undecided |
| New tropical genus outside the list | | 0 | 0 | 1 (Aglaonema) |
| Tall default plant visible | 16 | 14 | 15 | 15 |
| Default scene | 16 | 1 | 12 | 8 |
| Hybrid or malformed | 1 | 0 | 0 | 1 |
| Category fully kept / in part | 16 / 0 | 2 / 14 | 16 / 0 | 15 / 1 |
| Good quality (others look painted) | 14 | 15 | 9 | 16 |

- **The bromeliad is a pineapple, and `pineapple` was the early text of that image.** This is a mistake in the plan: pineapple is a bromeliad, so one early text named a listed group. Without this image the `plants` arm has 1 of 16 and `fails`. The pair would then be `fails` and `fails`, which is evidence against this strategy only.
- The category filter does not decide the `scenes` result. If the images that keep the category in part also count, the number stays 0.
- `Fails` means that the threshold was not reached. 0 of 16 allows a rate of up to 17% (one-sided 95% bound).

### Which images

| Arm | Seed: new plant, confirmed |
|---|---|
| Random | 17 Heliconia, 22 ti plant, 23 calathea, 24 fan palm, 30 calathea |
| Plants | 26 bromeliad (its own early name), 28 croton (early text `rambutan`) |

Bird of paradise in flower is confirmed in seeds 20 and 29 of `random`. It is a usual plant by the rule and does not count.

## Paired effects

| Comparison over 16 seeds | Only first | Only second | Exact p |
|---|---|---|---|
| New, confirmed: scenes / random | 0 | 5 | 0.06 (two-sided) |
| New, with probable: scenes / random | 0 | 7 | 0.02 (two-sided) |
| Any listed plant that is not usual: scenes / unchanged | 0 | 1 | 1.0 |
| The same: random / unchanged | 5 | 1 | 0.11 (one-sided) |
| The same: unlisted plants / unchanged | 2 | 1 | 0.50 (one-sided) |
| Tall default plant: unchanged / scenes | 2 | 0 | 0.50 (two-sided) |

The tests are not corrected for their number. The plants in `scenes` are often small, so companions are harder to identify there. This can explain part of the difference to `random`.

## New kinds apart from replacement

| Of 16 images | Scenes | Random | Unlisted plants |
|---|---|---|---|
| New kind beside the default plant | 0 | 5 | 2 |
| New kind, default plant absent | 0 | 0 | 0 |
| Default plant or scene lost, no new kind | 15 | 3 | 7 |
| Neither | 1 | 8 | 7 |

Every new kind stands beside the default plant. No arm replaces the default plant by a new listed kind.

## Scene persistence

| | Unchanged | Scenes | Random | Unlisted plants |
|---|---|---|---|---|
| Raw spread between seeds | 18.1 ± 0.3 | 26.6 ± 0.4 | 19.3 ± 0.4 | 19.9 ± 0.5 |
| Spread over the distance between different settings (23.45) | 0.77 | 1.13 | 0.82 | 0.85 |
| Distance to the unchanged image, equal seed | | 25.7 | 15.7 | 17.9 |
| Change of the image latents at step 2, median | | 6.4% | 2.8% | 4.1% |

`scenes` gives the most varied scenes and the fewest new plants. Scene variety and coverage are separate here as well.

**The random control is weak** by the fixed rule: it moves the latents 0.43 times as far as `scenes` does. A gain of `scenes` could not have been claimed. No gain exists, so this does not change the verdict. In addition, 7 of its images look painted.

## Interpretation

- **The generic text in steps 2 to 7 is enough to bring the default plant** into scenes that the first steps made without any plant text. Together with the [setting test](krea2-scene-settings.md) (31 of 32) this locates the default in what the later steps read, and not in the composition. This is sufficiency under intervention. It does not exclude that the first steps of an unchanged run also favour it.
- **The composition can shape an object, but not reliably into a known kind.** After early text with an unlisted plant, the same place is filled by something that fits the shape: coneflowers after `passionflower`, unreal yellow cones after `jackfruit`, a pink Aglaonema after `coleus`. Here the early text also held the category and a botanical name, so the run cannot tell which of them matters.
- **Small disturbances again show the same few companions**: Heliconia, calathea, ti plant and fan palm. Four of the 5 images show kinds that earlier disturbances already gave. Compared with the unchanged images the gain is not significant.
- **What this does not show:** it speaks against scene texts in steps 0 to 1. Other interventions in these two steps stay open.

## Limits

- `scenes` removes the category from the first steps and varies the scene at the same time.
- Many `scenes` images have the plants as a side element, so they give fewer chances to show a companion.
- One category, one labeler, Turbo only.
- One early text of the reference arm named a listed group (see above).

## Consequence

No more seeds and no new arm. A next test of choice without names should act on what the later steps read, or on the reading itself, and not on the scene.
