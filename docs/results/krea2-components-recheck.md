# Component measurement: position, contrast and coupling

A check of the tool behind the [Monstera readout](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-chm6kh/docs/results/krea2-latent-kinds.md). It uses only the stored projections of all nine places (three blocks, three steps, seven kinds, 24 images, 4096 positions). No model ran. The original values, stop rule and outcome stay as they are.

**Result: the stop is unchanged. Three properties of the measurement limit how its other numbers can be read.** Data: `results/krea2-latent-kinds/recheck.json`.

## 1. The highest 5% of positions mix fixed places with images

The original value takes the highest positions without subtracting what every image has at the same place. The outer ring holds 6.15% of the positions.

| Place | Monstera: highest positions on the border | After centering | Area, original | Area, centered |
|---|---|---|---|---|
| Block 8, step 1 | 16.8% | 1.6% | 0.41 | 0.49 |
| Block 8, step 2 | 15.7% | 3.4% | 0.63 | 0.61 |
| Block 8, step 3 | 10.0% | 5.1% | 0.52 | 0.55 |
| Block 10, step 1 | 19.6% | 6.0% | 0.48 | 0.49 |
| **Block 10, step 2** | **25.6%** | 7.2% | 0.48 | 0.45 |
| Block 10, step 3 | 27.7% | 8.6% | 0.61 | 0.54 |
| Block 12, step 1 | 4.8% | 1.9% | 0.51 | 0.44 |
| Block 12, step 2 | 4.9% | 3.0% | 0.48 | 0.47 |
| **Block 12, step 3** | 8.7% | 4.5% | **0.77** | **0.63** |

- The border bias is real in blocks 8 and 10. It is small in block 12.
- **It does not explain the failure.** The primary value is a mean over positions, and centering cannot change its order over images. The centered highest positions fail as well.
- **The single value below 0.05 depends on fixed places, but not on the border.** At block 12, step 3, the area stays 0.77 without the border (analysis in #4) and falls to 0.63 (p = 0.17) after centering. So a border effect at block 10 cannot be carried over to block 12, and the exception has a weaker basis than its uncorrected p value of 0.016 shows.

## 2. Two of the reported lengths answer different questions

| Value | Meaning |
|---|---|
| `length` | Length of the contrasted change: one name minus the mean of the other names |
| `mean_change_along_other_half` | The **whole** change by one name along a contrasted direction from other seeds |
| `mean_contrast_along_other_half` (new) | The **contrasted** change along the same direction. This is the one to compare with `length` |

Block 10, step 2:

| Kind | `length` | Whole change, other half | Contrasted change, other half |
|---|---|---|---|
| Monstera | 128 | 110 | 124 |
| Cacao | 151 | 130 | 149 |
| Papaya | 181 | 211 | 179 |
| Lantana | 79 | 22 | 76 |
| Tulip | 89 | 31 | 87 |
| Pine tree | 98 | 81 | 95 |
| Bicycle | 90 | 33 | 88 |

- With the same contrast on both sides, 97% to 99% of the length returns from the other half. The directions are stable, and the large gaps for lantana, tulip and bicycle do not show instability.
- Those gaps show that the direction of a small change is mostly the negative of what the other names share. Such a direction says little about its own kind.
- The new value is exact. It follows from the stored products and half cosines and needs no new run.

## 3. The contrast couples the kinds, and the generic runs couple them more

The contrasted changes sum to zero over the kinds. For `K` unrelated changes of equal length this alone gives every pair a cosine of `-1/(K-1)`, here -0.17.

| Place | First axis of the components | First axis of the directions | Monstera and bicycle: components | Directions |
|---|---|---|---|---|
| Block 8, step 3 | 95% | 62% | -0.97 | -0.62 |
| Block 10, step 1 | 67% | 38% | -0.13 | -0.38 |
| **Block 10, step 2** | **67%** | 43% | **-0.85** | -0.37 |
| Block 12, step 1 | 71% | 39% | **+0.74** | -0.28 |
| Block 12, step 3 | 43% | 47% | -0.22 | -0.30 |

The first axis is the largest eigenvalue of the 7×7 matrix, as a share. The direction column is what equal variation in all directions would give.

- Part of the coupling is structural. The rest comes from the generic runs: they vary mostly along few axes that all directions share.
- **The coupling of the components does not follow from the contrast.** At block 12, step 1 the sign for Monstera and bicycle is opposite to that of their directions. The shared axes of the images decide.
- The seven columns are therefore not seven independent tests. In block 8 they are almost one quantity.

## Consequences

- The conclusion of the measurement holds: this projection does not detect Monstera at the primary place.
- It ends one instrument. A stable direction describes the effect of a name and is not automatically a good decoder. Its failure is no evidence that a kind is absent.
- `components` now also stores centered highest positions, the border share, the contrasted value of the other half, and length and cosines without the contrast. The earlier fields are unchanged.
- No further readout follows from this. A better decoder for 23 images would not change the design of a mechanism.

Repeat with the files of the measurement:

```
python -m semantic_expansion.interventions.recheck components.turbo.json positions.turbo.npz --labels monstera_labels.json --output recheck.json
```
