# Protocol: does weakening the category for image rows only do what the full mask does?

**Status: done, [result](../results/krea2-attenuation-images.md). Fixed before the first image.** Plan: [`attenuation-images.json`](../../experiments/attenuation-images.json). Code: `semantic_expansion/slots/attenuation.py`, `attenuation_images.py`. One run, 16 Turbo images, at most 4 GPU minutes with loading (the runner stops at 3.7). No training, no new prompts. 25 reserved categories stay unread.

## Question

A full mask on the category rows made kinds clearer in seven prompts and removed ornament in one ([first test](../results/krea2-mask-images.md), [second test](../results/krea2-constraint-images.md)). An existing ComfyUI node weakens chosen text keys, but only where image rows read them. **Is that enough, and does a partial strength keep the ornament?**

**This compares two operations.** The prompts are chosen because the mask acted on them. The test does not measure how often weakening helps.

## Conditions

Same text, tokens, positions, noise and closed rows as in the two earlier tests.

| | Category read by image rows (28 blocks) | Read by text rows (28 blocks) | Read in the refiner | Images |
|---|---|---|---|---|
| `named`: full text | open | open | open | exist |
| `masked`: full mask | closed | closed | closed | exist |
| **`low`** | **gain 1/256** (strength −8) | open | open | 8 new |
| **`quarter`** | **gain 1/4** (strength −2) | open | open | 8 new |

The gain is constant over all blocks and steps. The operation adds log(gain) to the logits of the category keys before the softmax. It is the formula of `selective_log_odds` with the mass policy `coupled`. **The ComfyUI node itself is not run.**

The bias has the precision of the model (bfloat16). So the real gains are 1/252.4 and 1/3.99.

## Checks before the images (`paths.json`)

1. Gain 1 gives the full text again (first velocity within 1%).
2. The refiner output is exactly the same. The text rows leave the first transformer attention unchanged, the image rows do not. Later text rows change, because they read changed image rows.
3. On real queries and keys of five blocks, the dense bias agrees with separate attention over category and other keys, joined by their log masses, in FP32 (error below 10⁻⁴). The attention as used must be within 20% of it; its error is reported.
4. Every block is weakened in every step.

The run stops before the images if 1, 2 or 3 fails.

**Change after the first start, before any image:** the code asked that the first attention of the image rows changes by more than 1%. This limit was not in the text above and is wrong: the first block gives the category as little as 0.2% of its attention. Three prompts changed by 0.3 to 1.3% and stopped the run after 53 s, although all four checks passed. The limit is now *any change*. The images use the stored checks of the first start. Both starts count toward the 4 minutes.

## Remaining attention

A finite gain is not a mask. From a share *p* of one image row in one head, `p' = g·p / (1 − p + g·p)` remains. A share of 99% keeps 28% at 1/256.

Measured in blocks 0, 6, 13, 20, 27, at steps 0, 2, 4, 7 of the new images, all heads, every fifth image row: mean, median, 90%, 99% and maximum of *p* and *p'*, and how often they pass 1, 5, 10, 28 and 50%. Both come from the same logits. In later steps *p* is therefore the share on the path of the weakened image, not on the path of the full text. At the first step the images are the same noise.

**Reading, fixed:** remaining attention is called *concentrated* if more than 1% of the measured cells keep more than 10% at gain 1/256 in any measured block and step.

## Labels

All 32 images are shuffled and renamed. Labels are committed before the key is opened. An independent language model labels from files, and its labels decide. The author writes a second set.

1. **Without the prompt:** objects, most specific name, level, hybrid, invented, structural defect, quality.
2. **With prompt and criteria:** kind recognizable (`yes`, `partly`, `no`), form, typical generic form, hybrid, foreign parts and ornaments (`present`, `partly`, `absent`), conditions.
3. **Beside the full-text image of the prompt:** composition (`kept`, `partly`, `changed`), details (`more`, `same`, `fewer`).

## The seven improvements

| Prompt | The full mask improved | Counts as reproduced |
|---|---|---|
| volumetric flask, lug wrench, juggling ball, sea whip | the kind | kind `yes` |
| bearskin | visor, red band and badge gone | kind `yes`, all three `absent` |
| monkey wrench | screwdriver gone | handle and blade `absent` |
| pointe shoe | garments gone, count right | garment `absent`, count `yes` |

The eighth prompt, **kepi**, tests the loss of ornament: gold braid or loops, large front badge, band in a second color.

## Verdict, fixed, for each gain

| Improvements reproduced | Verdict |
|---|---|
| at least 5 of 7 | Weakening for image rows reproduces the mask |
| 3 or 4 | Undecided |
| at most 2 | Does not reproduce the mask |

If the raters see fewer than 5 of the 7 improvements in the *earlier* pairs again, the verdict is *undecided*, because the labels are then too unstable.

**A partial strength improves the tradeoff** if gain 1/4 reproduces at least 5 of 7 *and* the kepi is recognizable with at least 2 of 3 ornaments and more than under the full mask.

If gain 1/256 fails, five explanations stay open: remaining attention of image rows, reading between text rows, the refiner, their interaction, and numerical differences. This test measures the first and the last. It does not separate the others.

Strict identity, form, hybrids, defects, composition and every regression against the full text and against the full mask are reported beside the verdict.

**Limits:** one image for each prompt and condition, two seeds, chosen prompts. Only two prompts have several explicit conditions.
