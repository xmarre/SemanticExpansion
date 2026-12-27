# Weakening the category for image rows only reproduces most of the full mask, and a partial strength keeps ornament

![Eight prompts: full text, gain 1/4, gain 1/256, full mask](../../results/krea2-attenuation-images/sheet.jpg)

**Fixed verdict: gain 1/256 reproduces the mask, exactly at the limit (5 of 7 improvements). Gain 1/4 is undecided (3 of 7).** Two raters give the same counts and the same prompts. Both see all seven improvements of the full mask again.

**No single strength does everything.** Gain 1/4 keeps the kepi's gold braid and badge, but leaves the side arm, the screwdriver handle and the cap parts. Gain 1/256 removes them and also most of the kepi's ornament. So the fixed rule for a better tradeoff is **not** met.

**The two misses are real.** At 1/256 the sea whips stay thick, and the lug wrench is malformed. Little attention to the category remains there. The paths that this operation leaves open are the first suspects.

[Protocol](../experiments/krea2-attenuation-images.md). 16 new Turbo images beside 16 earlier ones, same noise. 181 s of GPU time in two starts, with loading (3.0 of 4 minutes). The first start stopped before any image on a check limit that was set wrongly; the change is stated in the protocol. Labels were published before the key. No training. 25 reserved categories stay unread.

**The prompts were chosen because the mask acted on them. This compares operations and does not show how often weakening helps.**

## Is the operation right?

| Check | Result |
|---|---|
| Gain 1 against the full text, first velocity | 0 |
| Refiner output; text rows after the first transformer attention | 0; 0 |
| Dense bias against separate, joined partitions, real queries and keys, FP32 | at most 5·10⁻⁶ |
| Attention as used against the same, model precision | at most 0.2% |
| Real gains after rounding | 1/252.5 and 1/3.99 |
| Dense bias against the formulas in the node's source, random FP32 tensors on a CPU | at most 1.4·10⁻⁶ |
| Blocks weakened | all 28, in all 8 steps |

**The ComfyUI node was not run.** The arithmetic of `selective_log_odds` with `coupled` agrees. Its attention backends, caches, quantization and sampler are not tested here.

## How much attention remains?

Five blocks, four steps, all heads, every fifth image row.

| | Before | After 1/4 | After 1/256 |
|---|---:|---:|---:|
| Mean share of the category rows | 3.1% | 1.1% | **0.02%** |
| Cells above 10%, worst block and step | – | 21.9% | **0.12%** |
| Largest single cell | 99.4% | 98% | **41%** |

By the fixed rule (more than 1% of cells above 10%) the remaining attention at 1/256 is **not concentrated**. Strong single cells do survive, as the formula predicts, but they are very rare. Gain 1/4 leaves a lot.

| Miss at 1/256 | Mean share left | Cells above 10%, worst place | Largest cell |
|---|---:|---:|---:|
| sea whip | 0.007% | 0 | 9% |
| lug wrench | 0.036% | 0.12% | 28% |

**So remaining attention is an unlikely main reason for the sea whip and a less likely one for the lug wrench.** Blocks and steps between the measured ones are not known.

**The first velocity points the same way.** Weakening for image rows gives only part of the mask's change:

| Part of the mask's change, first step | 1/256 | 1/4 |
|---|---:|---:|
| monkey wrench, juggling ball, lug wrench | 1.06, 0.94, 0.82 | 0.60, 0.88, 0.33 |
| bearskin, volumetric flask, kepi | 0.52, 0.41, 0.38 | 0.08, 0.39, 0.27 |
| **sea whip, pointe shoe (long prompts)** | **0.36, 0.24** | 0.18, 0.15 |

The rest probably comes from text rows that still read the category in the transformer or the refiner. This corrects an earlier inference that image rows carry most of the effect. **Which of the two paths matters was not separated.** The pointe shoe also shows that a small part can be enough for the image.

## Result for each prompt

First rater; the second agrees on every entry in the column *Reproduced*.

| Prompt | 1/4 | 1/256 | Reproduced: 1/4, 1/256 |
|---|---|---|---|
| volumetric flask | Side arm stays | Side arm gone. **New defect:** a frosted strip in the neck | no, **yes** |
| lug wrench | Screwdriver handle stays | Handle gone, tool with a socket but irregular arms | no, no (kind only partly) |
| juggling ball | Stick gone | Stick gone | **yes, yes** |
| bearskin | Only the visor is gone; band and badge stay | All three gone. One rosette turns blue-green | no, **yes** |
| monkey wrench | Screwdriver gone, jaws wrong | Screwdriver gone, **better jaws than under the mask** | **yes, yes** |
| sea whip | Thick knobby branches | Thinner, still thick | no, no |
| pointe shoe | Garments gone, count right | The same | **yes, yes** |
| kepi | **Braid and badge kept**, red band lost | Red top kept, braid and badge lost | – |

In all three *yes* prompts at 1/4 the generic part is a **separate object or support** (stick, screwdriver, garment). Parts that are **joined to the kind** (side arm, handle, cap band) need the strong gain. This is a pattern of seven prompts found after the fact, a hypothesis for a later test.

| Eight images (second rater) | Full text | 1/4 | 1/256 | Full mask |
|---|---:|---:|---:|---:|
| Recognizable kind | 4 (3) | 5 (4) | 6 (6) | 8 (7) |
| Strict identity | 2 (2) | 3 (2) | 4 (5) | 5 (7) |
| Correct form | 2 (1) | 3 (2) | 5 (3) | 6 (3) |
| Typical generic form present | 5 (5) | 1 (1) | 0 (0) | 0 (0) |
| Foreign parts present | 9 (9) | 4 (4) | 0 (0) | 0 (0) |
| Hybrid | 6 (5) | 5 (3) | 3 (0) | 2 (0) |
| **Kepi ornaments, of 3** | 3 (3) | **2 (2)** | 1 (1) | 0 (0) |
| Conditions kept, of 18 | 15 (16) | 18 (18) | 17 (18) | 18 (18) |
| Structural defect | 4 (3) | 4 (3) | 4 (3) | 2 (2) |
| Good quality | 6 (6) | 6 (6) | 7 (6) | 7 (7) |
| Composition of the full text kept | – | 4 (4) | 3 (1) | 2 (0) |

**Regressions**

| Gain | Against the full text | Against the full mask |
|---|---|---|
| 1/256 | flask: new defect, lower quality; kepi: braid and badge; lug wrench: no longer clearly a screwdriver or wrench | flask: form, defect, quality; lug wrench and sea whip: kind; bearskin: color defect |
| 1/4 | flask: new defect, lower quality; kepi: red band | flask, lug wrench, sea whip: kind; bearskin: band and badge |

The two prompts with six explicit conditions keep all of them at both gains.

## What follows

1. **The existing Token Guidance infrastructure is the first route to use.** Its operation gives most of the effect without a new intervention. A second mechanism for text rows is not justified yet: it could matter for two of seven prompts.
2. **Continuous control stays the leading approach, with a strength for each prompt.** 1/4 and 1/256 have different failures. How to choose the strength without a name list is open.
3. **Five explanations for the two misses:** remaining attention is unlikely as the main cause, numerical error is excluded at this scale. Reading between text rows, the refiner and their interaction stay open.

### ComfyUI and Scale-Locked generation

From the [inspected source](krea2-constraint-images.md#what-the-existing-comfyui-nodes-do) and this test. **Nothing was changed there.**

| Topic | Consequence |
|---|---|
| Semantic groups | One group for the category at strength −2 to −8 expresses the tested operation. The user must name it |
| Protected groups | Leave them neutral. The category's attention moves to all other keys, image rows included, so neutral does not mean unchanged. All conditions were kept in the two prompts that test them |
| Mass policy | Only `coupled` is tested. `preserve_text_mass` would give the freed attention to other text only |
| LoRA | A LoRA changes keys and queries, so the same gain can leave another share. Strength must be checked with the LoRA |
| Attention backends | A dense bias and joined partitions agree in FP32. INT8 attention with token weights is not verified on a GPU |
| Caching | Row numbers and strength belong to the prompt. A cached mask or partition must not outlive a prompt change |
| Spectrum | The node's documents state that a constant weight can be forecast and that windows reset or stop the forecast. This also favors a constant strength |
| Scale-Locked | **The chosen kind must be fixed once, before the planner, and used in all passes.** The strength is a separate choice. An end at sigma 0.6 would switch it off in a refinement from 0.35 |
| Schedules | Persistent, absolute-sigma and stage-relative forms stay candidates. Only persistent is tested, in one pass |

**A possible capability of its own:** weaken a parent concept that the prompt itself makes more specific (*a military hat, kepi*). It needs no selector. Two problems must be solved first: finding the redundant parent, and a strength that does not remove ornament.

### Research priorities

Selection and conditioning stay separate and depend on each other.

| Rank | Step | Reason |
|---|---|---|
| **1** | **Draw the saved selector codes again with the weakened category** | All earlier images of selectors had the full category beside the chosen state. Their verdicts can be too low. No training is needed |
| 2 | Strength for each prompt, on fresh prompts | Needed for any use. Also gives the first unbiased rate of success |
| 3 | Text rows against refiner | Only if step 1 or 2 fails in the way of the sea whip |
| 4 | Train a new selector | Only after step 1, because its images are the judge |

## Smallest decisive next experiment

**Done: [result](krea2-weakened-codes.md). 36 images. Do the saved codes show their kinds when the category is weakened?**

- The same four categories, codes and noise as the [earlier selector images](krea2-clean-images.md): 8 exact codes, 4 linear anchors, 12 flow codes, 12 matched random residuals. **Only change: gain 1/256 on the category rows for image rows.** All images with the full category exist.
- About 4 to 4.5 GPU minutes, limit 6. No training, no download, no new text.

| Outcome | Next |
|---|---|
| The exact codes gain at least 3 kinds and lose at most 1 | The earlier selector verdicts are revised with the new images. Then flow against random residual is read for the first time on a working path |
| They do not | The reader's states are the limit under these prompts. Flow and random images are reported, but decide nothing. No selector training |

All 36 come in one run, because a second round costs more time than the 24 further images. The categories include two disjunctions and were used before, so this is development evidence.

## Limits

- Seven chosen prompts, one image for each condition, two seeds. 5 of 7 is the limit itself; one other label would change the verdict to *undecided*.
- The juggling ball looks like a soccer ball in all three weakened images. Both raters accept it with the prompt and do not name it a juggling ball without.
- Attention was measured in 5 of 28 blocks and 4 of 8 steps. After the first step, *before* means the share on the path of the weakened image.
- Raters are language models. Their working context held a description of this experiment (two gains, two references, the question of the kepi's ornament), but not which image has which condition. The author knows the earlier images, so the second set is not blind to the references.

## Reproduce

`python -m semantic_expansion.slots.attenuation_images run`, `pack`, `score --rater a` (decides) and `--rater b`. Data: [`results/krea2-attenuation-images/`](../../results/krea2-attenuation-images/): `paths.json` (checks), `shares.json` (attention), `node-arithmetic.json`.
