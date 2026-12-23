# Second image labeler

All blind labels in `results/` come from one labeler, a vision-language assistant that read the images under the rules of `visual-labeling.md` and knew the research question. This protocol measures how far an automatic second labeler agrees with it. The rules below were fixed before the second labeler answered any question. This file holds no result.

## Model

The vision and language parts of Qwen3-VL-4B, loaded from the text-encoder file that conditions Krea 2 (`qwen3vl_4b_fp8_scaled.safetensors`). The text part is stored in FP8 and runs in BF16. No other download is needed.

**Limit, partial independence.** Krea 2 is conditioned by the text part of this model. The labeler and the generator can therefore share gaps or habits in how they relate a name to a form. Agreement supports the labels. It does not prove them, and it is weaker evidence than agreement with a human.

## Images

`calibration/second-labeler/images.jsonl` lists 60 images as `q00` to `q59` in random order. `key.json` holds the source, group and label file of each. The model receives pixels and a question only. It never receives a file name, prompt or arm.

| Group | Tropical plants | Landforms | Confirmed cells | Probable cells | Absent cells |
|---|---:|---:|---:|---:|---:|
| Named | 10 | 8 | 20 | 3 | 395 |
| Generic (four wordings) | 14 | 12 | 9 | 10 | 547 |
| Intervention | 16 | 0 | 11 | 10 | 351 |

A cell is one image and one listed concept. A seeded random draw chose the images within each group. All come from Krea 2 Turbo, and each is reduced to 768 px, the size at which the existing labels were made.

## Questions

`questions.json` is generated from the feature tables in `visual-labeling.md`. For each image and concept, the model gets the diagnostic feature and the lookalikes, and chooses `confirmed`, `probable`, `ambiguous` or `absent`. The answer is read from the next-token probabilities of the four option letters. Each question is asked with both option orders, and the probabilities are averaged. The answer is the level with the highest average. There is no tuned threshold.

This takes 98 questions and about 3,200 image readings, including one plain gray image per category as a control.

## Agreement

- `confirmed` and `probable` count as present. `absent` counts as absent.
- Cells that the existing labels call ambiguous are left out of the measures below, because they have no answer to agree with. An `ambiguous` answer of the model counts as not present.
- The main measure is Cohen's kappa over cells. Also reported: the share of confirmed cells that the model calls present, and the share of absent cells that it calls present.
- The full four by four table of levels is reported for every group. It shows agreement per level.
- Generic images are reported separately, also per category, because the SigLIP 2 judge fails there.
- Intervals are 95% bootstrap intervals over images.
- The baseline ignores the image. It calls a concept present when more than half of the other images of its group show it. A labeler that only knows the typical content reaches this value.
- `ranking` gives, per concept, the chance that a confirmed image scores above an absent one. It is descriptive and cannot turn a failure into a pass.

## Pass criteria

The three groups are judged separately. A group passes when all of these hold:

| Criterion | Value |
|---|---|
| Kappa | at least 0.60, and lower limit above 0.40 |
| Confirmed cells found | at least 70% |
| Absent cells called present | at most 3% |
| Kappa above the baseline | lower limit above 0 |
| Listed concepts seen in the gray images | none |

In a simulation with independent errors, a labeler that finds 90% of the present cells with 1% false presence passes in at least 96% of draws, in every group. One that finds 50%, or that has 5% false presence, passes in at most 4%. The simulation used 30 draws per case.

## Reading the outcome

- **A group passes:** the model can be used as a second labeler for images of that group. Report its counts next to the existing ones, never merged.
- **A group fails:** the model is not usable there. This does not show that the existing labels are wrong.
- **High ranking values with a failed group:** the scores may be usable with a threshold. Fit it on other images.
- **Each disagreement on presence** is listed, for a human to decide.
- The number of present cells in generic images is small. A pass there covers mostly Monstera, ti plant and badlands.
- Passing covers Turbo images of these two categories.

## Commands

The `run` step needs the `krea2` extra and the modules `semantic_expansion/backends/krea2.py` and `semantic_expansion/vision_header.py`.

```
python -m semantic_expansion.judge.second_labeler run calibration/second-labeler \
  --images <run folders> --model <text encoder file> --tokenizer <tokenizer folder> --output <new folder>
python -m semantic_expansion.judge.second_labeler compare calibration/second-labeler <output folder> agreement.json
```

`run` finds the images by SHA-256 below the given folders, uses local files only, writes `progress.txt` with the time left after every question, and continues after an interruption when the settings are unchanged. `compare` runs from the repository root and needs no GPU.
