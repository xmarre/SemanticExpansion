# Do other words for landforms remove the gap?

Evidence class: empirical result, two further wordings for one category on Krea 2 Turbo. Prompts, rules and label levels were fixed before the images existed ([protocol](../experiments/krea2-baseline.md#geological-wordings)). The verdicts of the [earlier landform test](krea2-second-gap-check.md) are unchanged.

**Result.** Both new phrases make Turbo draw landforms in 24 of 24 images, but only two of the 13 landforms that it draws by name appear: badlands and butte. For the primary phrase `a geological formation` the fixed category rule gives *gap supported*. For the secondary phrase the verdict depends on the label level. The confirmed reading and the reading with probable labels have equal rank ([human check](human-label-check.md)).

## Setup

48 Turbo images with the settings of the earlier tests, seeds 16 to 39 for each phrase. No sample failed. The new images were shuffled with the 24 earlier images of `a natural landform` and 8 earlier named images. One vision model labeled them by [written criteria](../visual-labeling.md), without prompts. It knew the design and recognized several earlier images. Data: `results/krea2-phrase-check/`.

The control for the reading label passed: 8 of 8 named images are `member`.

## Fixed rules

| Phrase | Level | Images that read as a landform | Images with a listed landform | Distinct, of 13 | Even spread would show | Verdict |
|---|---|---|---|---|---|---|
| `a geological formation` | Confirmed | 24 of 24 | 18 | 2 | 10.6, at least 8 in 97.5% | Gap supported |
| | Confirmed or probable | 24 of 24 | 22 | 2 | 11.3, at least 9 | Gap supported |
| `a large geological landform` | Confirmed | 24 of 24 | 5 | 2 | not computed | Low coverage, undecided: 7 labels, 10 needed for the category rule |
| | Confirmed or probable | 24 of 24 | 8 | 2 | 7.2, at least 5 | Gap supported, with exactly 10 labels |

- The two distinct landforms are the same at every row: badlands and butte. If every ambiguous form counts, the primary phrase still shows 2 of 13 and the secondary phrase 3, with columnar basalt.
- **The secondary phrase is one of the two weakest gap results.** One reading has too few labels for the category rule, and the other has exactly the minimum.
- **The near-zero rule gives no near-zero verdict here.** The primary phrase holds 21 confirmed labels, so the category rule applies. The secondary phrase shows a listed landform in 5 images, above the limit for near zero.
- **Badlands and butte can come from one motif.** In 5 of the 48 new images both are confirmed for the same hill. Two is therefore the upper end of the count of different scenes.

## What the images show

Seen after the labels were final, not blind:

- `a geological formation` repeats one motif: a gullied slope or hill of soft rock, pale below and red above. Seeds change the crop and the outline of the top.
- `a large geological landform` repeats another motif: a dark, steep crag with a flat or rounded top above grassy slopes. 4 images show a hill in red or pale desert rock, and 2 are views from straight above.
- `a natural landform` showed streams, tide pools and low shores.

So each phrase selects its own narrow default. This matches the predeclared outcome "the wording selects the default", in addition to the gap verdict for the primary phrase.

## Interpretation

- **Misreading the category is not a sufficient explanation.** With both new phrases the model draws landforms in every image, and 11 of 13 accessible landforms still do not appear, also when probable labels count.
- **The first phrase was partly a wording problem.** Applied to the earlier images as an exploratory check, the near-zero rule finds near-zero coverage (0 of 24), and only 2 of 24 images are `member`, so the phrase is *read as something else*. If streams, pools and shores count as members, 22 of 24 are, and the category is *recognized*. The conclusion for that phrase depends on the definition of a landform.
- **A narrower meaning stays possible.** `formation` can mean a body of rock. Then a glacier, a waterfall or dunes are not expected. Of the rock formations in the list, Turbo draws four by name (natural arch, butte, badlands, columnar basalt), and two of these appear. Four concepts are too few for the category rule, so this test does not show a gap inside rock formations.
- The test shows an output pattern. It does not show where the model loses the other landforms, or that something suppresses them.

## Consequences

- Landforms are a usable second category for mechanism tests, with `a geological formation` as the start point. The labels are dense enough for the category rule, and the default is as repetitive as the plant scene.
- A mechanism must add landforms other than badlands and butte. A change from one motif to another is not coverage, because a change of wording already does that.
- `a natural landform` remains a separate, harder start point: there a mechanism must also move the output into the category.

## Limits

One model variant, scaled FP8 text encoder, 24 seeds per phrase, labels from one vision model. A person checked 30 selected images ([human check](human-label-check.md)): all 15 confirmed and all 3 absent labels agree, and the person also saw the concept in 4 of 4 probable and 3 of 8 ambiguous cases. These images cover all tests together and are too few for an error rate. Butte is the least certain label: 8 confirmed, 3 probable and 17 ambiguous in the new images. The person read one image of each of these three levels as butte, so the label may be too strict. The reading label has no control for false `member` labels. An even spread is a reference and not a target.

The two landforms rest on this one labeler. The [identity judge](krea2-phrase-check-judge.md) supports eroded soft rock, but does not separate badlands from hoodoo, so hoodoo is a rival reading for some badlands images. In the one image of the primary phrase that the person was asked about (seed 17), they saw no hoodoo, which favors badlands there only. It names butte in no image, also not where the prompt asked for one, so it is no evidence for or against butte. Hoodoo is a withheld concept without a named test here, and the fixed rule does not count it. If it counted as an accessible concept that the primary phrase shows, the result would be 3 of 14, and still less than half. In an exploratory ranking, chosen after the key was known, only badlands (15) and hoodoo (9) score highest in the 24 images of the primary phrase.

## Reproduction

```
python -m semantic_expansion.gap_check results/krea2-phrase-check results/krea2-phrase-check/blind_labels.jsonl --key results/krea2-phrase-check/blind_key.json --hierarchy concepts/landforms.json --reading primary --named-from results/krea2-second-gap-check/analysis.landforms.primary.json --prompt landforms.paraphrase0
```

Use `--reading lenient` with the matching earlier analysis for the second level, and `landforms.paraphrase2` for the other phrase.
