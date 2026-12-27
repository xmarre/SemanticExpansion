# Does the gap extend beyond `tropical plants`?

Evidence class: empirical result, one further category and one further wording on Krea 2 Turbo. Rules and label levels were fixed before labels existed ([protocol](../experiments/krea2-baseline.md#second-category-and-second-wording)).

**Result.** The pattern repeats, but the fixed rules give no full verdict for either part. Turbo draws 13 of 16 landforms by name, and `a natural landform` shows none of these 13 in 24 images. `plants of the tropics` shows 2 of 18 plants that Turbo draws by name when only confirmed labels count, and 4 of 19 when probable labels count too. Both readings have equal rank ([human check](human-label-check.md)).

## Setup

80 Turbo images with the settings of the [first test](krea2-gap-check.md): 24 for `a natural landform`, 32 for `a natural landform, <name>` (16 concepts, 2 seeds) and 24 for `plants of the tropics`. Generic seeds are 16 to 39. No sample failed. One vision model labeled the shuffled images by [written criteria](../visual-labeling.md), without prompts. It knew the design of the test. Data: `results/krea2-second-gap-check/`.

## Landforms

| Reading | Drawn by name | Of these, shown by `a natural landform` | Verdict of the fixed rule |
|---|---|---|---|
| Confirmed | 13 of 16 | 0 | Not testable: no confirmed listed landform in 24 images, 10 needed |
| Confirmed or probable | 13 of 16 | 1, sea cave in one image | Not testable |
| Upper limit, any uncertain form | 13 of 16 | 2 | none |

- **The default is narrow in another way.** 24 images show small streams, tide pools and low rocky or grassy shores. None shows a volcano, canyon, desert, glacier or waterfall. One illustration shows a probable sea cave.
- **The rule measures concentration within the list, and here nothing falls in the list.** Its missing verdict is not evidence against a gap. The direct finding stands: each of the 13 landforms is accessible by name and absent from 24 generic images (at most 11.7% each, one-sided 95% bound).
- **Not drawn by name:** geyser (a hot spring without a jet), fjord (only one steep side) and oxbow lake (no river beside it).
- **A name replaces the scene.** The named landforms appear without the stream and shore scenery of the generic images. With `tropical plants`, a name mostly adds its plant to the default scene.
- **Second instrument.** The [identity judge](krea2-second-gap-check-judge.md) sees no prompts. For all 16 landforms, both named images score higher than all 24 generic images. This shows that each name has an effect, and not that each landform is drawn correctly: geyser and oxbow lake also separate. In generic landform images the judge also gives false names, mostly hot spring, so its verdicts are not a coverage count.
- **An alternative cause:** the model may read `a natural landform` as a vague request for natural ground, and not as a category with kinds. Then the gap comes from how the phrase is understood, and not only from a preference among its members. This test cannot separate the two.

## Second wording for plants

| Reading | Drawn by name in the first test | Shown by `plants of the tropics` | Even spread would show | Verdict of the fixed rule |
|---|---|---|---|---|
| Confirmed | 18 | 2, Monstera and banana | not computed | Not testable: 5 confirmed labels, 10 needed |
| Confirmed or probable | 19 | 4, with Calathea and croton | 8.0, at least 6 in 97.5% | Gap supported |
| Upper limit, any uncertain form | 18 | 8 | no verdict | none |

- The two readings have equal rank and do not give the same verdict: the confirmed one has too few labels, and the other supports the gap with exactly 10 labels, the minimum. So this part is **not** a robust confirmation by the protocol, and it is one of the two weakest gap results. In no reading does the second wording show at least half of the plants, so nothing suggests that the gap belongs to the words `tropical plants` alone.
- **Both wordings together** show 2 of 18 plants in 48 images when confirmed, and 4 of 19 when probable ones count.
- **The mix shifts, the scene mostly stays.** An undecided banana-like plant is in 20 of 24 images, and two others show a confirmed banana. Red ti plants (17 of 24 at any level) and patterned foliage become more frequent, Monstera becomes rarer (3 of 24 confirmed, against 14 of 24).
- Orchid, bromeliad, hibiscus, bougainvillea, papaya, cacao, lantana and Anthurium are absent at every level in both wordings, 48 images in total (at most 6.1% each, if both wordings are pooled).

## Consequences

- Capabilities that a name reaches and a generic prompt leaves out occur in two unrelated domains. A mechanism that only repairs plant prompts would miss part of the problem.
- The two defaults differ. Plants repeat one assemblage of a few kinds. Landforms fall into modest scenery outside the list. A mechanism needs a test on both.
- The minimum of 10 labels makes the rule blind to the most extreme case, a default that shows nothing from the list. Future tests should fix a separate rule for that case in advance. The rule was not changed here.

## Limits

One model variant, scaled FP8 text encoder, two seeds per name, labels from one model. A person checked 30 selected images ([human check](human-label-check.md)): all 15 confirmed and all 3 absent labels agree, and the person also saw the concept in 4 of 4 probable and 3 of 8 ambiguous cases. These images cover all tests together and are too few for an error rate. Close views of one landform can reveal a named prompt to the labeler. An even spread is a reference and not a target.
