# Independent visual review of the ComfyUI node campaign

Date: 2026-12-26. Images: the 27 Turbo pictures (1024x1024) of the node campaign, 4 ordinary and 23 expanded,
across 4 scenes. No new pictures were generated for this review.

## Result

The node visibly steers the picture to the kind it chose. The main limits are the candidate names and small slips in
the rest of the scene. This set cannot show that the node beats ordinary seed variation: it has one ordinary picture
per scene and no neutral-insertion arm.

| Blind label against the chosen name | Phrases (26) |
|---|---|
| exact | 19 |
| compatible (hermit thrush read as hermit/Swainson's type; lidded clay pot read as lidded bowl) | 2 |
| mismatch (Haworthia cooperi drawn as a zebra haworthia; gravy boat drawn as a round creamer) | 2 |
| unscorable (Curassowea, Etagere chair, Swamp Rose) | 3 |

| Scene | Expanded pictures | Kinds among them (rater's groups) | Every scene condition met | Ordinary picture |
|---|---|---|---|---|
| tropical plants | 9 | 6 | 7, other 2 unclear | bird of paradise, all met |
| a bird | 8 | 8 | 5, 2 failed, 1 unclear | unidentifiable brown songbird, all met |
| a chair | 3 | 3 | 0 (2 if the paperback is left out) | upholstered armchair, paperback failed |
| ceramic vessel + fruit | 3 | 3 vessels, 3 fruits | 3 | bottle vase + apple, all met |

## Answers to the review questions

- **Recognisable identities.** Yes for birds, and for most plants, chairs and vessels. The rater named rafflesia,
  ladder-back chair, incense burner and black-capped chickadee without a hint.
- **Meaningful variation.** The subject changes kind, and the scene stays nearly fixed at one diffusion seed. In the plant
  scene only the potted plant changes. The background keeps monstera, palm and large paddle leaves. Three of nine
  expanded plant pictures (p01, p10, p11) show the same bird of paradise as the ordinary picture, so their expansion had
  no visible effect on the kind. Two of those were given that name, and one was given an invented name (Curassowea).
- **Unwanted text.** None. The only writing is illegible print on the book pages.
- **Dominance.** The rater marked all 27 pictures "balanced". p16 is the exception in layout: the chosen plant moves the
  camera close to the pot.
- **Other subjects and attributes.** Mostly kept. Failures: three pink flowers (p19), more than two (p07), possibly a third
  (p25), and a second chair (p05). The hardback instead of a paperback occurs in all four chair pictures, the ordinary one
  included, so the node did not cause it.
- **Several expansions together.** No merging or clash in the three pictures with two expansions. The cherry (p18) is as
  large as an apple and single, although the chosen name was plural.
- **Superficial variation.** Limited to the bird-of-paradise repeats above and the two apples (p13, p27).
- **Unexpected value.** Rare kinds in an otherwise unchanged scene, such as the potted rafflesia (p26) and the pierced
  incense burner (p18), are the most interesting pictures. Changing one subject while the scene holds still looks useful
  as a control of its own.
- **Quality.** Mean 4.6 of 5 over the 23 expanded pictures and 4.5 over the 4 ordinary ones. Flaws: mismatched or orange
  legs on both warblers, a broken stretcher on one chair (p03), and a dot pattern in the glass of the two-stage picture (p24).

## Candidate names are the weak point

Four of the 26 choices do not fit their phrase. "Curassowea" and "Etagere chair" were not recognised as real kinds.
Haworthia and swamp rose are real plants but not tropical ones. The pictures still look valid, because the
model apparently falls back on the category, but the reported name is then wrong for the user.

## Method and limits

One vision-capable language-model agent rated copies with random ids and no metadata, using `questions.md`. The labels
were hashed before the campaign record was opened (`frozen.txt`). `comparison-rules.md` was written while the rating was
under way and before any label was seen. The match outcomes were then assigned by the reviewer, who knew the chosen names.

- The rating was not fully blind. The rater reported seeing the project name and that it concerned varied generated
  pictures. It had no arm, seed, chosen name or earlier result.
- One rater, no second pass. Species-level names marked "probable" are less certain.
- "Exact" includes six phrases that the rater marked only probable: two bird-of-paradise pictures, the
  black-throated green warbler, the kingbird, the yellow warbler and the cherry.
- p12 and p24 share a chosen name, and most pictures share diffusion seed 42, so the 26 phrases are not independent.
- Differences in condition failures between expanded and ordinary pictures cannot be tested with four ordinary pictures.

Files, in `results/krea2-node-campaign-visual/`: `labels.json`, `sets.json` (frozen labels), `comparison.json` (join with chosen names, seeds and source hashes),
[`sheet.jpg`](../../results/krea2-node-campaign-visual/sheet.jpg) (all pictures with blind label and chosen name), `items.json`, `questions.md`, `comparison-rules.md`, `frozen.txt`, `build_record.py`.
