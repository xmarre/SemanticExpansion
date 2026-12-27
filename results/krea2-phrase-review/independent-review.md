# Independent review of the two phrase tests

Written by a separate language model without memory of the project, from the raw records. Its scripts are `prompt_level.py` and `label_table.py` beside this file. The adjudication is in [`docs/reviews/phrase-tests-review.md`](../../docs/reviews/phrase-tests-review.md).


Recomputed from raw labels, keys and choices with `prompt_level.py` (statistics) and `label_table.py` (label table; argument `n` adds notes). Run from the repository root with `PYTHONPATH=. python`. I viewed both contact sheets at sheet resolution, not the original PNGs.

**Verdict.** The end-to-end claim (naming a kind behind an open phrase gives more kinds than the plain prompt) holds in this sample. The mechanism claims are too strong. "Semantic selection drives identity diversity" is not isolated: no arm supplies a kind that the encoder did *not* choose. "Neutral" shows that some inserted clauses can move objects, in three of six prompts. It does not show why.

## Ranked findings

| # | Finding | Class |
|---|---|---|
| 1 | **Selection is not isolated.** `pool` differs from `neutral` in naming content of the category, not only in the encoder's choice. A random or listed sibling kind might do as well. | Unsupported assumption |
| 2 | **Image-level p-values are invalid.** The 8/0 place flips are in 3 prompts (2, 3, 3). The prompt-level sign-flip p is 0.125 one-sided, 0.25 two-sided, not 0.0039. | Verified defect, reproducible (`prompt_level.py`) |
| 3 | **"Works" for `pool` vs `neutral` (rater A) rests on one image**, `p5.pool2`: name "Bottle washer", rated no member of the category. B rejects the image as an incoherent hybrid. Without it A has +5 in two prompts: *partly*, as B. | Verified, reproducible |
| 4 | **Concept selection in isolation follows no stated rule.** Taking the first open concepts without a domain used in fresh gives hair tool, ship, *box*, baby animal, decoration, toy. The plan has *coin-operated machine* instead of *box*, passing *fortified place* and *indian dish* too. That prompt supplies finding 3 and 3 of the 8 neutral rescues. It was fixed before the run; I see no sign of intent. | Verified omission; bias a plausible risk |
| 5 | **The neutral bank is not neutral as claimed.** The protocol claims zero "open/full-view cues" and in the same line lists "in view", "as seen". The bank also has "right here", "over there", "near", "close by". The test checks a word list without these. | Verified defect |
| 6 | **"13/18 repeat the exact plain kind" counts null = null.** Three triplets (B: four) have no valid kind in either arm. Real repeats: 10/15 (A), 9/14 (B). | Verified defect |
| 7 | **Rendering 13/13 contains an uninformative success.** "Bulk carrier" is called recognizable in all 6 plain and neutral ship images, by both raters. It counts as novel only because the strings "bulk carrier" and "cargo ship" differ. Corrected: 12/12 and 10/11; still passed. | Verified defect |
| 8 | **Best-case seeds.** Consecutive semantic seeds guarantee three different pool places. Three random seeds give 2.64 different places of 8 on average. | Plausible risk for practical claims |
| 9 | **Blinding cannot be proved from git.** In both runs the hash of the key was first committed together with the key, after the labels. The open-phrase test published it first. | Verified; tampering not suggested |
| 10 | Fresh raters compared images in pass 1 ("identically across all 6 images of s2"), although the protocol says every image alone. | Verified deviation |

## a) Protocol against data

- **Fresh concepts:** the order matches the protocol, and the late change to the bird is disclosed.
- **History:** plans, code and rules of both runs were committed before the labels. The fresh scoring audit was committed with pass 1, before the key. I found no changed rule or label after unblinding. The isolation draft was rewritten after the fresh results: "of its kind" became the bank, and Raw was dropped. This is legitimate.
- **Placement type matters.** Of the `pool − neutral` primary gain, +5 of +6 (A) and +5 of +5 (B) come from "straightforward" prompts. In relational prompts the pool keeps place *less* often than neutral. Fixed in advance, but it favors the pool here.

## b) Headline numbers at prompt level

Verdict arithmetic reproduces. Exact sign-flip tests over prompts:

| Contrast, value | A per prompt | B per prompt | p one-/two-sided, A; B |
|---|---|---|---|
| Fresh pool − plain, all conditions | 1,0,2,0,1,2 | 1,0,1,0,2,1 | .063/.125; same |
| Fresh, conditions ignored | 1,2,2,1,2,2 | 1,1,2,1,3,1 | .016/.031; same |
| Isolation pool − plain, all | 2,0,3,1,0,2 | 2,0,3,2,0,1 | .063/.125; same |
| Isolation pool − neutral, all | 2,0,3,0,0,1 | 2,0,3,0,0,0 | .125/.25; .25/.5 |
| Isolation pool − neutral, ignored | 1,1,3,2,0,1 | 1,1,3,1,0,1 | .031/.063; same |
| Neutral − plain, place | 2,0,0,3,0,3 | same | .125/.25; same |
| **Both runs, pool − plain, all (post hoc)** | +14, 8 up, 0 down | +13, 8 up, 0 down | **.004/.008; same** |

- The pooled end-to-end effect is the strongest result. It is conditional on chosen prompts and shared model raters.
- Prompt 2 (baby animal) gives half of the `pool − neutral` primary gain. Plain and neutral start there at zero because all six images show the same hybrid. Without this prompt: +3 (A), +2 (B).
- "Hybrids halved" is that prompt: three hybrids vanish, one appears elsewhere.

## c) Remaining confounds

- **Semantic and diffusion seed are tied.** Arm contrasts are paired, but choice and noise cannot be separated within the pool.
- **Kind strings decide counts.** In p0, "hot air styler" and "hot air brush" are very similar devices but two kinds. In fresh, B calls the plain overcoats "ambiguous" and a similar pool overcoat "probable", which creates a pool win. The fresh verdict survives a correction.
- **Raters** know the prompt, and pass 2 shows the names. Images can print the name ("Bottle washer").
- **Floor prompts:** p1 fails place 9/9. p4 fails count 9/9 because baskets in the background count, although two stand on the rug. Neither can contribute to the primary value.

## d) What the neutral insertion shows

| Prompt | Plain place failures | Neutral phrases there | Rescued | Pool rescues, same seeds (A/B) |
|---|---:|---|---:|---:|
| p0 | 2 | there in view; that is right here | 2 | 2/2 |
| p1 | 3 | in view; here in view; on hand | 0 | 0/0 |
| p3 | 3 | as seen there; one that is seen here in view; one which is shown there | 3 | 1/2 |
| p5 | 3 | one that is in view; as shown here; which is shown | 3 | 2/2 |

The prompt predicts rescue completely; the wording adds nothing measurable. "In view" fails in p1 and longer forms of it succeed elsewhere. Seven of eight rescues have seen/shown/view, but so do two of three failures. Each phrase occurs once.

| Explanation | State |
|---|---|
| Token positions | Open. Pool has equal counts, yet rescues 5–6 of 8 against 8 of 8. Count alone is not shown to suffice |
| Punctuation, segmentation | Open. Both arms add the same clause |
| Visibility wording | Not *necessary*: names without it rescue too. A contribution is open |
| Object binding | Plausible (left/right flips in p3, p5), untested |
| Category-constrained perturbation | Supported as possible: names rated unusable gave valid birds, a sleigh and a kiosk. No separate control |
| Identity transmission | Supported: names mostly appear only in their own image |
| Better *selection* by the encoder | Open. Needs sibling names chosen at random |

## e) Earlier conclusions of the first team

| Claim | Now |
|---|---|
| Primary gains 5 vs 3 reflect the choice (phrase-images, phrase-open) | **Weakened.** Inserted text alone can raise this value (+2/+3). phrase-images already credited one of its two gains to place |
| `krea2-phrase-ladder.md:57` "The gain in kinds follows the choices of the ladder." | Direction supported with conditions ignored; its primary comparison stays confounded |
| `krea2-phrase-open.md:91` "Construction is settled for now" | **Weakened.** No insertion control existed, and the clause itself changes layout |
| Drawing is a main loss (phrase-images: 2 of 6) | **Limited to those prompts and rare names.** Fresh concepts transmit well |

## f) Overstated claims

| File:line | Quote | Problem |
|---|---|---|
| `docs/results/krea2-phrase-isolation.md:3` | "the two effects separate cleanly" | Raters give different mechanism classes |
| same:5 | "drives all identity diversity and cuts hybrids in half" | Findings 1, 6; one prompt |
| same:6 | "drives all placement rescue"; "p = 0.0039" | Pool rescues 5–6 without neutral text; finding 2 |
| same:45 | "zero specificity/diversity/composition cues" | Finding 5 |
| same:48 | "kept `plain`'s exact visual kind in 13/18" | Finding 6 |
| same:89 | "21/23 (91.3%) novel valid transmission" | 20/22 (90.9%) without bulk carrier; excludes invalid choices, so not a user success rate |
| `docs/experiments/krea2-phrase-isolation.md:35` | "zero … open/full-view cues" | Finding 5 |
| `docs/architecture/selection-assessment.md:5` | "13/18 identical to plain" | Finding 6 |
| `docs/architecture/comfyui-integration-design.md:3` | "Empirical gate … passed" | True for pool vs plain only; B's pool vs neutral is *partly* |

`krea2-phrase-fresh.md` is mostly fair: it names the placement confound. Its McNemar p = 0.0352 has the same dependence fault (prompt level .125/.25).

## Acceptable tradeoffs and opportunities

- **Acceptable:** six prompts for feasibility; strict conditions; the missing image (verdict unchanged).
- **Opportunity 1 (most useful):** add an arm with a random valid sibling kind from a list, and one with the encoder's names shuffled over seeds. This tests selection.
- **Opportunity 2:** cross several neutral wordings, including a flat one, with *each* prompt. Without this, wording stays confounded with prompt.
- **Opportunity 3:** more prompts, fewer draws; random semantic seeds; prompt as the unit; publish the key hash before labels; fix kind synonyms before unblinding.
