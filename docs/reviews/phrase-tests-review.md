# Review of the fresh-prompt and insertion tests, and what they change

**Conclusion. The practical result holds: a kind that the frozen encoder names behind an open phrase gives Krea 2 Turbo more different valid kinds than the plain prompt. Over 12 fresh prompts, with all conditions kept, 8 prompts gain and none loses (+14 and +13 kinds for the two raters). The explanation given for it was too strong.** The tests do not show that the *encoder's choice* is better than any other valid name, and the gain in placement rests on three prompts.

Reviewed: [six fresh concepts](../results/krea2-phrase-fresh.md), [its audit](../results/krea2-phrase-fresh-mechanism-audit.md), [three-arm test](../results/krea2-phrase-isolation.md). Method: values recomputed from raw labels and keys, one [independent review](../../results/krea2-phrase-review/independent-review.md) without knowledge of the project, contact sheets, code of the tested method. No new images. The fixed verdicts stay as published.

## 1. What holds

| Contrast, kinds with all conditions | Rater A, by prompt | Rater B, by prompt | Exact sign-flip test over prompts, two-sided |
|---|---|---|---|
| Fresh: pool − plain | 1 0 2 0 1 2 | 1 0 1 0 2 1 | 0.125 |
| Three arms: pool − plain | 2 0 3 1 0 2 | 2 0 3 2 0 1 | 0.125 |
| **Both together** (formed after the results) | **+14** | **+13** | **0.008** |
| Three arms: pool − neutral | 2 0 3 0 0 1 | 2 0 3 0 0 0 | 0.25 / 0.5 |
| The same, conditions ignored | 1 1 3 2 0 1 | 1 1 3 1 0 1 | 0.063 |

- Records, plans, code and verdicts agree. No rule or label changed after a key was opened.
- The missing image `p5.pool3` changes no verdict. It adds nothing to the pool, so the count can only be too low.
- Names mostly appear only in their own image, so the identity is transmitted. Of valid names that no plain image shows, 20 of 22 are recognizable for each rater, after one uninformative case is taken out.
- The hash of the image key of the fresh test was printed by the runner before any label existed. For the three-arm test the repository shows hash and key only together, after the labels. This is a gap in the proof and no sign of a fault.

## 2. Corrections

| Published statement | Correction |
|---|---|
| Placement 7 → 15 of 18, p = 0.0039 (and 0.0352, 0.0313, 0.0156 elsewhere) | These tests treat images of one prompt as independent. All 8 changes lie in 3 of 6 prompts (2, 3, 3). Over prompts: **p = 0.25** two-sided |
| "Semantic selection drives all identity diversity" | The pool differs from the neutral text in *naming a kind*. No arm names a kind that the encoder did not choose. Supported: naming a kind works. Open: whether the encoder chooses well |
| "The two effects separate cleanly" | The raters give two different mechanism classes. *Works* for rater A depends on one image, "Bottle washer", which is no valid name |
| "Neutral drives all placement rescue" | Names of the pool rescue 5 (A) and 6 (B) of the same 8 images |
| Neutral repeats the plain kind in 13 of 18 | Images without any valid kind were counted as equal. Real repeats: 10 of 15 (A), 9 of 14 (B) |
| Neutral texts have no cues of view | The bank contains "in view", "in sight", "as seen", "right here" |
| Hybrids cut in half | Three hybrids of one prompt (*a baby animal*) disappear, one appears elsewhere |
| Rendering 13 of 13 | "Bulk carrier" is also recognized in all six plain and neutral ship images. Without it 12 of 12 (A) and 10 of 11 (B), still *passed* |
| Six concepts of the three-arm test | No rule for the choice was stated. *A box* was passed over, *a coin-operated machine* taken. Fixed before the run |
| `comfyui_ref` implements the tested method | Its instruction, exclusion text and noise were different. **Fixed**, with a test against the plans |

## 3. What the neutral insertion shows

| Prompt | Plain images with wrong place | Rescued by neutral text | Rescued by a name |
|---|---:|---:|---:|
| Hair styling tool | 2 | 2 | 2 |
| Ship | 3 | 0 | 0 |
| Holiday decoration | 3 | 3 | 1 (A), 2 (B) |
| Coin-operated machine | 3 | 3 | 2 |

The prompt predicts the rescue, and the wording does not: "in view" fails for the ship and appears in rescued images elsewhere. Every text was used once, so wording and prompt cannot be separated.

| Explanation | State |
|---|---|
| Added tokens move the positions | Open. Equal counts, but names rescue less often. The count alone is not sufficient |
| Commas and a closed phrase | Open. All added texts have them |
| Words of visibility | Not necessary, because names without them rescue too. A contribution is possible |
| Better binding of the object to its place | Plausible: 6 of 8 rescues are a corrected left or right. Not tested directly |
| Shift within the category | Possible: unusable names gave valid birds and a sleigh |
| Transmission of a named kind | Supported |

**Placement is a separate opportunity.** Three prompts are too few for a feature. Neutral text also lowered the number of kinds (6 and 7 against 8), so it is no part of semantic expansion.

## 4. Limits for real use

- **Random seeds were never tested in these images.** All tests used three semantic seeds in a row, which always take three different entries. From the saved labels of the 12 prompts, for valid kinds chosen (text, rater A / B):

| Seeds | 3 images | 8 images | 16 images |
|---|---:|---:|---:|
| In a row, pool of 8 | 1.8 / 1.7 | 4.5 / 4.3 | 4.5 / 4.3 |
| Random, pool of 8 | 1.6 / 1.5 | 3.0 / 2.9 | 4.0 / 3.8 |

- **About 40% of the candidates are not valid** (61% and 58% valid). In the tests 90% of the new valid names were drawn, so the choice is now the larger loss.
- Semantic and diffusion seed changed together inside each arm. The pairs separate the arms, but no image shows two choices with the same diffusion noise in these two tests.
- Two prompts failed one condition in all images, so they could not add to the primary value.
- Raters are language models that read the prompt. Some images print the name ("Bottle washer").

**First evidence from the node itself.** A [blind review of 27 node images](../results/krea2-node-campaign-visual.md) recognizes 19 of 26 chosen names exactly. Fifteen of 23 expanded images meet every condition.

- Most images share diffusion seed 42. Different semantic seeds change birds, chairs and vessels there, so the choice alone changes the kind at fixed noise.
- Four images use large random seeds with independent blocks: three exact names and one mismatch. This is no test of coverage with random seeds.
- Four of 26 names do not fit the phrase. Three of nine plant images repeat the kind of the plain image.
- One rater, not fully blind, one plain image for each scene and no neutral arm. The set shows steering. It does not show more variety than ordinary diffusion seeds give. The next section has such a comparison.

## 5. The check of the hardened node

Evidence: [README](../../results/krea2-node-hardening/README.md), 30 images and 265 names. 26 images were labeled blind, and four more at 2048x2048 were compared openly. All counts below were recomputed from the frozen labels.

**Images.** Three new scenes, two marked phrases each, four diffusion seeds. Plain and expanded images share the diffusion seed.

| 12 images in each arm | Plain | Expanded |
|---|---:|---:|
| Different kinds, confirmed only | 3 | 17 |
| Confirmed and probable | 6 | 20 |
| Ambiguous ones too | 12 | 23 |
| Conditions met / failed / unclear, of 48 | 43 / 4 / 1 | 45 / 3 / 0 |
| Images that meet all four conditions | 7 | 9 |

- **This is the first node evidence against ordinary seed variation.** All six phrases gain at the main level. They come from three scenes and one rater, so this is a direction and no rate.
- The size of the gain depends on the certainty level. The rater could not name the kinds of many plain shrubs, birds and appliances, and such images count as no kind.
- *Different kinds* does not mean *valid kinds*. One of the 20 is a sparrowhawk for "a small bird". One is a strudel where the chosen name was "Lavash pastry".
- The 96 conditions are 24 images of 1024x1024 with four conditions each. The rater judged 104, because two images of 2048x2048 are added. Those have 7 met and 1 unclear.
- 19 of 24 chosen names appear: 15 confirmed, 3 probable, 1 ambiguous. The match was made by the author of the check, a language model that knew the names. It is not blind.
- The conditions show no loss. They show no gain either: every failure is the same left-right error in one scene.
- There is no arm with inserted text and no arm with another valid name. The gain is therefore *naming a kind*, as in the earlier tests.

**Random semantic seeds.** 12 prompts, the same 8 random seeds for both modes, names rated without the mode.

| Rule | Valid draws | Different valid kinds in 8 images | Time for a new seed |
|---|---:|---:|---:|
| One fixed pool (expected from its entries) | 64% | 3.3 | 0 after the pool |
| `anchored`: list *s* mod 8, one answer with noise from the whole seed | 69 of 96 (72%) | 4.2 | 0.24 s |
| `independent_blocks` | 73 of 96 (76%) | 4.6 | 0.92 s |

- Both rules beat the fixed pool: +0.9 and +1.3 kinds, two-sided sign-flip tests over prompts p = 0.02 and 0.01.
- Between the two rules, `independent_blocks` has 0.4 more kinds (95% interval about −0.5 to 1.4, p = 0.46) and 4 more valid draws (p = 0.61). **No difference is shown, and equality is not shown.** A disadvantage of more than one kind is still possible.
- So `anchored` is the reasonable choice for speed, and `independent_blocks` stays the choice for the widest range. Only 8 images for each prompt were tested. With many more images `anchored` has the same eight exclusion lists again, so its variety may level off earlier.
- 175 of 265 valid *names* is no validity of any mode. The list holds each name once and mixes all modes and six more phrases.
- The times are means of 96 draws. The medians are 0.19 s and 0.89 s.

**Large images.** At 2048x2048 with 8 steps, ripple patterns appear with and without expansion, so the expansion is not needed for them. With 12 steps and a higher lock sigma they mostly disappear in both. The expanded face in the background is more blurred at 8 steps. This is one scene and one seed, so a small added loss of quality is not excluded.

**The node and the tested method.** 63 of 96 saved answers repeat exactly, and 5 of 12 pools completely. Method, tokens and noise are equal, but the numbers of the encoder pass differ slightly. Earlier image results therefore support the method, and not each stored name.

## 6. The earlier conclusions of this project

| Earlier conclusion | Now |
|---|---|
| Gains of the first path and the ladder came from the choice | **Weakened** for the primary value, because inserted text alone adds 2 to 3 kinds with all conditions. With conditions ignored the direction stays |
| "Construction is settled" (phrase, comma, name, phrase open) | **Too strong.** No insertion control existed. The construction works, but its commas may change the layout |
| Krea 2 often does not draw chosen kinds (2 of 6) | **Limited** to rare species and old prompts. Fresh concepts: 20 of 22 |
| Closing the phrase loses the subject | **Stands.** Keep the phrase open |
| Copied names of continuous selectors fail, no trained selector transfers to unseen categories | **Stands.** Nothing in the new data touches it |
| Failed images prove missing knowledge | Never supported, still not |
| Greedy answers are safer than sampled ones | **Not supported.** With earlier answers excluded, the strongest answers are valid in 9 of 15 cases and sampled ones in 11 of 15 (five old prompts). A lower temperature is no obvious repair |

## 7. The system model

| Bottleneck at the start | State |
|---|---|
| Does the image model know the kinds? | Resolved for common kinds |
| Transmission of a known kind | Resolved with direct token ids behind an open phrase |
| Selection from a generic prompt | Resolved for use, through *token* selection inside the encoder. Not resolved for the original aim without vocabulary |
| **New: validity of the candidates** | The largest measured loss |
| **New: random seeds** | Mostly resolved in text: one answer for each new seed gives more kinds than a fixed pool. Many images for one prompt are not tested |

- **Obsolete limits:** a fixed number of added rows, trained constructors as a condition for use, tests on Raw.
- **No better architecture has become feasible.** Slots, flows and translators still lack transfer. An adapter would need to beat 90% transmission and 60% validity. The labeled candidates could later serve as its training signal.
- **Unnecessary restriction in the first version of the node:** all marked phrases shared one entry number, so two phrases reached 8 of 64 combinations.

## 8. What is worth doing next

1. **Better candidates.** About 30% of the draws are still not valid, and this is now the largest loss. Validity depends strongly on the phrase: 2 of 8 names for "a kitchen appliance", 8 of 8 for "a road vehicle". The saved and labeled names of all tests allow a first analysis without new images: which phrases fail, and at which place of the exclusion list.
2. **Is the encoder's choice better than any valid name?** Same insertion, names shuffled between seeds or taken from a list of siblings, more prompts and fewer images for each. It matters for the scientific claim, and not for the use of the node.
3. **Placement.** Several neutral texts, also a flat one, crossed with every prompt. Only with a direct interest in this feature.

A check of answers by probability is not recommended: no score separates valid from wrong names well enough. Rejecting exact repeats is justified (4 of 48 in the three-arm test).

## Files

`results/krea2-phrase-review/`: `independent-review.md`, `prompt_level.py` (tests over prompts), `label_table.py`, `seeds.py` (seeds in a row against random seeds), `heat.py` (strongest against sampled answers).

`results/krea2-node-hardening/`: runner, names, frozen labels, key, sheet and scores of the node check.
