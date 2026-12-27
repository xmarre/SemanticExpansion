# The ladder brings new kinds into the images, and the closed phrase loses whole subjects

**Result. Fixed verdict against the plain prompt: *partly*. Different valid kinds with all conditions kept: 4 against 3. Against the earlier path (5): *no clear difference*.** Both image raters agree. The path is not ready for a ComfyUI design.

**Two opposite effects stand behind this number.**

- **More kinds appear:** 8 different valid kinds without the conditions, against 5 for the plain prompt and 6 for the earlier path (second rater 9, 5, 6). Mortar, howitzer, flashlight and satchel are new against the earlier path or the paired plain image.
- **Subjects disappear:** 4 of 15 images show no member of the category. All three spiders are gone, and one scene has no gun at all. In five pairs with the *same* choice and the same diffusion seed, only the closed phrase differs: two of them lose the subject.

15 Turbo images in two starts, no training. The first start stopped at its time limit after 5 images (139 s, slow loading), the second drew the other 10 (105 s). Protocol, fixed before the run: [ladder with a closed phrase](../experiments/krea2-phrase-ladder.md). Five prompts cannot establish general effectiveness.

![Plain prompt, first path, ladder with the phrase closed](../../results/krea2-phrase-ladder/sheet.jpg)

## 1. All values

All 45 images were labeled again together. First rater, second rater in brackets where it differs.

| Value | Plain | First path | Ladder, phrase closed |
|---|---:|---:|---:|
| **Different valid kinds, all conditions kept** | 3 | **5** | 4 |
| Different valid kinds, conditions ignored | 5 | 6 | **8** (9) |
| Images with all five conditions kept | 6 | 8 | 4 |
| Single conditions kept, of 75 | 62 | 64 | 55 (53) |
| Subject is no member of the category | 0 | 0 | **4** |
| Hybrid | 0 (2) | 2 | 2 |
| Images with unintended writing | 0 | 3 | 3 |
| Good quality | 15 | 15 | 13 (14) |

| Selection and transmission | First path | Ladder, phrase closed |
|---|---:|---:|
| Valid choices | 12 of 15 | 12 of 15 |
| Different valid visual kinds chosen | 9 | **12** |
| Valid choices recognizable | 8 of 12 | 6 (5) of 12 |
| Valid choices that the paired plain image does not show | 6 | 9 (8) |
| Of these, recognizable | 2 | **5** (3) |

- **Writing** appears only on the lamps, in both paths and never in the plain images. The choices *Camping lantern* and *Lantern* cause a label such as *Camping*.
- **Two prompts could not count in any arm.** All hut images show four mugs and the lamp on the wrong side. No fish is a clear deep-sea kind.
- The howitzer looks like a gun of about 1900, so its condition "before motor vehicles" is only partly kept.

## 2. What the closed phrase does

Exploratory, five pairs with identical tokens of the choice and the same diffusion seed:

| Choice | Phrase open | Phrase closed |
|---|---|---|
| Camping lantern | lantern | lantern |
| Cannnon (misspelled) | cannon, all conditions | **no gun in the image** |
| Leather laptop bag | satchel | messenger bag |
| Ctenidae | spider, all conditions | **a frog** |
| Goblin shark | general shark | general shark |

A sixth pair, *Lycosa sp.*, differs only by a period: spider with the open phrase, an insect with the closed one.

- **The phrase carries the category when the name is weak.** Scientific and misspelled names do not hold the subject alone. The [replaced phrase](krea2-phrase-control.md) showed the same with *Ctenidae*.
- **No pair gains from the closed phrase.** This does not overturn the earlier gain with [masked category rows](krea2-mask-images.md): there the names were common words, supplied by hand. It limits that finding to names that carry their category themselves.
- **The gain in kinds follows the choices of the ladder.** Whether they also appear with the phrase open is not tested.

## 3. Choices

- Depths 0 to 3 occur 4, 4, 4 and 3 times. No answer was unfinished, so no fallback was used. One ladder step for the spider was unfinished and excluded nothing.
- All 15 choices repeat in the reverse order with empty memories, each computed alone. Seed independence from batch size follows from this rule, not from a test of batches.
- **An exclusion is a request, no guarantee:** one seed answered *Leather satchel* although it was excluded.
- Three choices are not valid: *Leather laptop bag* (too general), *Schizocosa ocularis* and *Glowing eelpout* (not known as kinds). They were drawn and counted as they are.
- Cost: 0.4 s for a first choice with its ladder steps (0.1 to 0.7), 0.16 s for the next seed.

## 4. A bounded pool instead of all earlier answers

From saved text answers only. The rule "exclude all earlier answers" gives the most kinds, but its cost grows with the seed number. **A pool of fixed size keeps the gain at a bounded cost:** the first *n* answers of that rule are computed once for a prompt, in a fixed order, and the semantic seed picks one of them.

| Rule | Valid | Different valid kinds, all answers | Expected in 3 draws |
|---|---:|---:|---:|
| Nothing excluded | 53% | 2.6 of 16 | 1.1 |
| Ladder | 57% | 4.8 of 16 | 1.5 |
| Pool of 4 | 65% | 2.6 of 4 | 2.0 |
| **Pool of 8** | 62% | 4.2 of 8 | **1.8** |
| Pool of 16 | 61% | 7.0 of 16 | 1.8 |

The last column assumes three different entries, as consecutive seeds give in a fixed permutation.

- **Recommended for later: a pool of 8.** It needs eight short answers once for a prompt, about 1.5 s by the measured times, and a lookup for every further seed. The ladder needs up to three answers and one more for each seed.
- The pool is a function of prompt, model and settings only. It is rebuilt with the same result after a restart, so the cache serves speed and not correctness. A change of model, precision or prompt must rebuild it.
- **Limits:** the hunting spider does not profit (25% valid with 8). A pool caps the number of kinds. The pool holds names made by the encoder at runtime, so it is a discrete internal choice and no external list. These numbers come from the same five prompts that led to the idea.

## 5. Assessment

1. **The choice has improved, the construction has become worse.** The ladder should stay, the closed phrase should go.
2. **Transmission of rare names stays a limit.** Goblin shark, eelpout and hatchetfish are not drawn as such, as in the [control with short prompts](krea2-phrase-control.md).
3. **No ComfyUI design yet.** The primary value has not passed the plain prompt clearly in any run.

**Kept as a later diagnostic, not run:** for valid names that fail even alone, the name together with a short description of its visible marks. It would separate a name that Krea 2 does not understand from a shape that it cannot draw.

## 6. One recommendation

**Done, see [the ladder with an open phrase](krea2-phrase-open.md). 10 Turbo images, at most 2.5 GPU minutes, no training: the same ladder choices with the phrase left open.** Five of the 15 images exist already, because choice, seed and construction are identical. This separates the two changes of this run.

| Outcome | Next step |
|---|---|
| More kinds with all conditions in at least three prompts | Fresh prompts with a pool of 8, then the ComfyUI design |
| Kinds appear, but conditions fail | Prompts and conditions limit the value, not the choice |
| The new kinds vanish with the phrase open | The category words suppress them, so a partly lowered weight of the phrase is next |

The choices and most effects are known already, so a gain on these prompts is no confirmation. Fresh prompts must follow.

## Limits

- Five prompts, three seeds, one text encoder in 8-bit precision. A difference of one kind shows nothing certain.
- The raters are independent language models and worked without the key. Labels were published first. Excerpts of project records can reach a rater at its start, and the raters were told to ignore them.
- The text answers for these seeds were published before the protocol was written. The rule for the seeds is older.

## Files

`results/krea2-phrase-ladder/`: choices, records of both starts (`rest/` holds the second), labels of both raters, keys and hashes, `score.json`, `score-second.json`, `pairs.py`, `pool.py`, contact sheet. The original images are kept locally. Code: `semantic_expansion/slots/phrase_ladder.py`.
