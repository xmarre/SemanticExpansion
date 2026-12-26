# The open phrase brings every lost subject back. The ladder adds kinds, but no clear gain with all conditions

**Result, over 15 pairs with the same choice and seed: opening the phrase recovers 4 of 4 lost subjects and loses none.** All four have weak names, scientific or misspelled. One strong name pays for it: the mortar becomes a mixed gun. Both image raters agree on these points.

**The ladder with an open phrase is the best path so far, but not a clear success.** Different valid kinds with all conditions kept: 5 against 3 for the plain prompt and 5 for the first path. The fixed verdict against the plain prompt is *partly*. The second rater counts 6, 3 and 5, which would be *works*. The first rater decides by the protocol.

10 new Turbo images, 74 s of 150 s with loading, no training. A start before this one drew nothing, because its time check stopped it after 104 s. Protocol, fixed before the run: [open phrase](../experiments/krea2-phrase-open.md). These five prompts have been evaluated several times, so the result explains and does not confirm.

![First path; ladder with closed phrase; ladder with open phrase](../../results/krea2-phrase-open/sheet.jpg)

## 1. All values

All 55 images were labeled again together. First rater, second rater in brackets where it differs.

| Value | Plain | First path | Ladder, closed | **Ladder, open** |
|---|---:|---:|---:|---:|
| **Different valid kinds, all conditions kept** | 3 | 5 | 3 (5) | **5 (6)** |
| Different valid kinds, conditions ignored | 5 (4) | 6 (5) | 6 (7) | **8** |
| Images with all five conditions kept | 6 | 8 | 3 (5) | 7 (8) |
| Single conditions kept, of 75 | 62 | 64 | 54 (56) | 63 (64) |
| Subject is no member of the category | 0 | 0 | 4 | 0 |
| Valid choices, of 15 | – | 12 | 12 | 12 |
| Valid choices recognizable, of 12 | – | 7 (9) | 6 | 7 (9) |
| New ones: valid, not in the paired plain image | – | 1 of 6 (4 of 7) | 5 (4) of 9 | 4 (6) of 9 |
| Hybrid | 0 (3) | 2 (4) | 3 | 3 (4) |
| Images with unintended writing | 1 | 3 | 3 | 2 |
| Good quality | 15 | 15 (14) | 14 (13) | 15 (12) |

**The noise of the labels is as large as some differences.** The same 15 images with the closed phrase got 4 and 4 as primary value in the last test, now 3 and 5. A difference of one or two kinds therefore shows nothing certain.

## 2. The mask: same choice, same seed, 15 pairs

| Closed to open | Weak names (4) | Other names (11) |
|---|---:|---:|
| Subject recovered / lost | **4** / 0 | 0 / 0 |
| Own choice newly recognizable | 2 (3) | 0 (1) |
| Own choice no longer recognizable | 0 | **1** (mortar) |
| Conditions gained / lost | 7 / 0 | 2 (1) / 0 |

- **Scientific and misspelled names need the phrase.** *Ctenidae*, *Schizocosa ocularis* and *Lycosa sp.* are spiders again, and *Cannnon* is a cannon. But all three spiders look like the plain wolf spider: the subject returns, and no new kind.
- **Strong names mostly do not care.** Flashlight, howitzer, tote and satchel are the same kinds with both forms. Only the mortar is weakened toward the ordinary field gun.
- **Rare fish fail in both forms**, so the phrase does not suppress them. This agrees with the [short prompts](krea2-phrase-control.md).

## 3. The choice: same construction, both with an open phrase

- Different kinds without the conditions rise from 6 to 8 (second rater 5 to 8). New are flashlight, howitzer and, partly, the headlamp.
- **With all conditions kept there is no clear difference**, 5 against 5 (5 against 6). The hut prompt gives two of the new kinds, and it cannot count in any arm: every image shows four mugs and the lamp on the wrong side.
- Five of 15 choices are the same in both paths, so the comparison has little room.

## 4. Adaptive weight of the phrase, a hypothesis

**Idea:** lower the weight of the phrase only as far as the chosen name carries its category alone. A weak name keeps the full phrase, a strong name may lower it.

| Evidence | For | Against |
|---|---|---|
| 4 weak names | All need the phrase | – |
| 11 strong names | The mortar gains from a closed phrase | Ten do not |
| [Masked category rows](krea2-mask-images.md) | Three of eight supplied common names gained | Names were chosen by hand |

- **The harm of a wrong mask is larger than its gain.** A lost subject spoils the image, a weakened mortar is still a gun. So an open phrase is the right default, and attenuation is an option for later.
- **What would have to be known:** a measure of independence before drawing. Candidates are the encoder's own answer to "what kind of thing is <name>?" without the prompt, and the distance of the name's rows with and without the phrase. Neither is tested. *Goblin shark* warns that a name can carry its category and still not be drawn.

## 5. A pool of 4 or 8 candidates

From saved text answers. The earlier advantage of a pool of 4 came from the assumption that three draws always take three *different* entries: a small pool then uses up its best entries.

| Different valid kinds after | 1 | 2 | 3 | 4 | 6 | 8 draws |
|---|---:|---:|---:|---:|---:|---:|
| Pool of 4, any seeds | 0.65 | 1.1 | 1.5 | 1.8 | 2.1 | 2.3 |
| Pool of 8, any seeds | 0.62 | 1.1 | 1.6 | 1.9 | 2.5 | 2.9 |
| Pool of 4, seeds in a row | 0.6 | 1.4 | 2.2 | 2.6 | 2.6 | 2.6 |
| Pool of 8, seeds in a row | 0.6 | 1.4 | 2.2 | 2.6 | **3.4** | **4.2** |

| | Pool of 4 | Pool of 8 |
|---|---|---|
| Valid entries | 65% | 62% (60%) |
| Kinds that can appear at all | 2.6 | **4.2** |
| Waiting time, first image with seed 0 | about 0.2 s | about 0.2 s |
| Waiting time at most, once for a prompt | about 0.7 s | about 1.3 s |

**Recommendation: a pool of 8 that is filled step by step.** Seed *s* takes entry *s* mod 8. Entry *k* depends only on the prompt and the entries before it, so the first four entries are the same as in a pool of 4. The program computes entries up to the needed one and stores them. The result is the same after a restart, in any order of seeds and with any image batch, because every entry is always computed alone. Up to four images in a row cost the same as with 4 candidates, and longer series get more kinds.

The waiting times follow from 0.16 s for one answer (measured) and were not measured as a pool. The kinds come from the same five prompts.

## 6. Loading time

Two causes made earlier starts slow. New checkouts computed the hashes of 31.8 GB of model files within the time limit, and the operating system emptied its file cache during a load. With the hashes prepared and a full cache, loading took 14 s instead of 28 to 102 s. The second cause can return.

## 7. Assessment

1. **Construction is settled for now:** the choice stands behind the phrase, and the phrase stays open.
2. **Choice:** the ladder brings more kinds into the images. A pool of 8 is its simpler and bounded successor.
3. **The five prompts are used up as a measure.** Two of them cannot count, one fits hardly more than one kind, and the choices are known. They stay as regression and stress tests: weak names (spider, cannon), rare kinds (fish), exact counts (hut), narrow time frame (artillery).

## 8. One recommendation

**Fresh prompts: 36 Turbo images, at most 4.5 GPU minutes, no training, needs approval.** Six new, really open concepts in complex scenes, three draws each, plain prompt against the pool of 8 with an open phrase.

- **Concepts:** by a fixed random order from categories that no image test used and that are not reserved. An independent rater keeps only those that allow many visibly different kinds in the scene. This happens before any answer of the method exists.
- **Scenes:** four protected conditions each, with counts of one or two, because exact threes and fours failed in all arms.
- **Primary value:** as before, different valid kinds with all conditions kept.

| Outcome | Next step |
|---|---|
| More kinds in most prompts, conditions kept | The ComfyUI design |
| Kinds rise only without the conditions | The scenes limit the value, look at the lost conditions |
| No gain | The image model repeats its default although the choice changes: transmission is the limit |

## Limits

- Five prompts, three seeds, one text encoder in 8-bit precision.
- The raters are independent language models and worked without the key. Labels were published first. Excerpts of project records can reach a rater at its start, and the raters were told to ignore them.
- The four weak names were named in the protocol after their failure with the closed phrase was known. A return to the first path was therefore expected.

## Files

`results/krea2-phrase-open/`: records (`first-start/` holds the stopped start), labels of both raters, keys and hashes, `score.json`, `score-second.json`, `pools.py`, contact sheet. The original images are kept locally. Code: `semantic_expansion/slots/phrase_open.py`.
