# Candidate names, anchored seeds and 2048x2048 patterns

**Recommendation: keep the node's instruction and its pool of 8, and set `anchored` when semantic seeds are random or more than 8 are used. Do not search for better wordings.** The strongest limitation: about one third of the drawn names are still not valid kinds of the phrase, and nothing tested repairs this.

Cost: 860.9 of 900 s of GPU time and 30 of 36 Turbo images: one text run of 490.1 s for sections 2 and 3 (186 s of it for section 2), and one image run of 370.8 s for sections 3 and 4. No Raw model, training, download or change of a default.

## 1. Why names fail

384 saved draws and 128 new draws of the current method ([report](../results/krea2-candidate-instructions.md)):

| Class | Saved | New |
|---|---:|---:|
| Valid | 68% | 67% |
| Real thing, no kind of the phrase | 13% | 15% |
| Invented or malformed | 14% | 8% |
| Too general, scene conflict, wrong number or sentence, unfinished | 6% | 11% |

The first two failure classes hold most of the loss. Conflicts with the scene and wrong grammar are rare.

## 2. Other ways to ask

880 names, 16 fresh prompts, two blind raters, 186 s. No arm passed the rule fixed before the run.

- Valid names by arm: 66 to 74% (rater A). By phrase: 18 to 96%. The phrase decides, and not the instruction.
- The best arm (substitution with one branch) gives 5.00 and 5.25 different valid kinds in 8, the current method 4.94 and 4.81. This is inconclusive. Differences below about one kind cannot be excluded.
- The sentence with sixteen kinds is not shown to add kinds. It keeps excluded names from coming back (2 repeats against 15).
- Exclusions cost 7 to 10 points of validity, not significant, and bring 1.1 to 1.3 more kinds in 7 places. They stay.

No arm became an experimental setting of the node, because none clearly adds valid kinds.

## 3. Anchored seeds

[Record](../../results/krea2-anchored/README.md): names of up to 64 seeds and 24 new images.

| Different valid kinds per prompt, 12 prompts | 8 draws | 16 | 32 | 64 |
|---|---:|---:|---:|---:|
| `fixed_8` | 5.0 | 5.0 | 5.0 | 5.0 |
| `independent_blocks` | 5.0 | 7.8 | 11.0 | not measured |
| `anchored` | 5.0 | 7.8 | 11.9 | 16.8 |

- `anchored` keeps finding kinds, with falling gain: 63% of the valid draws in 64 repeat a kind.
- Over independent blocks no gain in kinds is shown (0.9 at 32 draws, 95% −1.1 to 3.1). The advantage is time: 0.32 and 0.48 s for the next random seeds against 0.78 to 0.87 s. The first random seed takes 1.06 s.
- Random seeds behave like seeds in order. Two marked phrases show no dependence. Answers repeat exactly.

| 12 images, three scenes with two phrases | Different kinds | Confirmed only | Conditions met |
|---|---:|---:|---:|
| Ordinary prompt | 6 | 3 | 43 of 48 |
| `fixed_8`, seeds 0 to 3 | 20 | 17 | 45 of 48 |
| `anchored`, first random set | 17 | 13 | 45 of 48 |
| `anchored`, second random set | 22 | 17 | 44 of 48 |

- The images are as varied as those of `fixed_8` and keep the conditions equally well. Four draws cannot show the long-run advantage. That advantage rests on names only.
- **Change of style:** 4 of 8 `anchored` bakery images look drawn, one of them doubtful. None of the 12 ordinary and 12 `fixed_8` images does. All four belong to one scene and to two diffusion seeds. The inserted name is the likely cause and not the seed rule, because all modes insert it in the same way. This is not proven.

Sheet: [images of all modes](../../results/krea2-anchored/sheet.jpg).

## 4. Patterns at 2048x2048

A separate finding about the Scale-Locked node ([record](../../results/scale-locked-2048/README.md)). At 8 steps, lock 0.60 and 0.65 select the same schedule point, so they are one setting.

| Release sigma | Steps in each high-resolution stage | Windows with the grid |
|---:|---:|---:|
| 0.513 | 2 / 3 / 4 | 2.8% / 7.0% / 15.3% |
| 0.513, independent restart noise | 2 | 0.4% |
| 0.655 (lock 0.66, 8 steps) | 3 | 0.2% |
| 0.612 (lock 0.65, 12 steps) | 4 | 0.2% |

The low step count is not the cause. More steps after a low release make the grid stronger. The likely cause is restart noise that depends on the image it is added to. The noise test covers one scene and one diffusion seed, its picture looks softer, and ghosting was not tested. Defaults stay.

Sheets: [overview](../../results/scale-locked-2048/sheet.jpg), [details](../../results/scale-locked-2048/detail.jpg).

## 5. Earlier assumptions

| Assumption | Now |
|---|---|
| A better instruction is the next large gain | Not supported. Five variants move validity by a few points |
| Exclusions strongly lower validity (19 of 20 against 123 of 172) | Not confirmed at that size. The estimate is 7 to 10 points, and uncertain |
| Asking for sixteen kinds gives diversity | Not shown. It mainly prevents repeats |
| `anchored` gives more kinds than independent blocks | Not shown. It gives about the same in less time |
| Eight places are enough | Only for up to 8 draws. New kinds still appear after 32 |
| An added name changes only its object | Not safe. It can probably change the style of the whole image |
| The 2048 pattern improved because of 12 steps | Wrong. The earlier release did it |

## 6. What this opens

1. **State the style in the prompt**, for example *a photograph of*. If the style change comes from the name, this may repair it without code. A small paired test on the four drawn images would decide it. It was run later and confirms this for all four images, see [cycles 3 to 6](cycles-3-to-6.md).
2. **Independent restart noise in Scale-Locked.** It may allow lock 0.60 without the grid. Before any new default: 2, 3 and 4 steps, several seeds, ghosting as second endpoint.
3. **Phrase choice** is the user's strongest lever: *a string instrument* gives 96% valid names, *a cake decoration* 18%. No rule that predicts this for a new phrase was tested.

## Limits

All raters are the same language model in fresh runs, and errors can be shared. The anchored names and images have one rater. The images cover three scenes. Valid names do not prove that Krea 2 can draw the kind: the author of the image check, who knew the names, saw about 33 of 48 clearly.
