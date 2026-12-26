# A marked phrase in longer prompts: nothing breaks, but almost no new kind appears

**Result. Fixed verdict: *partly*. Different valid kinds with all conditions kept: 5 against 3 for the plain prompt, more in two of five prompts, fewer in none (second rater: 4 against 2). This is no success for the actual goal.** Without the conditions both arms show the same number of kinds, 5 and 5 (4 and 4). One of the two gains is a new kind, a tote bag. The other comes from a better kept place of the mushrooms.

**The rest of the prompt stays intact, and the choice costs about 0.2 s against 5.4 s of diffusion.** The losses are in the choice *and* in the drawing.

One run, 30 of 30 Turbo images, 251 s of 300 s with loading. No training. Five prompts test feasibility, not general effect. Protocol, fixed before the run: [a marked phrase in longer prompts](../experiments/krea2-phrase-images.md).

![Plain prompt left, own choice added right](../../results/krea2-phrase-images/sheet.jpg)

## 1. Where the choices are lost

| Step | Choices |
|---|---:|
| All choices | 15 |
| Valid for the whole prompt | 12 |
| Of these, not already shown by the paired plain image | **6** |
| Of these, recognizable | **2** (candle lantern, tote bag) |
| Of these, a clean kind with all conditions kept | **1** (tote bag) |

Both image raters agree on every number.

| Marked phrase | Plain images | Own choices | Expanded images |
|---|---|---|---|
| a piece of camping gear | 3 camping lanterns | Camping lantern, Portable candle lantern, Lantern | 3 lanterns, one with a candle, all of mixed construction |
| an artillery piece | 3 field cannons | Cannon, Cannnon, Canon | 3 field cannons |
| a carrying bag | messenger bag, briefcase | Brown leather laptop carry bag (G), Tote bag, Leather laptop bag (G) | messenger bag, **tote bag**, briefcase |
| a hunting spider | 3 wolf spiders | Ctenidae, *Argiope aurantia* (C), Lycosa sp. | 2 like a wolf spider, 1 *Argiope* |
| a strange looking fish | 3 perch-like fish | Goblin shark, Giant Deep-Sea Lanternfish, Barreleye fish | shark with scales and gill cover of a bony fish, 2 perch-like fish |

G is too general. C breaks a condition: *Argiope* builds webs. It is drawn clearly, so a wrong choice passes too.

## 2. All values

| Value | Plain | Expanded |
|---|---:|---:|
| **Different valid kinds, all conditions kept** | 3 | **5** |
| Different valid kinds, conditions ignored | 5 | 5 |
| Images with a clean valid kind | 12 of 15 | 8 of 15 |
| Images with all five conditions kept | 6 | 8 |
| Single conditions kept | 61 of 75 | 64 of 75 |
| Place / count / attribute / other subject | 9 / 11 / 14 / 15 | 12 / 11 / 15 / 15 |
| Hybrid | 0 | 4 |
| Good quality | 15 | 15 |

- **Two prompts could not count in either arm.** All six hut images show four mugs, and the lantern stands on the wrong side. No fish image shows a clear deep-sea kind.
- **Hybrids** are the shark and the three lanterns, which mix gas, candle and electric parts.
- **The name can appear as writing.** All three expanded lanterns carry a label such as *Camping* or a broken word. The plain ones do not.
- The spider stands on the correct side of the mushrooms in all three expanded images and in no plain one. One prompt cannot show why.

## 3. Why the choice stays narrow

16 seeds for each prompt, text only, exploratory:

| Request | Valid of 16 | Different valid visual kinds |
|---|---:|---:|
| Ordinary, with the whole prompt | 7.4 | 2.2 |
| **This path**, with the whole prompt | 8.2 | 2.6 |
| This path, without the surrounding text | 5.8 | 3.4 |

- **The surrounding text is necessary and narrows.** Without it the camping gear is a stove or a tent, 1 of 16 valid instead of 13. But bags fall from six kinds to two.
- **The excluded default can be the wrong one.** For the artillery piece the encoder's ordinary answer is *Howitzer*. Excluding it leaves *Cannon*, which the image model draws anyway. For the camping gear it excludes *Headlamp*, while the images show lanterns. The default of the ordinary request is neither the favorite of this path nor the default of the image.
- **Spelling is no variety:** *Cannon*, *Cannnon* and *Canon* are one kind.
- The prompts themselves leave few kinds open. A lamp for a hut or a gun older than motor vehicles has a short list.

## 4. Why the drawing fails

Four of six new valid choices are not recognizable. In the [test with single categories](krea2-enumeration-images.md), 9 of 10 were. The fish keep the body of the plain image, and the shark takes over its scales. This fits the competition between category words and a specific name that [masked category rows](krea2-mask-images.md) showed. **It does not prove it:** the choices are rare kinds, no control run shows that Krea 2 can draw them, and the long prompt is a second difference.

## 5. What works for a prototype

| Part | Finding |
|---|---|
| Protected text | Its tokens stay the same. Rows before the choice are identical, rows behind it change by 10 to 19% |
| Conditions | No loss, 64 against 61 of 75 |
| Independent seeds | Semantic and diffusion seed do not touch each other |
| Repetition | The same choice, computed alone again: equal in 15 of 15 |
| Another batch | 2 of 15 differ. **Store the chosen tokens and never compute them again** in later stages |

| Cost, one prompt | Seconds |
|---|---:|
| Stored rows, once for a loaded model | 0.13 |
| Own default, once for a prompt | 0.13 to 0.25 (first call after loading 2.2) |
| Choice for a new semantic seed | 0.20 (0.07 to 0.34) |
| Choice that is kept | 0 |
| Text pass, plain and expanded | 0.05 and 0.04 |
| Diffusion, eight steps | 5.4 |

## 6. Assessment

1. **The mechanism is safe and cheap, but it does not reach the goal in images.** A ComfyUI design now would fix the wrong construction. Seeds, stored choice, marked phrase and cost need no more tests for it.
2. **Text values overstate the use.** They count kinds that differ from each other. For the user only kinds count that differ from what the image already shows.
3. **Two repairs are possible without training:** put the choice *in place of* the phrase instead of behind it, and exclude the favorite of this path and earlier choices instead of the ordinary default.

## 7. One recommendation

**Done, see [the choice in place of the phrase](krea2-phrase-control.md). One small run, at most 12 Turbo images and 2.5 GPU minutes, no training: is the drawing lost through the construction, the long prompt or missing knowledge?** It reuses the choices and the plain images of this test.

| Images | Conditioning, for the six new valid choices |
|---:|---|
| 6 | The long prompt with the choice in place of the phrase |
| 6 | The choice alone in a short prompt |

In the same start, text only: 16 seeds for each of the five prompts with the favorite of this path excluded, and with all earlier choices excluded.

| Outcome | Next step |
|---|---|
| In place of the phrase works | New construction, then the ComfyUI design. Lowering the weight of the phrase with token guidance is the softer form |
| Only the short prompt works | The long prompt suppresses the name: raise its weight |
| Neither works | Krea 2 does not draw these kinds from the name. The choice must prefer kinds that it can draw |

## Limits

- Five prompts, three seeds, one construction, one text encoder in 8-bit precision. Differences of one or two images are no robust effect.
- The raters are independent language models and worked without the key. The answer raters had seen excerpts of the run record with some fish answers and their source.
- Two choices behind one plain image can be equal in kind and still differ in design. Such variety is not counted.

## Files

`results/krea2-phrase-images/`: choices, cost, labels of both raters, key, `score.json`, `score-second.json`, `limits.py` with exploratory values, contact sheet. The original images are kept locally. Code: `semantic_expansion/slots/phrase_images.py`.
