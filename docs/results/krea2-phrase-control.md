# Replacing the phrase does not bring out the choices. Four of six names fail even alone

**Result. Fixed verdicts: *no clear help* from replacement, *no clear suppression* by the scene.** Recognizable choices of six: 1 behind the phrase, 2 in place of it, 2 alone in a short prompt. Both image raters agree. So the construction and the long scene are not the main loss for these choices.

**Useful in the text part:** a fixed ladder of exclusions raises the different valid visual kinds from 2.6 to 4.8 for 16 seeds, and the mean validity does not fall. It depends on prompt and seed only.

One run, 12 of 12 Turbo images and all text answers, 117.5 s of 150 s with loading. No training. Six choices from four prompts show large effects only. Protocol, fixed before the run: [replacement and short prompt](../experiments/krea2-phrase-control.md).

![Six choices: plain, behind the phrase, in place of the phrase, alone](../../results/krea2-phrase-control/sheet.jpg)

## 1. Images

| Choice | Plain | Appended | Replaced | Short | Reading |
|---|---|---|---|---|---|
| portable candle lantern | no | partly | **yes** | **yes** | **Category words compete** |
| tote bag | no | **yes** | **yes** | **yes** | Drawn before |
| Ctenidae (wandering spiders) | partly | partly | **an insect** | partly | Open. The name does not carry "spider" safely |
| goblin shark | no | no, shark with parts of a bony fish | no, ordinary shark | no, ordinary shark | Open. "Shark" is understood, the kind is not drawn |
| giant deep-sea lanternfish | no | no | no, like a scorpionfish | no, like a scorpionfish | Open |
| barreleye fish | no | no | no, like a grouper | no, toothed deep-sea fish | Open |

| Value, first / second rater | Plain | Appended | Replaced | Short |
|---|---:|---:|---:|---:|
| Recognizable, of 6 | 0 / 0 | 1 / 1 | 2 / 2 | 2 / 2 |
| Correct form of the kind | 0 / 0 | 0 / 1 | 1 / 1 | 1 / 1 |
| Hybrid | 0 / 1 | 3 / 2 | 3 / 2 | 2 / 2 |
| Images with unintended writing | 1 / 0 | 1 / 1 | 0 / 0 | 1 / 0 |
| Conditions kept, of 30 | 23 / 22 | 24 / 24 | 23 / 23 | not judged |
| Good quality | 6 / 6 | 6 / 5 | 6 / 6 | 6 / 5 |

- **Three failures, kept apart.** *Competition:* one clear case, the candle lantern. *Scene:* no name appears only without the scene. *Name:* four names do not work in either new arm. This is **no evidence that Krea 2 lacks these kinds**. Another wording or a description was not tested.
- **The spider shows a risk of replacement.** With the phrase gone, the long prompt has no word for "spider", and an insect appears. Alone, the same name gives a spider. So the scene can weaken a weak name, and the category words protect it.
- **Writing:** the false word on the candle lantern is gone after replacement. The replaced form also uses lower case, so one image pair does not show which change did it.
- A wandering spider looks much like a wolf spider. "Partly" can be the limit of what a picture of this kind can show.

## 2. Three defaults

| Phrase | Ordinary encoder: strongest / 16 seeds | Stored rows: strongest / 16 seeds | Three plain images |
|---|---|---|---|
| a piece of camping gear | Headlamp / camping lantern 10, headlamp 5 | Portable LED lantern / camping lantern 12, headlamp 4 | camping lantern |
| an artillery piece | Howitzer / howitzer 5, cannon 5 | Cannon / cannon 8, howitzer 4 | field cannon |
| a carrying bag | Leather bag / mostly too general | Leather laptop bag / mostly too general | messenger bag, briefcase |
| a hunting spider | *Argiope* (wrong) / five kinds | *Argiope* (wrong) / three kinds | wolf spider |
| a strange looking fish | Goblinfish / anglerfish 3, rest mostly invalid | Deep-sea anglerfish / anglerfish 4, four others | perch-like fish, no deep-sea kind |

- **The strongest answer is not the most frequent one.** The ordinary encoder answers *Headlamp* at its strongest, but its seeds give mostly a camping lantern. The strongest answer follows single tokens, and several lantern names share one kind.
- **The stored rows move the preference** (howitzer to cannon). Excluding the ordinary default then removes an answer that is not the main one of this path.
- **The image has its own default.** For the fish it matches neither. The encoder cannot know it, so an exclusion inside the encoder can only avoid it by chance.

## 3. Exclusions, text only

16 seeds for each of five prompts, spellings and equal looks joined. Both answer raters give the same number of kinds.

| Rule | Valid of 16 | Different valid visual kinds | Of these, not in the plain images |
|---|---:|---:|---:|
| Ordinary request | 7.4 | 2.2 | 1.6 |
| Stored rows, nothing excluded | 8.4 | 2.6 | 2.0 |
| Ordinary default, odd seeds (used in the images) | 8.2 | 2.6 | 2.0 |
| Own favorite, odd seeds | 8.6 | 3.4 | 2.8 |
| **Ladder, *s* mod 4 steps** | 9.2 | **4.8** | **3.8** |
| Answers of all earlier seeds | 9.8 | 7.0 | 6.2 |

- **The ordinary-default rule added nothing here.** The ladder gives more kinds in three prompts and the same number for camping gear and spider.
- **Validity can fall in a single prompt:** camping gear from 16 to 11 (second rater 12) of 16, hunting spider from 5 to 2. Many spider answers are web builders or false names, and its third ladder step had no finished answer.
- Each rule changes the answer pool a little, and five prompts give no useful interval. These are exploratory numbers.

## 4. Same seed, same choice

- All 15 saved choices and all five defaults came out the same in a new process and a random order, one request at a time.
- This does **not** cover other batch sizes. In the earlier test 2 of 15 choices changed in a batch.
- **Rule for an implementation:** compute each choice alone, in a fixed layout, for every batch size. Store the tokens for speed and for later stages, not for correctness. Equality across different hardware or precision is untested.
- **The ladder meets this rule.** Its steps come from the prompt only, at most three strongest answers for each prompt. "All earlier seeds" is also fixed by prompt and seed, but its cost grows with the seed number, so it is a reference and no candidate.
- The replaced sentences were written by hand. An automatic path would have to repair article and number. The appended form does not need this.

## 5. What this changes in earlier results

Replacement gives no large gain, so **no earlier negative result is overturned**.

| Earlier statement | Now |
|---|---|
| The construction may lose the new fish kinds in the [marked-phrase test](krea2-phrase-images.md) | **Not the main cause.** They fail alone too |
| [Masked category rows](krea2-mask-images.md) help a name, 5 against 2 of 8 | Stays. Masking keeps the context that the name has read. Replacement removes the category completely, so it is a different and weaker operation |
| [The full text with the name](krea2-control-images.md) reaches 2 of 8 kinds | Stays for that construction. Other wordings stay open |
| Image tests with a low share of recognizable kinds, such as the [clean codes](krea2-clean-images.md) | They still cannot judge a selector where the name itself fails. **A control without the category words is useful before a kind is counted against a method** |
| Results in text only | Not affected |

## 6. Assessment

1. **Two limits remain: which kinds are chosen, and whether Krea 2 draws them.** The ladder treats the first. Rare fish show the second.
2. **Keep the appended form.** It needs no grammar and protects the category. Its loss through competition has a tested repair: mask the rows of the phrase behind the encoder.
3. **No ComfyUI design yet.** The primary value, different valid kinds with all conditions kept, has not improved in images since the last test.

## 7. One recommendation

**Done, see [the ladder with a closed phrase](krea2-phrase-ladder.md). 15 Turbo images, at most 2.5 GPU minutes, no training: does the improved training-free path show more valid kinds than the plain prompt?** Same five prompts and diffusion seeds, compared with the saved plain images.

- **Choice:** the ladder, semantic seeds 0 to 2, always computed alone.
- **Construction:** the choice behind the phrase, with the rows of the phrase masked.
- **Primary value:** different valid kinds with all conditions kept, as before (plain 3, earlier path 5).

| Outcome | Next step |
|---|---|
| Clearly more than the plain prompt | The ComfyUI design |
| New valid choices, but not drawn | A preference for kinds that Krea 2 draws |
| No new valid choices | The ladder fails for longer prompts, return to the choice |

The two changes are tested together. A gain does not show which one caused it.

## Limits

- Six choices, one image each, one text encoder in 8-bit precision. Differences of one image show nothing certain.
- The raters are independent language models and worked without the key. Labels were published first. Scene images and short images differ visibly, so a rater can tell these two groups apart.
- Excerpts of project records can reach a rater at its start. The raters were told to ignore them.

## Files

`results/krea2-phrase-control/`: answers, labels of both raters, both keys and their hashes, `score.json`, `score-second.json`, `exclusions.py` with its values, contact sheet. The original images are kept locally. Code: `semantic_expansion/slots/phrase_control.py`.
