# Protocol: six fresh open concepts, plain prompt against a pool of eight candidates

**Status: fixed before the first answer of the method.** Code: `semantic_expansion/slots/phrase_fresh.py`. Plan: `experiments/phrase-fresh.json`. One Turbo run, at most 36 images and 4.5 minutes with loading. No training, no downloads. The 25 reserved categories are not read.

**Question.** Does the path that did best on five repeatedly used prompts also give more different valid kinds for new, open concepts in complex scenes? If not, does the choice or the drawing fail?

## Concepts

1. Categories that no image test and no choice test of the encoder used, without the reserved ones: 536. Random order that spreads domains, seed 20261226.
2. An independent rater read only the first 48 phrases and named the common kinds that differ in outline. Open means: one physical thing, an ordinary phrase, at least ten such kinds. Eleven passed ([ratings](../../results/krea2-phrase-fresh/breadth.jsonl)).
3. The first five in that order were taken. *A deep sea fish* was passed over, because one of the five old prompts asks for the same fish. All five are things made by people, so the sixth place went to the first living being that follows, *a colorful tropical bird*, instead of *a pest control item*. This last step was decided after the list was seen and before any answer existed.

| Phrase | Semantic seeds = places in the pool |
|---|---|
| a music accessory | 1, 2, 3 |
| a tall structure | 3, 4, 5 |
| a hospital room item | 6, 7, 0 |
| a fairy tale object | 4, 5, 6 |
| a coat | 0, 1, 2 |
| a colorful tropical bird | 7, 0, 1 |

The 18 draws go through the places 0 to 7 in order: places 0 and 1 occur three times, all others twice. A random draw (seed 20261227) gave the six blocks to the prompts. Each scene has four protected conditions: place, count (one or two), attribute and a second subject.

## Arms

| Arm | Conditioning | Images |
|---|---|---:|
| `plain` | the prompt | 18 |
| `pool` | the same prompt with the entry behind the phrase, between commas; the phrase stays open | 18 |

- **Pool:** entry *k* is the encoder's answer behind the stored rows (temperature 2, limit 1%), with all earlier entries excluded and the noise of place *k*. It depends on the prompt and *k* alone and is computed alone. All eight entries of each prompt are kept, also wrong and repeated ones.
- Both arms of a pair have the same diffusion seed (2111 to 2113). An unfinished entry falls back to the plain prompt and counts as an image of the pool.

## Time

`prepare` computes the hashes and reads all model files once, without the GPU. The process ends at 262 s, loading included. Pairs are drawn draw by draw and saved one at a time, so an early stop loses the last draw first.

## Labels

Images: two raters, blind to the arm, first every image alone, then every valid name of the prompt for each of its images. Candidates: two raters see the prompt and the names in random order, without places. Letters: V valid kind that fits the whole prompt, G too general, C against a condition of the prompt, W no member, U unusable. All labels are published before the key is opened.

## Values and verdicts

**Primary:** different valid visual kinds among the three images of a prompt, counted only with all four conditions kept. At most 18 for each arm.

| Part | Rule |
|---|---|
| **End to end, works** | At least 3 kinds more in total, more in at least three prompts, fewer in at most one, and fewer than 3 images more that lose a condition |
| End to end, partly / no gain | More in total without the full rule / not more |
| **Selection passed** | At least 12 of the 18 used choices are valid, and they hold at least 12 different valid kinds, counted within each prompt |
| **Rendering passed** | Among valid choices of a kind that no plain image of the prompt shows, at least two thirds are recognizable in their image. Below one half: failed. Between: unclear |
| **Conditions passed** | Fewer than 3 images more that lose a condition |
| Ceiling | The plain prompt already reaches 14 or more |
| **Degradation by place** | Places 4 to 7 together hold at least 6 valid (or new valid) kinds fewer than places 0 to 3, of 24 each |

Each rater gets an own verdict. **Success needs *works* from both.** Earlier tests showed 1 to 2 kinds of difference between raters, so 3 is the smallest gain that counts.

| Outcome | Meaning |
|---|---|
| Success | The ComfyUI integration design follows, on paper only |
| No success, selection failed | The encoder does not offer enough valid kinds. Rendering stays judged on its own |
| No success, selection passed, rendering failed | The kinds are chosen, but the image model does not show them |
| No success, both passed | The loss is in the conditions, in chance or at the ceiling of the plain prompt |

Reported apart: diversity without conditions, valid choices, recognizable choices, lost subjects, hybrids, unintended writing, each condition, quality. Six prompts are a small sample. They can support a decision about the design, not a claim about all concepts.
