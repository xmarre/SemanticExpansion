# Protocol: why are the encoder's own choices for a marked phrase not drawn?

**Status: done, [result](../results/krea2-phrase-control.md). Fixed before the run.** Code: `semantic_expansion/slots/phrase_control.py`. Plan: `experiments/phrase-control.json`. One run, 12 Turbo images and text answers, at most 2.5 minutes with loading (the runner stops at 140 s from the start of the process). No training, no downloads. The 25 reserved categories are not read.

**Question.** In the [test with a marked phrase](../results/krea2-phrase-images.md) six choices were valid and new, and four of them could not be recognized. The choice stood *behind* the phrase. Is the drawing lost through the category words, the long scene, or the name itself?

## Images

The six saved choices, not generated again, each with its saved diffusion seed.

| Arm | Images | Conditioning |
|---|---:|---|
| `plain`, `appended` | saved | The prompt as written; the choice behind the phrase |
| `replaced` | 6 | The choice stands in place of the phrase, with article and number, all other words unchanged. Complete new text pass |
| `short` | 6 | `A photo of <choice>.` No scene, no category words |

Choices: *portable candle lantern, tote bag, Ctenidae, goblin shark, giant deep-sea lanternfish, barreleye fish.* Common names are in lower case inside the sentence. This is a second small difference from the appended form, which kept the capital letter.

## Labels

The 12 new images and their 12 saved partners are mixed under new names (two raters, labels published before the key). Scene images are judged against the original long prompt. For short images only the subject is given.

- **Alone:** kind, level, valid, five conditions (scenes only), hybrid, invented, form, **unintended writing**, quality.
- **Names:** the kinds of the prompt and decoys, for every image: recognizable, form.

## Reading, for each choice

| Recognizable in | Reading |
|---|---|
| appended | Drawn before |
| replaced, not appended | **Category words compete** with the name (or the place behind the phrase is weak) |
| short, not replaced | **The scene suppresses** the name |
| neither | **Open.** The name, the drawing or the knowledge can fail. This is no evidence that Krea 2 lacks the kind |

| Verdict | Rule |
|---|---|
| Replacement helps | At least two more recognizable choices than appended, and at most two conditions more lost |
| The scene suppresses names | At least two more recognizable choices in `short` than in `replaced` |

Six choices from four prompts show large differences only.

## Text only, after the images

1. **Three defaults, kept apart:** answers of the ordinary request, answers of the stored rows without any exclusion, and kinds in the plain images.
2. **Exclusions, 16 seeds for each of the five prompts:**

| Rule | Excluded for seed *s* |
|---|---|
| Before | Odd seeds: the strongest *ordinary* answer |
| **Own favorite** | Odd seeds: the strongest answer *with the stored rows* |
| **Ladder** | The first *s* mod 4 names of a fixed ladder. Each step is the strongest answer without the steps before |
| Earlier answers | All answers of the seeds 0 to *s* − 1, in this fixed order |

All rules are functions of prompt and seed. None reads what a user generated before. Diversity counts visual kinds after labeling, so spellings and synonyms are one kind.

3. **Reproducibility:** the 15 saved choices are computed again in another process and a random order, always one request at a time. The proposed rule for an implementation is that a choice is *always* computed alone and never in a batch with others.
