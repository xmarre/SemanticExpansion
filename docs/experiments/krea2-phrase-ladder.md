# Protocol: a ladder of exclusions with the marked phrase closed, in images of longer prompts

**Status: started once and stopped by its time limit with all 15 choices and 5 of 15 images (draw 1 of each prompt). Fixed before the run.** Code: `semantic_expansion/slots/phrase_ladder.py`. Plan: `experiments/phrase-ladder.json`. One run, at most 15 Turbo images and 2.5 minutes with loading (the runner stops at 142 s from the start of the process). No training, no downloads. The 25 reserved categories are not read.

**Question.** Does the improved training-free path show more different valid kinds than the plain prompt, with all conditions kept? This is an end-to-end test of feasibility. **Two parts change together, so a gain cannot show which part caused it.** Five prompts cannot establish general effectiveness.

## Arms

| Arm | Images | Conditioning |
|---|---:|---|
| `plain`, `appended` | 30 saved | The prompt as written; the first path with the choice behind the phrase ([test](../results/krea2-phrase-images.md)) |
| `ladder` | 15 | The new choice behind the phrase, and the rows of the phrase closed |

- **Prompts, conditions and diffusion seeds** are those of the first test: draws 1, 2, 3 use 2111, 2112, 2113.
- **Choice:** stored rows and sampling as before. For semantic seed *s*, the first *s* mod 4 strongest answers of the same phrase are excluded. Each strongest answer is found with the ones before it excluded.
- **Closed phrase:** the encoder reads the whole text. Behind it, the attention mask closes the rows of the phrase and its comma for the image model. The rows of the choice and of all other words stay open, with unchanged numbers. Earlier checks showed that this mask is exact ([category rows](../results/krea2-mask-images.md)).

## Balanced depths

The semantic seeds stay as in the first test, 3 × prompt + draw − 1. This gives a rotation over the prompts without a new selection:

| Prompt | Seeds | Depths |
|---|---|---|
| a piece of camping gear | 0, 1, 2 | 0, 1, 2 |
| an artillery piece | 3, 4, 5 | 3, 0, 1 |
| a carrying bag | 6, 7, 8 | 2, 3, 0 |
| a hunting spider | 9, 10, 11 | 1, 2, 3 |
| a strange looking fish | 12, 13, 14 | 0, 1, 2 |

Depths 0 to 3 occur 4, 4, 4 and 3 times. Text answers of all 16 seeds, computed in batches, were [already published](../results/krea2-phrase-control.md) when this protocol was written. The rule for the seeds is older than those answers.

## Fallback, fixed

| Case | Rule |
|---|---|
| Unfinished choice (more than eight tokens) | Kept in the record and counted as not valid. The conditioning is the plain prompt with an open phrase. The saved plain image with the same seed stands for it, and no image is drawn again |
| Unfinished step of a ladder | Kept in the record, excludes nothing |
| Wrong, too general or repeated choice | Drawn and counted as it is |

Every request runs alone in a fixed layout, never in a batch with others. The run computes all choices a second time in the reverse order with empty memories and records whether the tokens are the same.

## Labels

The 15 new images and all 30 saved ones are mixed under new names and labeled again by the same two raters, so that no arm has other raters. Labels are published before the key is opened.

- **Alone:** kind, level, valid, five conditions, hybrid, invented, form, unintended writing, quality.
- **Names:** every choice of both paths, for every image of its prompt.
- **Answers:** new answers get the letters of the [guide](../../results/krea2-stored-rows/guide.md), blind to their source.

## Values and verdict

| Part | Value |
|---|---|
| **Primary** | Different valid visual kinds among the three images of a prompt, counted only where all five conditions are kept |
| Selection | Valid choices, different visual kinds of the choices |
| Transmission | Valid choices that are recognizable, also those that the paired plain image does not show |
| Apart | Hybrids, unintended writing, each condition, quality, diversity without the conditions |

| Verdict against the plain prompt | Rule, as in the first test |
|---|---|
| **Works** | Primary value higher in at least three of five prompts and in the mean, and fewer than three images more lose a condition |
| **Costs conditions** | Higher in the mean, but at least three images more lose a condition |
| **Partly** | Higher in the mean only |
| **No gain** | Otherwise |

Against the earlier path: *better* with at least two kinds more in total and more kinds in at least two prompts, *worse* with at least two fewer, otherwise *no clear difference*.

## Added after the stopped run

Loading took 92 s instead of 28 s, so only 5 images were drawn. They have not been opened or labeled. `run --saved <folder>` reads the 15 saved choices, checks that they fit the text path, and draws only the 10 missing images with the fixed seeds. Prompts, choices, arms, labels and rules stay the same. One blind archive then holds all 15 images under new names.
