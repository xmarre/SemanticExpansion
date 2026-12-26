# Protocol: does the encoder's own choice for a marked phrase survive in images of longer prompts?

**Status: done, see the [result](../results/krea2-phrase-images.md). Fixed before the run.** Code: `semantic_expansion/slots/phrase_images.py`. Plan: `experiments/phrase-images.json`. One run, 30 Turbo images, at most five GPU minutes with loading (the runner stops at 4.75). No training, no downloads. The 25 reserved categories are not read.

**Question.** [Fixed rows with an excluded default](../results/krea2-stored-rows.md) give wide and valid *text* answers for single categories. Does the same mechanism give more valid kinds in *images*, when one phrase of a longer prompt is marked and everything else must stay? This is a feasibility test for a ComfyUI prototype. Five prompts cannot establish general effectiveness.

## Arms

| Arm | Images | Conditioning |
|---|---:|---|
| `plain` | 15 | The prompt as written |
| `expanded` | 15 | The same prompt with the encoder's own choice behind the marked phrase: `… a hunting spider, <choice>, …` |

- **Choice:** stored rows of the chat start and "Think of 16 different specific kinds of the subject and choose one of them.", then `Picture: <whole prompt> Subject: <phrase>. Which specific kind is it? Answer with the name only.` The encoder reads the whole prompt. T = 2 at every token with a 1% gate, at most eight tokens.
- **Own default:** odd semantic seeds add "It is not <default>.". The default is the strongest answer to the same request without the rows. The user supplies no name.
- **Construction:** the token ids of the choice stand behind the phrase, between commas. All other tokens stay the same, and the complete encoder pass of the image model reads the result. Rows before the choice are then unchanged. Rows behind it can read the choice, so that dependent text fits. The run records how much they change.
- **Seeds:** draw 1, 2, 3 use the diffusion seeds 2111, 2112, 2113 in both arms and in every prompt. The semantic seeds are 0 to 14, three others for each prompt, so 7 of 15 are odd. Neither seed enters the other draw.
- **Nothing is replaced.** All choices are written before the first image. Wrong and repeated ones stay. An unfinished answer falls back to the plain prompt and is reported.

## Prompts

The first five categories in a fixed random order over the domains (seed 20251248) that name an object or a living thing. One was skipped: *a gym exercise*. No answers of this encoder to them were used before. The texts around them were written before the run. Each has a condition that the choice must fit, a place, a count, an attribute, and another subject.

| Marked phrase | The choice must fit | Place | Count and attribute | Other subject |
|---|---|---|---|---|
| a piece of camping gear | lights up the dark room | left of the mugs | three red enamel mugs | old man, white beard, blue sweater, reads |
| an artillery piece | time before motor vehicles | right of a round fountain | two brown horses | woman, long green coat, black umbrella |
| a carrying bag | brown leather, holds a laptop | dogs to the left | two black dogs | woman in a yellow raincoat, lighthouse |
| a hunting spider | lives in tropical rainforests | left of the mushrooms | three white mushrooms | red frog with black spots, above |
| a strange looking fish | lives in the deep sea | right of a submarine | four jellyfish, yellow submarine | anchor on the sea floor |

## Labels

- **Answers:** all answers of the run, shuffled and without their source, labeled with the [guide of the stored rows](../../results/krea2-stored-rows/guide.md) against the whole prompt.
- **Images:** shuffled copies with new names. Both arms show the *same* prompt to the rater. Pass 1, every image alone: kind, level, valid member, each of the five conditions (yes, partly, no), hybrid, invented, form, quality. Pass 2: every chosen name of the prompt, its default and the most frequent answer that no image uses, for every image of the prompt.
- An independent language model decides, a second one repeats both passes. All labels are published before the key is opened.

## Values

| Part | Value |
|---|---|
| **Primary** | Different valid visual kinds among the three images of a prompt, counted only where *all five* conditions are kept |
| Ordinary diversity | The same without the conditions, reported apart |
| Selection | Valid answers against the whole prompt |
| Transmission | The chosen kind is recognizable, for valid choices, and for those that the paired plain image does not show |
| Preservation | Each condition, both arms |
| Quality | Quality, form, hybrids, invented objects |
| Cost | Stored rows, default, choice, choice with kept rows, kept choice and text pass, each apart from diffusion |

*Partly* counts as not kept. A kind counts if the rater calls it confirmed or probable.

| Verdict | Rule |
|---|---|
| **Works** | Primary value higher in at least three of five prompts and in the mean, and fewer than three images more lose a condition |
| **Costs conditions** | Higher in the mean, but at least three images more lose a condition |
| **Partly** | Higher in the mean only |
| **No gain** | Otherwise |

**Exploratory, no images:** 16 seeds for each prompt with this path, without the surrounding text, and with the ordinary request. They show whether the surrounding text changes the choice.
