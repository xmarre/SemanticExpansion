# Which instruction gives more names that fit the marked phrase?

**Status: fixed before any name of this test exists.** Plan: `experiments/candidate-instructions.json`. Code: `results/krea2-candidate-instructions/arms.py` (drawing), `score.py` (list for the raters, analysis). Text encoder only, no images, no training.

## Reason

In 384 saved draws, 32% of the names are not usable ([classes](../../results/krea2-candidate-instructions/failure_classes.py)). Two classes hold most of the loss: **invented names** (14%, *Coconut King Parrot*, *Hair irony*) and **real things of another category** (13%, *Harmonica* for a music accessory). Too general names, conflicts with the scene, sentences and unfinished answers are 1 to 2% each. Another 12% of the valid names repeat a kind within eight draws of the random-seed rules.

Invented names often contain two improbable tokens. The sampler can leave the encoder's strongest continuation at every token.

## Arms

| Arm | Difference from the current method | Question |
|---|---|---|
| `base` | None: sixteen kinds, temperature 2 at every token | Reference |
| `one branch` | After the first token that is not the strongest, only strongest tokens | Do repeated improbable steps cause invented names? |
| `no wish` | The sentence with sixteen kinds is left out | Does that sentence still help? |
| `swap` | "Choose one specific kind that could take the place of the subject, so that every other statement about the picture stays true and the number stays the same." | Does a substitution request reduce wrong categories, conflicts and wrong number? |
| `swap, one branch` | Both | Do they add up? |
| `known` | Sixteen kinds, and "a real kind with an established name that is easy to recognize in a picture". Exclusion: "It is not A or B, and it looks clearly different." | Does a direct request for known, distinct kinds help? |
| `base, nothing excluded` | The same noise as places 1 to 7 of `base`, without the list of earlier answers | Do exclusions lower validity? |

Equal in all arms: prompt, encoder, request, noise of each place, probability gate, answer length and the rule for exclusions. The arm `known` changes two texts together.

**Prompts:** all twelve phrases of the two earlier concept lists that an independent rater called open and that no test has used, except *a deep sea fish*, which an older prompt covers. Four more prompts change these phrases: two plural, two with a restriction. New scenes. No reserved category. Eight places for each prompt, 880 answers.

## Rating

Names of all arms are merged for each prompt, without spelling duplicates, in alphabetical order. The raters see prompt, phrase and names, and no arm or place. Two independent language models give one letter: **V** valid, **G** too general, **C** conflict with the scene, **W** real, but no kind of the phrase, **U** invented or malformed, **F** a sentence or a wrong grammatical number. Valid names get a visual kind. Names that would look the same share it. Rater A decides, rater B checks.

## Decision rule

Unit: the prompt. Main value: different valid visual kinds in eight places. Comparison of each of the five candidate arms with `base`, two-sided sign-flip test over the prompts, Holm correction for five comparisons.

**An arm is a clear improvement only when all of these hold:**

1. Rater A: at least 0.75 more different valid kinds for each prompt, corrected p < 0.05.
2. Rater B: at least 0.5 more.
3. The share of valid draws is not lower than in `base`, for both raters.
4. Not more unfinished answers than `base` plus 2. Median time for an answer at most 1.25 times `base`.

A clear improvement goes into the node as a separately selectable, experimental configuration after an image check. Every other outcome leaves the node as it is. If several arms pass, the one with the most kinds is taken, and the simpler one at a difference below 0.25.

**Exclusions:** share of valid names at places 1 to 7, `base` against `base, nothing excluded`, by prompt. Descriptive with a 95% interval over prompts.

**Secondary, no decision:** share of each failure letter by arm, valid share by prompt group, repeated names. A run that stops early uses the complete prompts only. At least 10 are needed for the decision.
