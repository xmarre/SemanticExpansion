# Protocol: sampling at every token, and a check by the same encoder

**Status: done, see the [result](../results/krea2-every-token.md). Fixed before the run.** Code: `semantic_expansion/slots/every_token.py`. Plan: `experiments/every-token.json`. One run with the encoder only, at most 120 GPU seconds with loading (the runner stops at 110). No images, no training, no downloads. The 25 reserved categories are not read.

**Question.** [Sampling the first token](../results/krea2-first-choice.md) widens the choice only a little, because several kinds hide behind one first token. Does sampling behind the first token reach them? Can the frozen encoder itself reject wrong answers, and can it tell whether a prompt is open at all?

## Arms

At each step a token is drawn from softmax(logits / T). **The same gate everywhere, at each step:** only tokens with at least 1% of the probability of the strongest token of this step. The end is one of the tokens from the second step on. At most eight tokens; an answer without an end counts as broken.

| Arm | T at token 1, 2, 3, 4 and later |
|---|---|
| `first token, T 2` (reference) | 2, then the strongest token |
| `every token, T 1.5` | 1.5 everywhere |
| `every token, T 2` | 2 everywhere |
| `falling, T 2 to 1` (secondary) | 2, 1.5, 1, 1 |
| **checked** | The better all-token arm of the development categories, with the check below |

- 16 semantic seeds with three draws each, all drawn in advance from one fixed stream for seed, draw and step. Every prompt reads the stream from its own offset (a hash of the prompt). Filters are compared on the same draws, without further encoder passes.
- **Equal noise and equal T give equal first tokens.** So `every token, T 2` and the reference differ only behind the first token. Their difference *is* the effect of branching.
- Draws with a common beginning share its computation.
- The earlier reference, the push at layer 11, comes from saved answers of the same categories and is labeled anew.

## Two separate decisions

1. **Is the prompt open?** One question about the prompt alone. If not, the prompt stays as it is.
2. **Is this answer allowed?** Questions about prompt and answer. The first of up to three draws that passes is taken. If none passes, the prompt stays as it is. Both cases are counted apart from successful expansions.

The value of a question is the log probability of *yes* minus that of *no* in one pass. Four questions are recorded for every different answer: one for everything together (`whole`), and one each for membership with all conditions (`member`), a real name (`real`), and more specific than the subject (`specific`). Candidates for the check: `whole`, or the lowest of the other three.

An earlier test showed that this encoder accepts many invented names. So the check is judged by independent labels and never by itself.

## Data and order

| Part | Prompts | Use |
|---|---:|---|
| Development | 24 training categories, and the 12 fixed and 12 open prompts of the test before | All settings and thresholds |
| **Unseen** | **89 categories that the first-token test did not reach** | Verdict. Earlier research in this project has used them, so they are not fresh |
| Fixed | 20 new prompts that name the kind | Must stay |
| Open with a condition | 20 new prompts | May vary, must keep the condition |

**Order:** development and prompts first. Then the unseen categories one domain after the other, at random inside a domain, in blocks of 30. Each block is finished for all arms and questions before the next begins. If time ends, whole blocks are missing and the rest is still spread over domains and lengths. The first block gives a time forecast.

If time remains: 16 unseen categories again, each alone in its batch.

## Development first, then frozen

Labels of the development answers come first. From them alone:

- **All-token arm:** T 1.5 or T 2, the one with more effective valid visual kinds among those that lose at most 5 points of validity against the reference. The falling arm cannot be chosen.
- **Check:** the candidate that separates valid and invalid answers better (chance that a valid answer has the higher value).
- **Threshold of the check:** 10% of the different valid development answers are rejected.
- **Threshold of openness:** the best mean of both sides, open and fixed.

These four values are published before the evaluation answers are labeled.

## Labels

The scheme of the test before: V valid, G too general, C breaks a condition, W no member, U unreal or broken; identity, visual kind and rarity for V. An independent language model labels lists in random order without arms, counts or check values. A second one repeats a sample.

## Values

- **Main: effective number of valid visual kinds** in 16 seeds. With it: identities, different kinds, valid, too general and invalid shares, kept prompts, leading kind, two different seeds, coverage by draws, better and worse categories, answers of more than four tokens (the limit of the earlier image test).
- **Branching:** for draws with the same first token: same answer, another spelling, another identity with the same picture, another visual kind, valid answers that became too general, unreal, wrong, cut short or unfinished, and invalid answers that became valid. Kinds that share their first one or two tokens.
- **Check:** false rejections of valid and of rare valid answers; false acceptances for G, C, W, U, and for other things in fixed prompts; separation for each question.
- **Retries:** attempts, acceptance at each attempt, fallback, questions for each delivered choice. The checked arm is compared with the unchecked one at the *same number of candidates*, and the reference gets the same check.

## Rules

1. **An arm reaches the goal** if its main value is at least 1.5 times that of the *earlier reference* (push at layer 11), the threshold of the test before, on the same categories, and at most 5 points more of its delivered answers are invalid. A kept prompt is neither valid nor invalid.
2. **Sampling behind the first token helps** if the main value is higher than that of the reference *first token, T 2* (interval above 0), with at most 5 points more invalid answers.
3. All arms are reported.

## Reading

| Outcome | Next |
|---|---|
| Goal reached | A small image test of this policy |
| More kinds, the check is weak | The check and the openness are the task for a small learned part, not the names |
| Valid, but no more kinds | Look at gate, wording, branching of the tokens and ending apart. **It does not show that the encoder knows only a few kinds** |
