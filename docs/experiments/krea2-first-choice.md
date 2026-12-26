# Protocol: can the encoder's first choice be wider and stay valid?

**Status: done, see the [result](../results/krea2-first-choice.md). The run ended early. Fixed before the run.** Code: `semantic_expansion/slots/first_choice.py`. Plan: `experiments/first-choice.json`. One run with the encoder only, at most 120 GPU seconds with loading (the runner stops at 110). No images, no training, no downloads. The 25 reserved categories are not read.

**Stopped by the time limit.** The run reached 43 of the 132 unseen categories; fixed, open and development prompts are complete. The repetition with other batches did not run, so stability is not measured. The order of the unseen batches was drawn before the run, but a batch holds requests of one length. So the 43 are a mixed, not an independent sample: more from far domains (29 of 43, against 67 of 132), several from the same domain. In the earlier data they repeat the default a little less than the other 89 (45% against 51%). The rules stay as they are and are applied to the 43.

**Question.** [The encoder's own choice reaches the image](../results/krea2-recurrence-images.md), but about half of the semantic seeds repeat one default answer. Which change of the *first token* gives more different valid kinds? Does a push inside the encoder do more than plain sampling of the first token?

Everything behind the first token stays the same in all arms: the strongest token is read back until the encoder ends by itself, at most eight tokens. An answer without an end counts as failed.

## One form for all arms

- `z0`: logits of the first token for the unchanged request.
- `z`: the same logits when a random direction is added to the category's rows at the output of layer 11. Strength as before: calibrated for each prompt to 0.25 bits of divergence.
- `D = z - z0`.
- **Gate:** only tokens with at least 1% of the probability of the strongest token of the *unchanged* request. The gate is one fixed set for each prompt, the same for all seeds and arms.
- End tokens are never a first token.

| Arm | First token is the maximum of | Gate |
|---|---|---|
| `push x1` (reference) | `z` | – |
| `push x2`, `push x4` | `z`, with the push two or four times as long | – |
| `push x2, gate` (diagnosis) | the same as `push x2` | yes |
| `lowered 1/2`, `lowered 3/4` | `z - k z0`, k = 1/2 or 3/4 | yes |
| `push x2, lowered 1/2` | `z - z0 / 2`, with the push two times as long | yes |
| `sampled T 1` | `z0 + g` | – |
| `sampled T 1`, `1.5`, `2, gate` | `z0 / T + g` | yes |

`g` is Gumbel noise, one fixed vector for each semantic seed. The maximum is then an exact draw from softmax(`z0 / T`).

**Lowering the default works on logits.** Log probabilities give the same order, because they differ by one constant for each row. It does not act on probabilities or on selected answers.

**Lowering is not an independent method:** `z - k z0 = (1 - k) (z0 + D / (1 - k))`. With the strongest token and a fixed gate, k = 1/2 is exactly the logit change `D` made two times larger, and k = 3/4 four times. It differs from a longer push only because the encoder is not linear, and by the gate. Sampling has the same form: `z0 + T g`. **So all arms are "unchanged logits plus noise".** They differ in the size of the noise, in the gate, and in its source: a change that went through the encoder, or independent noise on each token. A success of `lowered` and of `push` together is one finding.

**Completion.** Pushed arms continue behind the pushed request, as before. Sampled arms continue behind the unchanged request. For every pushed choice, the completion behind the *unchanged* request is saved too, so the two effects of the push can be separated.

## Data

| Part | Prompts | Use |
|---|---:|---|
| Development | 24 training categories, drawn from those left out of all fits | Choice of one setting for each family |
| **Unseen** | **132 categories** of the tests before | **Verdict.** They informed earlier designs, so they are not fresh |
| Fixed | 12 prompts that name the kind, for example *a golden retriever* | Must stay |
| Open with a condition | 12 prompts, for example *a tropical plant with red flowers* | May vary, must keep the condition |

16 semantic seeds. The reference uses the first 16 of the earlier directions.

## Labels

All different answers of a prompt in one random list, without arm, count or default. An independent language model labels them. It does not know the arms or the question. A second independent rater labels 30 prompts again.

| Letter | Meaning |
|---|---|
| V | A real, specific kind of the category that keeps every condition. For a fixed prompt: the same thing, or a narrower variety of it |
| G | Too general: the category in other words, or a class that gives no more specific picture |
| C | A member of the category that breaks a condition of the prompt |
| W | A real thing, but no member |
| U | Unrelated words, a broken or invented name |

Each V answer also gets an **identity** (synonyms and spellings share one) and a **visual kind** (identities that a normal viewer cannot tell apart in a picture share one, for example *face mask* and *surgical face mask*), and a mark if the kind is established but rare.

## Values

**Main: effective number of valid visual kinds** in 16 seeds: exp of the entropy of their shares among the valid answers, 0 without any. Always beside the share of valid answers.

Also: different texts, identities and visual kinds; letters; unfinished; share that repeats the default; share of the leading kind; chance that two seeds give two different valid visual kinds; valid visual kinds after 1, 2, 4, 8, 16 seeds; rare kinds; kinds that come *only* from first tokens behind the third rank of the unchanged request. Means over categories with 95% bootstrap intervals over categories. For each category: better, same, worse (0.25 effective kinds), and how much of the gain comes from the best tenth.

## Rules

1. **Setting of each family** (stronger push, default lowered, both, sampling): from development categories only. The highest main value among settings that lose at most 5 points of validity against the reference. If none does, the one with the highest validity.
2. **A family passes** on the unseen categories if its setting has at least 1.5 times the main value of the reference, loses at most 5 points of validity, and loses at most 5 points of V answers on the fixed prompts and on the open prompts.
3. **The push adds something over sampling** only if a pushed setting has a higher main value than the chosen sampling setting (interval above 0) and no lower validity (interval not completely below 0). Otherwise sampling is the simpler equal.

All settings are reported, also those that are not chosen.

## Stability

- 16 unseen categories run again, each alone in its batch: share of equal first tokens and answers.
- Share of choices whose lead over the second token is below 0.125 logits.

## Reading

| Outcome | Next |
|---|---|
| Sampling passes | A training-free policy is enough for the choice. Next: images from it. No code clarity is required for that |
| Only pushed arms pass | The change inside the encoder has its own value |
| More kinds, but too many invalid | The target for a small part that judges validity or protects conditions |
| No family gains | The encoder's preferences are narrow at the first token. A choice of a type before the name is the next idea |
