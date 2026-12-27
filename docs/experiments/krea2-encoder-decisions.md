# Protocol: a translator fitted on the encoder's own choices

**Status: done, see the [result](../results/krea2-encoder-decisions.md). The text below is as fixed before the run.** Code: `semantic_expansion/slots/encoder_decisions.py`. Plan: `experiments/encoder-decisions.json`. One run with the frozen text encoder of Krea 2, at most 180 s from process start to exit, loading included. The runner stops at 160 s. No gradient training, no images, no downloads. Fits and scoring run on the CPU from saved states. The 25 reserved categories are neither read nor used.

**Question.** A map fitted on [requests that name a kind](../results/krea2-encoder-translation.md) reads the name and does not follow a choice that the encoder makes itself. Does the same kind of map follow it if it is fitted on such choices? And does the *change* of the encoder state carry the change of the kind?

## Collection

- **Categories:** all training categories except the 64 whose seeded states serve as evaluation: 960.
- **For each:** the unchanged request and 16 seeds. A seed adds one random direction to all category rows after layer 11. The directions are new for every category, so no direction can stand for a kind. Strength 0.7 and 0.9 of the usual length in turn, near the median of the evaluation (0.77). A strength set for each category would cost most of the time.
- **Before the answer:** last request row after layers 32 and 35, and the final normalized state, which the output matrix reads directly.
- **Answer:** the most likely complete answer, its tokens, its probability, and whether it ended within 12 tokens.
- **Target:** the encoder reads `<category>, <own answer>` in the image template. Saved for the rows of the answer: the 12 layers that Krea 2 reads, the fused states, and the 512-value code made in the stored way. So each finished answer has its own exact target, also without an entry in any list.

**Evaluation states** are those saved by the test before: 132 unseen categories and 64 training categories outside the fit, 32 seeds each, with their answers and letters. They lack the final normalized state. The run therefore reads the same requests with the same directions and strengths once more, without a new answer. Agreement with the saved states is reported.

**Check before the collection:** 128 stored names pass the complete way again. Mean cosine with their stored codes at least 0.99, else the run stops.

A stop by time leaves a random part of the categories.

## What the fit has seen

States, different answers, their effective number, different confident answers other than the unchanged one, categories with at least two and three confident choices, share of the most common answer, listed answers, names of other lists, answers in no list, unfinished ones, and the overlap with the answers of each evaluation part. A random sample of 200 unlisted answers is read blind for its share of valid ones.

## Fits

Closed-form ridge regression, five weights, three parts of the categories. **Balanced:** every different answer of a category has the same total weight, so a repeated default counts once. The ridge weight comes from training categories left out inside the fit: right own answer among all collected answers, balanced.

| Fit | Input | |
|---|---|---|
| Own choices, not balanced | Layers 32 and 35 | ordinary regression |
| **Own choices** | Layers 32 and 35 | balanced |
| Own choices, final state | Final normalized state | balanced |
| Own choices, three states | Both together | balanced |
| Own choices and named requests | Layers 32 and 35 | half of the weight each |
| *First token, own choices* | Embedding of the first token | diagnosis, reads the vocabulary |
| *First token and generic state, own choices* | The same and the unchanged state after layer 35 | diagnosis |

**The main fit** is the one of the first five with the most right own answers in training categories left out. No evaluation category takes part in this choice. The map from named requests and its two first-token arms stay as references.

**Maps of the change.** With h0 and hs for the unchanged and the seeded state, c0 and cs for their codes, on layers 32 and 35 or on the final state, whichever is better in the same left-out categories:

- **Generic state and change:** (h0, hs − h0) → cs. This is the same input as (h0, hs) in other coordinates. Any difference between the two forms comes from the ridge weight and is no new information.
- **Change to change:** hs − h0 → cs − c0, balanced, without a constant.
- **Differences inside a category:** every row minus the balanced mean of its category, for state and code. This equals the regression on all balanced pairs of answers of one category, without building the pairs.

The last two need a start. **Runtime form:** the code that the main fit gives for the unchanged state. **Exact start, an oracle for diagnosis:** the true code of the unchanged answer.

## Values

The evaluation, the letters, the level of confidence (0.5), and the references are those of the [protocol before](krea2-encoder-translation.md). Reported apart, with the number of categories:

1. **Exact kind of a changed confident choice** among 13,754 references, and among the first five.
2. **Both of two choices followed:** each code nearer to its own kind than to the other.
3. **Direction between two choices:** the difference of the two codes points from one kind to the other. Every common start cancels, so a poor baseline cannot hide a followed change. Chance is 50%. This is weaker than 2.
4. **Cosine of the predicted change** with the true change of the code.
5. Clear codes, valid nearest kind, codes that stay at the original kind, different translated answers for each category, random pairing inside the category.
6. 1 to 4 split by kinds that the fit has seen and has not seen, and for pairs with one first token.

Values 2 and 3 compare two given kinds. Only value 1 finds a kind among all.

**Verdict on unseen categories, main fit, three separate parts:**

- *Follows / in part / does not:* the rule of the test before, unchanged. At least 0.70 for value 2, above random pairing, and 0.50 for value 1.
- *Better than the map from named requests:* the interval of the difference lies above 0 for value 1 or 2.
- *Reaches the first token and the category:* for both forms of this diagnosis and for values 1 and 2, the lower end of the interval of the difference is above −0.10.

The nearest kinds of the main fit and of the two difference maps are read blind where no letter exists. Letters are published before any value is computed.

## Why do named and own states differ?

For equal answers after the same category: how much of the squared difference is the same for all requests, belongs to the category, or belongs to the kind? Does a fitted map from own to named states find the right named state? In which directions does a seed move the state when it changes the answer and when it does not: main directions between categories, main directions between named kinds, or neither?

## Clear codes

If exact kinds improve but codes stay unclear: length of the raw output, and clear codes on the rows of the fit itself. A short output and unclear codes there mean that the regression averages.

## Reading

| Outcome | Next |
|---|---|
| Follows, or reaches the first token and the category, with clear codes | A small image test with saved states |
| The same, with unclear codes | Find the reason of the averaging in the saved data first |
| Better than before, but not as good as the first token and the category | The map uses more of the choice, not all. This does not show that the state holds only the first word |
| Not better | This map with this material fails. Nonlinear maps, more kinds, other layers, and loss in the 512 values stay possible |

A followed choice in the codes says nothing yet about images.
