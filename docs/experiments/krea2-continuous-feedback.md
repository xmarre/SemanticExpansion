# Can the encoder read its own choice back as a continuous vector?

**Status: complete (2026-12-24). [Result](../results/krea2-continuous-feedback.md).** Fixed before the run. The two deciding questions failed on real names, so the decision below cannot be read. Code: `semantic_expansion/slots/feedback.py`. Inference only: no images, no gradient training, no downloads.

## Why

Krea 2 needs [complete tap states of a name](../results/krea2-tap-transfer.md), and late taps alone are not enough. The frozen encoder holds a [distribution over kinds before a choice, but no complete state of one kind](../results/krea2-encoder-knowledge.md). A second pass could build complete states, if it gets the choice as an input. A chosen token as input is prompt expansion. This test asks whether a continuous vector can take its place.

## Stages

Each stage has its own measure. A failure at one stage does not judge the others.

| Stage | Question | Measure |
|---|---|---|
| 1. Distribution | Does the encoder offer valid kinds here? | Valid share of `hard` |
| 2. Selection | Do seeds select different kinds? | Different and effective kinds over seeds |
| 3. Communication | Does a vector carry **one** kind, right or wrong? | Two questions agree, and the state matches the answer |
| 4. Construction | Are the 12 taps coherent? | Per-tap similarity to a token, consistency, lengths |
| 5. Interface | Does the fused state match the ordinary state of the kind? | Distance after Krea 2's fusion projector |

`rebuilt` rows (below) test stages 3 to 5 without 1 and 2.

## Conditions

One row is computed from the state at the last position and appended. The next row is computed from the state after it. A draw ends when the encoder's next token would end the phrase, after 4 rows at most.

| Form | Vector | Role |
|---|---|---|
| `hard` | Embedding of one sampled token, temperature 1 | Reference. **Prompt expansion** |
| `mean` | Probability-weighted mean of all embeddings | Blend control, no seed |
| `soft-0.25`, `-0.5`, `-1.0` | The same after seeded Gumbel noise, at three temperatures | How much blending is still one kind? It weights the vocabulary at runtime |
| `map` | Linear map of the state, no seed | **Candidate** without a vocabulary step |
| `map-last-1`, `-2` | The same, with a seeded shift of the state | Candidate with a seed |
| `map-26-1`, `-2` | The seeded shift enters before layer 26, so the last ten layers can sharpen it | Candidate with a seed |
| `random` | Random vector with mean, covariance and length of the map's targets | Negative control |

- 16 seeds for each seeded form. Equal seeds give equal noise. The dominant token of a `soft` row is therefore the token of the `hard` row, as long as the rows before agree.
- The shift applies to the first row only. The later rows follow from it.
- **Twin:** every row is repeated with its reference token in its place: the dominant token for `mean` and `soft`, the nearest vocabulary entry for `map` and `random`.
- **One row or several:** all measures are repeated with the first row alone.
- The end of a draw is read with the output matrix, also for `map`. This is a diagnostic. A production form would need a fixed number of rows or its own end signal.

| Request | Text | Reason |
|---|---|---|
| `place` (**main**) | `P, specifically a` inside the prompt | Place of the slots, widest choice so far |
| `ask` | Instruction, answer after the assistant header | 90% valid tokens, so errors of selection matter less |

## The linear map

- **Input:** the state after the last layer and the final norm, at the position before a token. **Target:** the input embedding of that token. The targets come from the vocabulary, the runtime does not use it.
- **Pairs:** names of the 102 training categories, without the withheld fifth. The kind is announced first (`One kind is N. P, specifically a N`), so the next token is known. A fit on unannounced names would learn the average of a category by construction.
- **Solution:** both sides centered, ridge regression in closed form. The weight is chosen from five values on every fifth training category, by the cosine to the target. Reported: rank, condition number, participation ratio.
- **Output length:** set to the median length of the targets, because ridge regression shortens vectors.
- **Seeded shift:** Gaussian, with the covariance of the announced states around the mean of their category. The factor 1 is the natural deviation.
- **Average or choice?** For a generic prompt, the output is compared with the probability-weighted mean and the average name of the category. For announced development names, the nearest token must be the right one. Tokens that occur in the fit are reported apart.

## The encoder as a reader

After the rows, the encoder gets one of these questions. The rows cannot see it, so their states do not change.

| Question | Content |
|---|---|
| `kind` | Which specific kind is named directly before? `none` is allowed |
| `repeat` | Repeat the last words. It names no category |
| `member` | Which member of the category was mentioned last? `none` is allowed |
| Yes or no | Is it a specific member of the category? |

Known answers for the 12 development categories:

| Rows | A useful reader |
|---|---|
| `real`: tokens of a listed name. No development name was used in the fit | accepts, names it |
| `rebuilt`: map output where the name was announced | accepts, if the map can build a vector |
| `wrong_category`: names of the next category | names it, and denies the membership |
| `average` of all names with equal token count, `blend` of two names | rejects |
| `random` | rejects |

- **The reader is usable** if `real` rows reach 80% and `average`, `blend` and `random` rows stay at 20% or less. This is read for the two questions alone, and for the questions together with the state.
- A repeated kind is valid for each single row. No question about one row can notice the repetition. Diversity therefore needs a measure over seeds.

## Decision

- **Read:** `kind` and `repeat` give the same answer, and it is not `none`.
- **Carried:** read, and the fused state is clearly nearest to the ordinary state of the *answer* in `P, answer`. The margin is the one of the slot experiment (0.588). It needs equal token counts, so it is a lower limit.
- **Valid:** a listed name or an answer with the label `valid`. Labels are written for new answers without form or count, and committed before the counts are read. Earlier labels are reused.
- 12 development categories decide. `tropical plants` and `a geological formation` are described only.

| Verdict of a form | Rule |
|---|---|
| **varied kinds** | At least 25% valid carried draws, 3 different kinds in the median category, and more than `random` over categories (sign test, p ≤ 0.05) |
| **a kind, without variety** | The same without 3 kinds |
| **not shown** | Otherwise |

Second reading, without validity: a form **communicates one kind** if its carried share is at least 25% and at least half of the share of `hard`. It **acts like its nearest token** if the twin gives the same answer for 80% of the carried draws. If `hard` has less than 25% valid carried draws, the request gives no valid reference and its negative results are not read.

| Result | Reading |
|---|---|
| `map` with a shift: varied kinds | Feedback without a vocabulary step is possible. An image test of these states comes next |
| `rebuilt` works, `map` with a shift does not | The vector is no obstacle. The selection is missing |
| `rebuilt` fails | This linear map cannot build a vector. Nonlinear maps stay open |
| `soft` works only at low temperature | Concentration is needed. This is **not** proof that a vocabulary token is needed |
| One row fails, several rows work | The kind needs a sequence |
| Rows are read, but the state does not match | The encoder understands a vector that Krea 2 would not receive as a name |
| The reader accepts averages or random rows | It is no training objective in this form |

No result here shows an effect on images.

## Chains

The encoder lists far more kinds than it samples, because every item sees the earlier ones. Chains ask for one more kind four times, with `, a` between them. The earlier rows stay in the context as vectors. Forms: `hard`, `soft-0.5`, `map`, `map-last-1`, 8 seeds, request `place`. Measure: different kinds and repetitions in a chain. `map` has no seed, so any variety in it comes from the context alone.

## Vocabulary dependence

For every row: nearest vocabulary entry, cosine and length rank, effective number of contributing entries, same answer as the twin, similarity to the twin at each of the 12 taps, and distance to it after the fusion. For `map` and `random`, the number of entries describes the state before the row, because the vector has no weights.

## Limits of time and order

- **15 minutes for the whole process, with loading. It starts no new part that would pass 13 minutes.** Results are written after every part.
- Order: map, reader, `place` for all prompts, `ask` for all prompts, chains. If time runs out, chains are lost first, then `ask`. Expected before the run: 7 to 11 minutes. Measured: 8.8.

**Left out for the budget:** several rows computed at once from one state, nonlinear or trained maps, vectors that are searched to deceive the reader, more wordings of the request, the later mixing of tokens in Krea 2's text stage, and the training categories as test. A negative result says nothing about them. The 24 near and far test categories and all held-out hierarchies are not used.
