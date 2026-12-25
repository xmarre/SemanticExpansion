# Protocol: does the code of a kind follow the encoder's own choice?

**Status: done, [result](../results/krea2-encoder-translation.md). The text below was fixed before the run.** Code: `semantic_expansion/slots/encoder_translation.py`. Plan: `experiments/encoder-translation.json`. One run with the frozen text encoder of Krea 2, at most 180 s from process start to exit, loading included. The runner stops at 160 s. No gradient training, no images, no downloads. Preparation, fits and scoring run on the CPU.

**Hypothesis.** The frozen encoder makes the choice of a kind. One fixed map translates its state into a stored representation of this kind. The map does not choose.

**Main question.** Two semantic seeds change the confident answer of the encoder for the *same* category. Do the two translated codes become the codes of these two kinds? A map that always gives the category's usual kind can look valid and clear, and it must fail here.

Before: seeded changes give [1.6 to 2.1 different confident valid kinds](../results/krea2-encoder-sites.md) for each category, and the last request row carries a named kind only after layer 35.

## Inputs, targets and maps

- **Request:** `Subject: <category>. Which specific kind is it? Answer with the name only.` A named request has `<kind>, <category>`.
- **Input:** the last request row at the output of layers 32 and 35, the last two layers that Krea 2 reads. Main input: both. Each layer alone comes from the same pass. Layer 35 stands directly before the prediction of the next token, so its state can be specialized for it.
- **Target:** the stored 512-value code of the kind's own name rows after its category.
- **Two closed-form fits:** ridge regression, and ridge regression on 8,192 fixed random cosine features. One map for all categories.
- **Fitted rows:** named requests of training categories, without 100 categories drawn at random. A row takes part only if the encoder's answer starts with the first token of the named kind.
- **Choice of the ridge weight, of the width of the random features and between the two fits:** right kinds in training categories that a part of the fit did not see, three parts. The compared codes are those of fitted kinds only. No reference and no kind of an evaluation category has a part in it. Mean and spread of the inputs come from fitted rows.

**At runtime the map would read states only.** The list of references gives targets for the fit and answers for the judgment. It gives no choice and no retrieval. Complete answers are generated only for the judgment.

## Comparisons

| | Shows |
|---|---|
| **Code of the unchanged request** | What the category gives without a seed |
| **Linear map from the prompt** ([earlier](../results/krea2-neutral-references.md)) | The same, from the prompt alone |
| **Codes exchanged at random between confident seeds of one category**, 100 times | What valid codes of this category give without the right pairing |
| **Embedding of the most likely first token**, both maps fitted in the same way | What the next token alone gives. This arm reads the vocabulary and is a diagnosis only |
| The same embedding and the generic state after layer 35 | Next token and category together. The strictest test of what else the state holds |

## Requests, reported apart

1. Named, training categories in the fit: withheld kinds, and a sample of fitted rows.
2. Named, 100 training categories left out of the fit.
3. Named, all 132 unseen categories that are not reserved. The 25 reserved categories are neither read nor used.
4. Generic, unchanged.
5. Seeded, 32 seeds for each of the 132 unseen categories, and for 64 training categories inside and 64 outside the fit. The training categories separate the change from a name to a free choice from the change to a new category.

**Seeds:** one random direction for each semantic seed, the same in all categories, added to all category rows after layer 11. The strength is set for each category to a mean divergence of 0.25 bits in the next token. Random directions, because structured ones showed no advantage at this place.

## Judgment

A code is compared with the 13,754 neutral references. **Exact:** the nearest reference is the intended kind. **Clear:** its distance is at most 0.75 of the next one. Exact stored codes must find their own kind in at least 80% before the run starts. Their own values stand beside all others: about 96% exact, 79% clear.

An answer counts if it is a complete kind. Unlisted answers of unseen categories, and the nearest kinds of the main codes and of the linear map there, are read blind in one list without their source. The letters are published before any value is computed. **Confident:** the most likely complete answer has at least 0.5. Valid answers without a reference are counted apart and are not failures of the map.

**Main value.** For two seeds of one category with different confident valid kinds A and B: is code A nearer to reference A than to B, *and* code B nearer to B than to A? Mean over seeds, then over pairs of kinds, then over categories. A constant code gives 0, unrelated codes about 25%. Second value: exact kind of confident alternatives to the unchanged answer.

| Verdict for seeded choice | Rule, unseen categories |
|---|---|
| No statement | Fewer than 15 categories with two confident valid kinds |
| **Follows** | Main value at least 70%, above random pairing (95% interval of the difference over categories above 0), and alternatives exact in at least 50% |
| Follows in part | Main value above random pairing and alternatives more often exact than with the unchanged code, both intervals above 0 |
| Does not follow | Otherwise |

**Named requests transfer** if the exact kind is found in at least 50% of the named requests of unseen categories, mean over categories.

Also reported: right kind among the first five, valid nearest kind, distance to the stored code, codes that stay at the original kind, exact kind by probability of the answer, and the unconditional value over all seeds. This last value counts different valid and clear kinds for each category, with no answer removed.

## Beyond the next token

The tokenizer sorts each name among all references: one token, unique first token, shared first token, two or more shared tokens. Inside each group with one first token: is the own kind nearest, against chance and against the two first-token arms? For seeds: the main value for pairs that share their first token.

## New categories and new kinds

| | Fitted map | Space of the codes and earlier readers |
|---|---|---|
| Fitted training rows | seen | seen |
| 100 training categories left out | category not seen, a kind can be seen in another category | seen |
| Withheld kinds of training categories | not seen unless in another category | not seen unless in another category |
| Unseen categories, kind in the fit | category not seen | kind seen after another category |
| Unseen categories, kind not in the fit | not seen | not seen, except kinds that stand only in the 100 categories |

New kinds are also split by their first token: does it begin a fitted kind or not?

## Named against seeded states

For each seeded answer whose kind was also named after this category: similarity of the two states, relative to the mean named state of the category, against the named states of the other kinds.

## Reading of the outcomes

| Named | Seeded | Next |
|---|---|---|
| transfers | follows | A small image test with exactly these saved states, before any training |
| transfers | does not follow | Named and seeded states differ: align them first |
| does not transfer | does not follow | Assess several positions, feedback or a stronger map |

A failure does not show that the state holds only the next token. Capacity of the map, number of examples, loss in the target code, ridge weight and the change from names to a free choice remain possible reasons. Codes near a reference do not show what an image contains.
