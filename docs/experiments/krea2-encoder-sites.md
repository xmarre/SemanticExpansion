# Protocol: where in the frozen encoder does a known kind take effect?

**Status: done, [result](../results/krea2-encoder-sites.md). The text below was fixed before the run.** Code: `semantic_expansion/slots/encoder_sites.py`. Plan: `experiments/encoder-sites.json`. One run with the frozen text encoder of Krea 2, at most 120 s from process start to exit, loading included. The runner stops at 108 s. No training, no images, no downloads.

**Questions.** (1) At which rows and depths does a state from a request that *names* a kind make the generic request answer with this kind? (2) Only if such a place exists: do seeded changes there give more valid, confident kinds than the unchanged encoder, and do structured directions beat random ones?

The [test before](../results/krea2-encoder-choice.md) changed the last request token at layer 26. States of named requests rarely set the kind there, and it was not measured whether these requests gave the kind themselves.

## Requests

- **Generic:** `Category: <category>. <question>`
- **Donor:** `Category: <kind>, <category>. <question>`

Both hold the same category and question tokens. The name comes first, so its rows never see the category (the encoder is causal), and the category rows behind it have read the name. One donor request therefore gives all states: name rows, category rows after a name, and the last request row.

**Question:** the best of three wordings on 16 development categories, by the share of donor requests that answer with the complete kind. A wording counts only if the generic request gives a listed kind in at least 25% of these categories.

## Donors are checked first

Every donor request answers by itself before any state is moved. All pairs stay in the evaluation. Reported: unconditional donor accuracy, transplant accuracy over all pairs, transplant accuracy where the donor is correct, pairs whose generic request already gives the kind, and the gain over the generic request.

**Pairs:** up to four listed kinds from each of the 24 categories of the test before, drawn at random before any measurement. A kind is eligible if it has at most as many tokens as its category. Longer names cannot be placed without averaging or lengthening the prompt. Their number is reported. The 25 reserved categories are neither read nor used.

**A kind counts only as a complete name** in the most likely complete answer. Case, article and plural do not count, and an addition such as `Ribeye steak` is accepted. The summed probability of three spellings with the end of the answer is reported beside it.

## Places

| Donor rows | Go to | Rows |
|---|---|---|
| Last name token | Last category token | 1 |
| All name tokens, in order | Last category tokens, right-aligned. Earlier category tokens stay | tokens of the name |
| Last category token after the name | The same token | 1 |
| All category tokens after the name | The same tokens | tokens of the category |
| Last request token | The same token | 1 |
| All category tokens after the name and everything behind | The same tokens | all from the category on |

**Points:** the output of the embedding and of the layers 2, 5, …, 35, the 12 layers that Krea 2 reads. All 6 × 13 combinations run for every pair, so the complete curve is kept.

**Downstream:** a changed row replaces the state after the layer. All later layers recompute this row and every row behind it. Rows before it cannot change. Position information enters only in attention, relative to the new place. Category rows of the donor stood further right by the length of the name and a comma. Rows are never averaged.

**Words or meaning.** Name rows at the embedding *are* the words of the name: this is prompt substitution, and it serves as the check of the method. Early layers stay close to it. Two values separate later meaning from it:

- **One row for a name of several tokens.** At the embedding this is only the last piece of the word. If one row carries the complete name at a later layer, the encoder has collected the identity there.
- **Category rows after a name.** They hold no name token at all.

## Check

Name rows at the embedding must give the same scores as a request with these tokens, and a row replaced by itself must change nothing. Limit: 1.0 in log probability. Else the run stops.

## What reaches the rows that Krea 2 reads

For every change, at all 13 points: movement of the last category row toward the category row after the name and toward the name row (0 = generic, 1 = arrived) with cosine, movement of all later rows toward the named request, whether the own kind is the nearest among the kinds of the category, and whether the own category is still the nearest of 24. These values describe states. They do not show that the image model would draw the kind. An [image test](../results/krea2-category-screen.md) with category rows after a name gave 0 of 8 images for each of two plants.

## Rules for part 1

A place **carries** the kind if the transplant is correct in at least 50% of the pairs with a correct donor, **and** the 95% interval over categories of the gain over the generic request lies above 25 percentage points.

| Result | Reading |
|---|---|
| Nothing carries | Counts against these rows, depths and this construction only |
| Only name rows at the embedding carry | Prompt substitution, no evidence for a place of choice |
| A later point carries | A place where a *known* kind takes effect. No evidence for an autonomous choice |

## Part 2, only if a later point carries

**Place:** category rows before others, then the fewest rows, then the highest accuracy, then the earliest layer. The embedding is excluded.

24 semantic seeds. **Kind directions:** 32 main directions of differences between kinds *within* 300 training categories at the donor row of this place. Kinds listed by an evaluation category do not enter. **Random directions:** 32 random orthogonal ones with the same spectrum and coefficients. Mean divergence of the next token matched for each category at 0.25 bits, or at the highest value of the weaker arm. Divergence of complete answers is measured apart, on the ten most frequent answers of the unchanged encoder and the rest.

Also: the unchanged encoder and the unchanged encoder at temperature 1.5, with equal numbers of real draws (96, compared in subsets of 64). Unlisted answers are read blind, and the letters are published before any value is computed.

**Two separate verdicts:**

1. **Absolute, for each kind of direction:** more different committed valid answers over seeds than unchanged (interval above 0), with at least 80% of its valid share. Committed: the most likely complete answer has at least 0.5.
2. **Structured against random:** an advantage needs a larger share of committed valid other answers *and* more different ones, both intervals above 0. If the divergence of complete answers differs by more than a factor of 1.25, there is no statement.

The place is chosen with known kinds of the same categories. This does not use the seeded results, but the categories are not independent. Categories run in a random order. A stop by time leaves a random subset, and its size is reported.
