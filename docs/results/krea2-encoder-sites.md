# A known kind takes effect only through the rows of its name, or in the last layers before the answer

Evidence class: exploratory, 95 kinds in 24 categories used in earlier tests, one question. Rules were fixed before the run ([protocol](../experiments/krea2-encoder-sites.md)). 102 s from process start to exit, of 120. No training, no images. The 25 reserved categories stay unread.

**Results by the fixed rules**

1. **All name rows, written over the category words, carry the kind** from the embedding to layer 23, best at layer 11: 87% of the kinds whose donor is correct.
2. **Category rows that have read a name carry almost nothing:** at most 10%, at every layer. The [image test](krea2-category-screen.md) found the same for the image model.
3. **The last request row carries the kind only at layer 35** (61%), directly before the answer.
4. **Seeds at the best place give more committed valid kinds than the unchanged encoder.** Structured directions show no advantage over random ones, and the diversity equals sampling at temperature 1.5.

**What this means:** the encoder does not turn the category into the kind at any tested row. It keeps the kind in the name's own rows and reads it from there at the end. The first result transports a name that was given. It is no evidence for an autonomous choice.

## Donors

| | |
|---|---|
| Requests that name the kind and answer with it, `<kind>, <category>` | **79 of 95 (83%)** |
| The name alone as the subject | 69% |
| Generic request already gives the kind | 5 of 95: stilton, india ink, ribeye, gold mine, waltz |

The question was chosen on 16 development categories: `Subject: <…>. Which specific kind is it?` (81% correct donors, against 56% and 52%).

The 16 failed donors stay in all unconditional values. Many answer with something close: "Fozzie Bear" for muppet, "Marchantia polymorpha" for liverwort, "N95" for dust mask. The strict rule for names counts them as wrong. 37 of 316 listed kinds have more tokens than their category and could not be placed, most of them for "a ham" (9 of 12) and "a hunting dog" (7 of 14).

## Transfer by layer

Share of kinds given as the complete name, **where the donor is correct**. Generic request: 6%.

| Rows \ after layer | words | 2 | 5 | 8 | 11 | 14 | 17 | 20 | 23 | 26 | 29 | 32 | 35 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **All name tokens → last category tokens** | **.73** | **.76** | **.78** | **.81** | **.87** | **.84** | **.85** | **.70** | **.66** | .28 | .10 | .10 | .06 |
| Last name token → last category token | .13 | .19 | .23 | .28 | .29 | .32 | .28 | .29 | .29 | .10 | .05 | .05 | .06 |
| Last category token after a name | .06 | .05 | .05 | .05 | .08 | .08 | .06 | .06 | .06 | .05 | .04 | .05 | .06 |
| All category tokens after a name | .06 | .04 | .05 | .05 | .10 | .10 | .10 | .10 | .10 | .06 | .04 | .04 | .06 |
| Last request token | .06 | .06 | .06 | .06 | .05 | .05 | .06 | .08 | .05 | .16 | .25 | **.51** | **.61** |
| Category after a name and everything behind | .06 | .05 | .06 | .05 | .13 | .14 | .15 | .16 | .19 | .42 | .47 | **.54** | **.61** |

Bold: at least 50%. All bold fields except the last request row at layer 32 also pass the second rule (interval of the gain over the generic request above 25 points; there its lower end is 24). Over **all** pairs, with failed donors: all name tokens 0.68 at the words, 0.78 at layer 11, 0.57 at layer 23. Last request row 0.51 at layer 35. Gain over the generic request at layer 11: +73 points [62, 82].

Name rows at the embedding gave exactly the scores of a request with these words, and rows replaced by themselves changed nothing.

### Words or meaning?

- **Mostly the words.** At the embedding, the change *is* a substitution of the prompt, and it reaches 73%. Layer 11 adds 9 points over all pairs [−1, 20], which is not clear.
- **A part of the identity collects in the last name row.** For names of several tokens this one row is only the last piece of a word at the embedding (9%), but gives the complete name in 24 to 28% at layers 8 to 23. The gain of layer 14 over the embedding is +15 points over all pairs [3, 27]. The identity is not complete in one row.
- **Why the category rows fail:** the encoder has no need to copy the name into them, because the later tokens can read the name rows directly. The curves fit a reading between layers 23 and 32: name rows lose their effect there and the last request row gains it.

**Smallest reliable change:** all rows of the name, 2.4 on average, at one layer up to 23. One row is not enough before the last layers.

## What reaches the rows that Krea 2 reads

Changed at layer 11, read at layer 35. 0 = generic request, 1 = the row or rows of the named request:

| Rows | Last category row toward the name row | All later rows toward the named request | Own category still nearest of 24 | Encoder answers with the kind |
|---|---|---|---|---|
| All name tokens | 0.94 | **0.70** | 90% | 87% |
| Last name token | 0.76 | 0.49 | 91% | 29% |
| All category tokens after a name | 0.08 | 0.13 | 100% | 10% |

- **Changes last.** A name row keeps its content through all later layers. The later request rows follow step by step: 21% at layer 14, 57% at 26, 70% at 35.
- **Category rows forget.** After a change at layer 11 they keep about a third of it at layer 35, because the later layers recompute them from the generic words.
- **The category is kept in most cases**, but directly after an early replacement only 49% (layer 5) to 80% (layer 11) are nearest to their own category.
- **A layer at or before the change stays generic.** A change at layer 11 leaves the taps 2, 5 and 8 as they were. Krea 2 reads these too.

**These are measures of states, not of images.** The movement of 0.49 beside only 29% correct answers shows how little such a value says about the kind.

## Seeds at the best place

All category rows after layer 11, 24 seeds, 15 of 24 categories before the time limit, a random subset.

| | Unchanged | Kind directions | Random | Unchanged, temperature 1.5 |
|---|---|---|---|---|
| **Different committed valid kinds over seeds** | 0.60 | **2.13** | 1.80 | – |
| Committed valid kind other than the original, share of seeds | 0 | 0.10 | 0.09 | – |
| Another highest answer | 0 | 0.41 | 0.41 | – |
| Highest answer valid | 0.87 | 0.76 | 0.81 | – |
| Valid share of draws | 0.81 | 0.74 | 0.76 | 0.73 |
| Too general / related / unrelated | .11 / .04 / .04 | .11 / .09 / .07 | .10 / .07 / .08 | .09 / .04 / .15 |
| Different valid kinds in 64 draws | 5.5 | 8.0 | 8.7 | 7.9 |
| Divergence of complete answers, bits | 0 | 0.23 | 0.24 | – |

**Two questions, two answers**

1. **Absolute: yes, for both kinds of direction.** More different committed valid kinds than unchanged: +1.5 [0.9, 2.2] for kind directions, +1.2 [0.7, 1.7] for random ones. The valid share stays above 80% of the original.
2. **Structured against random: no advantage shown.** Different committed kinds +0.33 [0.00, 0.60], share of committed other answers +0.01 [−0.04, 0.04]. The strengths match for complete answers.

**The seeded change does not repeat the change that worked.** Known kinds came as a different row at each place. The seeds add *one* vector to all category rows, with directions from the last name row, which alone does not carry a kind. So this result counts against one shared vector, and not against the place.

The same pattern appeared at the last request token at layer 26 ([result](krea2-encoder-choice.md)). **Two very different places, equal behavior:** a push of any direction lets the encoder decide differently among kinds it already considers. The mechanism is the encoder's own, and the direction hardly matters.

## Can the encoder choose while an adapter transmits?

**This division of work is plausible, and a part of it is now supported.**

| | Learned selector so far | Encoder chooses, adapter transmits |
|---|---|---|
| Knowledge of which kind fits a category | Learned from 1,024 training categories. Codes for new ones lie [between kinds](krea2-clean-code.md) | Already in the encoder |
| Source of variety | Learned flow | Seeded push inside the encoder, no direction learned |
| What must be learned | Category → kinds *and* a clear decision | Answer state → rows of a name, one map for all categories |
| Open risk | Known failure on unseen categories | A clear answer state may not hold the kind in a form that a small map can read |

- **Supported:** a push gives other confident valid kinds without a name or a lookup. The last request row at layer 35 alone makes the encoder write the complete name in 61% of the cases (names of several tokens: 60%). So one row holds enough for the encoder itself, given the category.
- **Supported:** Krea 2 needs the rows of a name. It draws a kind from added [name rows](krea2-added-tokens.md) and from [rows rebuilt from a code of 512 values](krea2-rebuilt-states-wide.md), but not from category rows.
- **Not shown:** the step between them, from the answer state to that code. An earlier linear map from such a state to the vector of the [next word](krea2-continuous-feedback.md) failed, with few training tokens and without a decided state. A state with two likely kinds would give a mixture, so the push must first make the encoder decided.
- **Limit of the choice:** only 9 to 10% of the seeds give a *confident* other valid kind. This variety equals temperature 1.5 and is no expansion beyond what the encoder considers.

## Recommendation

**Done: [result](krea2-encoder-translation.md).** Named requests transfer to unseen categories, the encoder's own seeded choice is not followed.

**Test the missing step alone: can the answer state of the encoder be translated into the code of a kind, for categories the translation never saw? Not authorized.** No images. At most 3 GPU minutes with loading, with two closed-form fits and no gradient training.

- **Input:** the last request row after layers 32 and 35. **Target:** the stored 512-value code of the kind's name rows, for which a reader to Krea 2 exists.
- **Fit** on named requests of training categories: ridge regression, and the same with fixed random nonlinear features. One map for all categories.
- **Test on unseen categories,** three inputs: named requests (upper limit), the generic request pushed by seeds where the encoder is confident, and the same where it is not.
- **Baseline:** the present linear map from the generic prompt. **Values:** right kind and clarity with [neutral references](krea2-neutral-references.md), beside the share that the encoder itself answers.
- Known names enter the training and the judgment only. At runtime, there is a state and a map, no name, list or word.

| Outcome | Next |
|---|---|
| Named *and* confident seeded states give clear, right codes | The division works in the encoder. Images from these codes, a small number |
| Named states do, seeded states do not | The push gives no state like a real decision. Work on the decision |
| Not even named states do | The answer state holds the next word, not the kind. This route ends, and the choice must be made over several rows |

Main risk: the third outcome. The answer state is made to predict the first word of the answer. A later path must also fix or infer the number of rows of the kind without knowing the name.

## Limits

- One question, chosen for correct donors. The bare image prompt was not tested. An image prompt has no question, so an answer state needs one extra pass of the encoder.
- Name rows are placed right-aligned, and other category words can stay in front of them ("a hunting" + name). Names longer than their category were left out, which removes many kinds in short categories.
- In the donor, the name follows `Subject:` directly. In the generic request it stands at the end of the category, so it moves right by the difference in length.
- Part 2: 15 categories, one random subspace, one strength, one reader. The reader is a language model that knows the project and wrote the test, and saw no source, count or probability.
- The place for part 2 was chosen with known kinds of the same categories.

Files: [`results/krea2-encoder-sites/`](../../results/krea2-encoder-sites/) with `donors.json`, `transfer.json` (every answer), `rows.npz`, `seeded.json`, `blind.txt`, `letters.txt`, `score.json` and `run.json`. Code of the run: commit `82be011`.
