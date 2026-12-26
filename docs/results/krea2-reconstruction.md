# Rebuilding input vectors: a general rule works for single words, not yet for names

1. **A rule can build a usable vector for a word that it never saw.** From the state before an announced word, the nonlinear rule rebuilt 68% of 200 unseen words, the linear rule 36%, random vectors 0%. "Rebuilt" means that the encoder names the word and the state after Krea 2's fusion matches it.
2. **It does not work for the names of the development categories.** This was the deciding part. The state matches the right name in 7% (linear) and 2% (nonlinear) of cases.
3. **The nearest vocabulary entry is a poor test.** Only 21% of the vectors of point 1 are nearest to the right token. In the other direction, a vector with a large random error keeps the right nearest token and loses its function.
4. **Mixing texts was a larger problem than linearity.** A linear rule from one text alone finds the right token as often as a nonlinear one.

**The words were announced.** Nothing here shows that a generic prompt can select a kind. No images, no gradient training. Protocol: [`krea2-reconstruction.md`](../experiments/krea2-reconstruction.md). Data: [`results/krea2-reconstruction/summary.json`](../../results/krea2-reconstruction/summary.json).

## Fixed decision

| Part | Reader | Linear | Nonlinear | Verdict |
|---|---|---|---|---|
| **Names of 12 development categories, `place`** (decides) | No question passed | State matches 7% | 2% | **Not readable** by the protocol |
| The same, `ask` | No question passed | 7% | 2% | Not readable |
| Unseen names of seen tokens, `place` | – | 22% | 17% | Not readable |
| **200 unseen single words, `plain`** | Passed | **36% rebuilt** (29 to 42) | **68% rebuilt** (61 to 74) | Partly, rebuilt |

Ranges are 95% Wilson intervals over words.

**The names fail also without a reader.** "Rebuilt" needs the matching state as well, so it cannot be above 7% and 2%, whatever a reader would have said. The limit for "partly" is 25%.

### Why no question passed for names

| Rows | Names the target, `place` | `ask` |
|---|---|---|
| Real names | 90 to 98% | 100% |
| Another member, another category, random | 0% | 0% |
| No rows | 0% | 0 to 4% |
| **Average of two to four members, the target included** | **15 to 24%** | **17 to 28%** |

**This is a fault of the control.** An average of four names, one of them the target, gives the target in 25% of cases by chance, if the reader picks one of them. The limit was 10%. Several questions did separate the target from every row without it: `after` and `member` at `place`, `member` and `said` at `ask`. By the protocol, all answers for names were left out, and they were not collected later.

What the check shows about the reader in general:

- **It does not guess from the category.** With no rows, five of the six questions never give the target. `ends` at `ask` guesses a member in 25% of cases.
- **It recognizes another valid member as such**, in 90 to 100% of cases.
- **It accepts averages as members** in 32 to 64% of cases. As a judge of validity in general, it stays weak.

## Vectors

Right nearest token, encoder text and announced word as in the fit. The last two columns are the closed-form rules.

| Set | Text | Encoder ranks it first | Linear | Nonlinear |
|---|---|---|---|---|
| Seen words | `plain` | 8% | 3% | 51% |
| Seen words | `new` (never fitted) | 0% | 5% | 16% |
| **Unseen words** | `plain` | 8% | 1% | 23% |
| Unseen words | `place` | 1% | 0% | 1% |
| Unseen words | `ask` | 43% | 4% | 3% |
| Unseen words | `new` | 0% | 5% | 13% |
| Unseen names of seen tokens | `place` / `ask` | 70% / 88% | 18% / 45% | 29% / 41% |
| **Unseen names of unseen tokens** | `place` / `ask` | 74% / 86% | 9% / 16% | 8% / 10% |

- **The state holds more than the encoder would say.** At `plain`, the encoder ranks the announced word first in 8% of cases (6% of the 200 judged words), and the nonlinear rule still rebuilds 68%. So the rule reads a trace of the announced word, not only a prediction.
- **A certain prediction does not help the rule.** For unseen name tokens with a probability above 90%, it is right in 13% (`place`) and 20% (`ask`) with the linear rule. The encoder's own projection reads the token from the same states. **So the information is there, and the rule misses it.**
- Later tokens of a name are rebuilt more often than the first one (14% against 2%, linear, `place`).

## Function against nearness

Error of known size against the errors of the rules. State match on `words, plain`:

| Vector | Centered cosine | Right nearest token | State matches |
|---|---|---|---|
| Random error | 0.50 | 100% | 9% |
| Random error | 0.35 | 97% | 1% |
| **Nonlinear rule** | **0.35** | **21%** | **79%** |
| Random error | 0.23 | 80% | 0% |
| **Linear rule** | **0.23** | **0%** | **47%** |

- **The errors of the rules are harmless ones.** At the same cosine, a random error destroys the function. The rules leave out much of the vector that carries little meaning for the encoder.
- **The second pass repairs such vectors, and only such vectors.** Similarity to the real states rises from 0.62 at the first tap to 0.84 in the middle and 0.80 at the last one (nonlinear). With random errors of the same size it does not rise overall: 0.36 at the first and 0.27 at the last tap.
- **Limit for random errors** (names, `place`): the state still matches in 100% at cosine 0.9, 98% at 0.8, 85% at 0.7 and 13% at 0.5.
- Failures at names are not repaired: similarity stays between 0.25 and 0.47.
- Typical wrong answers are related words or wrong forms: `invading` gives `invasive`, `injust` gives `injustice`.

**Related forms do not carry the result.** Words with another form in the fit are rebuilt in 67% (150 words), words without one in 68% (50).

## Why names fail

An analysis on the saved pairs, **chosen after the results were seen**. Right nearest token when the rule is fitted on one text alone:

| Fitted on | Unseen words, same text | Unseen words, `new` | Unseen name tokens, `place` | Unseen name tokens, `new` |
|---|---|---|---|---|
| All three texts, linear | – | 5% | 9% | 9% |
| `plain`, linear | **66%** | 23% | 7% | 9% |
| `plain`, nonlinear | 68% | 40% | 4% | 11% |
| **`place`, linear** | 13% | **56%** | 12% | 24% |
| `place`, nonlinear | 25% | 28% | 6% | 7% |
| `ask`, linear | 2% | 0% | 3% | 7% |

- **A linear rule for unseen words exists, and it carries over to a text that no fit used.** The mixed fit hid it.
- **Nonlinear features mainly help to keep the texts apart.** In one text alone, they give no clear gain.
- **Likely reason for the harm of the mix (not tested):** `ask` wants the capital form without a space, the other texts the small form with a space. The rule from `ask` gives the right first token in the other texts in at most 0.1% of cases.
- **Pairs with an expected word do not fix names.** Fits on tokens that the encoder ranks first, or on its own first choice without any announcement, reach 1 to 7% there.

| Possible limit | Finding |
|---|---|
| Too little information in the state | **No.** The encoder's projection reads 74 to 86% of these tokens |
| Poorly conditioned estimate | **Not the main limit.** Whitening, other ridge weights and removal of strong directions change nothing or make it worse |
| Too few tokens | **Contributes.** Name tokens: 0, 1, 2, 6 and 13% with 1,800, 3,700, 7,400, 14,700 and 29,600 tokens (linear, `place` and `ask`). The curve still rises |
| Dependence on the text | **Yes, strong.** See the table above |
| Too simple a function | **Not shown for single words in one text.** Open for names |
| One vector for each token | **Contributes.** 138 of 149 names need two or more right vectors |
| Predicting and representing a token are different tasks | **Fits the data, not proven.** Certain predictions are not easier to turn into vectors |

## Geometry

| Property | Earlier fit | This fit |
|---|---|---|
| Pairs, different tokens | 5,609, 2,377 | 69,101, 29,620 |
| Participation ratio of the states | 8.9 | 3.9 |
| Condition number without ridge | 6.7 × 10⁷ | 7.9 × 10⁷ |
| Chosen ridge weight | 1, edge of the range | 0.001, inside the range |
| Effective rank | 560 | 2,530 of 2,560 |

- **More data did not improve the condition, and the condition was not the limit.** The added data support almost all directions, so a small ridge weight is enough.
- **The text dominates the states.** For words read in all three texts, 69% of the variance comes from the text and 17% from the word. The strongest direction holds 68% of the variance, and 99% of it is the text. Removing it does not help a mixed fit.
- **The test names lie outside the center of the fit.** The 64 strongest directions hold 78% of the energy of the fit, 82% for the unseen words and 50% for the names.
- Targets are spread widely: participation ratio 757.

## The encoder's own matrix as a rule

E is the input matrix and also the output matrix. Right nearest token for unseen words and names:

| Rule | Unseen words | Names |
|---|---|---|
| EᵀE without a fit | 0% | 1% |
| Centered or weighted, powers 0.5 to 1.5, ranks 64 to 1,024 | 0% | 0% |
| One fitted number for each direction | 0% | 0% |
| Ridge fit that starts from EᵀE | 1% | 13% (the same as from zero) |
| *Reference:* expected vector, full vocabulary | 17% | 80% |
| *Reference:* 32,768 random entries, target among them or not | 4% | 18% |
| *Reference:* 32,768 random entries, target left out | 0% | 0% |

- **EᵀE is not the way back.** The fitted linear map and the covariance of E have a cosine of 0.26. The way from a state to an input vector is learned and is not a mirror of the output matrix.
- **A compressed list and a compressed operator differ here.** A list cannot return an entry that it lacks. The fitted operator does this for unseen words, with 6.6 million numbers against 389 million in E.
- **What E would still need for a choice:** a sharp nonlinearity over a set of alternatives, plus a seed. With all entries this is the softmax over the vocabulary. With learned codes it needs codes that combine, because a code for each kind is a list again.

The encoder also read the best rule from E on the CPU. It equals the linear fit in every measure.

## Architecture

**Exact reconstruction of vocabulary vectors is a useful diagnostic and too strict as an objective.** Vectors without the right nearest token work, and vectors with it can fail. The objective must stay behind the second pass. This is no difference to the first trained module: its loss already compared the fused states after the second pass.

| Mechanism | After this result |
|---|---|
| **Learned nonlinear feedback, second pass** | **Leading.** General rules for unseen words exist, and the pass repairs their errors. It has to be trained on the fused state, in one fixed text, with a seed |
| Closed-form continuous feedback | Proof of principle only. It has no choice, and it fails for names |
| Several coordinated rows | **Needed for most names in the encoder's spelling.** Whether one row can hold a name of several tokens is open, and a loss on the fused state could find out |
| Operator from pretrained weights | Fixed forms rejected. As a start value it gave no gain |
| Learned distributed codes | Useful as the seeded choice inside the module. The codes must combine and must not stand for one kind each |
| Direct states without the encoder | Fallback. It loses the repair by the second pass and must learn all 12 taps |
| Changes in the image model | Not informed by this test. Second line, if text states cannot give variety |

## Recommended next step

**Train on breadth, and give the generator the encoder's expectation.** In the first trained module, the input vectors depended on the seed and the row count only. The category reached the rows through the encoder's attention to the prompt. The proposed generator reads a state of the prompt before it writes a row. The first module learned 102 categories and reached 0.8% on unseen ones. It was unclear if it had too few categories or no general operation. Here, unseen outputs became reachable only with many different targets.

1. **Data from the encoder itself.** With an instruction, it [lists about 13 valid kinds](krea2-encoder-knowledge.md) for a category. The same frozen encoder can thus write training sets for thousands of categories. This is supervision only. Nothing of it exists at inference.
2. **Module:** state of the generic prompt and a seed give a few input rows. The encoder is unchanged, and the loss compares sets of fused states.
3. **Deciding comparison:** the same module with 100 and with about 2,000 categories, on new unseen categories.

| Outcome | Reading |
|---|---|
| Both fail on unseen categories | Breadth up to this size does not suffice with this training. At equal steps, the broad set also has fewer draws per category |
| Only the broad one transfers | This design needs breadth. It does not follow that the first module failed for this reason only. Then test images |
| Both transfer | Breadth above 100 categories is not needed for this design. The reason stays open, because the input of the generator, the data and the form of the loss all changed |

The design that followed is in [learned-feedback.md](../architecture/learned-feedback.md).

**The next step needs no GPU:** write this design with its loss, checks, new test categories and a time budget, and test it on tiny models. Training starts only with approval. Repeating the closed-form fit in one text is cheaper but not decisive, because it cannot answer the question of choice.

## Run and limits

- One GPU process: 172 s of 600 with loading. All parts complete, peak 58.7 GB on the card. CPU analysis: 38 and 32 minutes, no GPU. Model files unchanged.
- **The success concerns one text (`plain`), one token and words that were announced directly before.** It was not measured with a reader in a text that no fit used.
- "Unseen" words come from the vocabulary in rough order of frequency. Parts of words and code are among them.
- The state match compares with 200 words or 149 names. A larger set would make it stricter.
- The three texts have different numbers of pairs (21,151, 27,950 and 20,000), so their fits differ in more than the text.
- Settings for the fits on one text sit at the edge of the tested ridge range in four of six cases.
- Nothing here shows an effect on images.
