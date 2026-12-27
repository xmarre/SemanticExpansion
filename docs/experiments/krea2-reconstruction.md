# Can one general rule turn a prediction into an input vector?

**Status: complete (2026-12-24). [Result](../results/krea2-reconstruction.md).** Fixed before the run. No reader question passed for names, because the control `average` holds the target itself. Code: `semantic_expansion/slots/reconstruct.py`. Inference and closed-form fits only: no images, no gradient training, no downloads.

## Why

A second pass through the frozen encoder builds [complete states from a vector near a word](../results/krea2-continuous-feedback.md). The state before the word does not give this vector yet. A linear map, fitted on 2,377 tokens, stored these tokens and failed on others, even when the word was announced. This test repeats the reconstruction with about 20,000 words and strict splits.

**What a success would show:** a vector can be built when the identity is already given. It would **not** show that a generic prompt can select a kind. Rebuilding a vocabulary entry is also not yet hierarchical meaning.

## Order of the GPU run

| Step | Content | Stops |
|---|---|---|
| 1 | Reader check on known rows. The question is chosen and written to disk before any rule exists | If no question passes for a request, all answers for this request are left out. Vector and state measures stay |
| 2 | States before announced words. All pairs are saved for the CPU analysis | |
| 3 | Linear fit, then fit with fixed random features | |
| 4 | Second pass and reader, in the order of the table "Function" | No part starts if it can pass 8.5 minutes. The process ends at 10 minutes at the latest |

## The reader

48 names from 12 training categories, or 48 validation words. No later part uses them as a test. Three wordings for each request (`QUESTIONS` in the code).

| Rows | A useful reader |
|---|---|
| `real`: tokens of the target | names the target |
| `other`: another member of the category | does not name the target. This separates exact recognition from another valid identity |
| `wrong_category`: a name of another category | does not name the target |
| `average` of members, the target included | does not name the target |
| `random`: covariance and length of word vectors | does not name the target |
| `empty`: no rows | does not name the target. This shows guessing from the category alone |

- **A question passes** if it names the target in at least 80% of `real` rows and in at most 10% of each other kind of row. Among passing questions, the largest gap wins.
- **Reported apart: "valid member".** It also needs at most 20% listed members in `average`, `random` and `empty`. An exact reader that fails here can check a known target, but cannot judge validity in general.
- Blends of two names stay ambiguous for any reader, because both names are in them. They are judged by the state and by the dose test below.

## Splits

A key is a token without its leading space, capitals and simple plural. Splits hold out **keys**, so `cobra`, ` Cobra` and ` cobras` stay together.

| Set | Content | Role |
|---|---|---|
| Fit | Up to 20,000 lower-case words that are one token after a space, in vocabulary order, and half of the names of the training categories | Fit |
| Validation | 1,000 other keys | Selects every setting |
| Seen words | 1,000 fit words | Memory. In the context `new`: same token, new text |
| **Unseen words** | 1,000 other keys | **Unseen tokens** |
| Unseen names of seen tokens | Other half of the training names, if every token is in the fit | New combinations |
| **Unseen names of unseen tokens** | Names of the 12 development categories. All their keys are closed for the fit | **Decision** |

- A fit row whose target has a closed key is dropped, also inside longer words.
- Contexts of the fit: `place`, `ask` (as before) and `plain` (`A picture of a`). **`new` (`The sign on the wall says`) is never fitted.** Every context announces the word first.
- The vocabulary also holds parts of words and code. Token index stands in for frequency, because the model files hold no counts.
- Word forms other than a plural are not grouped (`run`, `running`). Unseen words can thus have relatives in the fit. The names are the stricter test only where their words have none.
- The exact numbers of words, tokens and pairs come from `prepare` and are in the result.

## Fits

| Rule | Input | Settings, chosen on validation words |
|---|---|---|
| `linear` | State behind the last norm | Centered, or centered and divided by the deviation of each dimension. Eight ridge weights, 10⁻⁴ to 10³ |
| `nonlinear` | The same state, plus 8,192 fixed random features | Cosine features with three widths, or rectifiers. The same weights |

- Target: input vector of the announced token. Output length: median length of a word vector.
- Selection: most right nearest tokens on validation words, then the centered cosine.
- One nonlinear family is tested. Its failure says nothing about learned, deeper or recurrent functions.

## Measures

**Vectors**, for each set and context: nearest token, cosine to the target, centered cosine. Each one also apart for:

- **Tokens that the encoder itself ranks first, and others.** Only in the first group is an error a fault of the rule. The encoder's own output projection is the reference.
- Four levels of the encoder's probability, first and later tokens of a name.

**Function**, in a text that never names the target:

| Part | Names | Forms |
|---|---|---|
| **`names, place`** (decides) | 12 development categories | `real`, `linear`, `nonlinear`, `predicted`, `other`, `wrong_category`, `average`, `random` |
| `names, ask` | The same | The same |
| `dose, place` | The same | Real vectors with an error of known size: centered cosine 0.9, 0.8, 0.7, 0.5, 0.3 |
| `seen tokens, place` | Up to 200 | `real`, both rules, `predicted`, `random` |
| `words, plain` | 200 unseen words | The same and `other` |

`predicted` is the token that the encoder ranks first. It uses the vocabulary and is a reference, not a candidate.

- **Named:** the reader gives the target.
- **Identified:** the fused state is clearly nearest to that of the target's own tokens at the same place, against all other names of equal length (margin 0.588).
- **Rebuilt:** named **and** identified. A right nearest token alone never counts.
- Also: similarity at each of the 12 taps, agreement of early and late taps, distance after Krea 2's fusion projector, match with the ordinary state of the listed name.
- **Repair or not:** the dose test gives the function for a known input error. A rule can then be compared at its own cosine, and the taps show if later layers come closer to the target.

## Decision

Mean over the 12 development categories, `place`. `real` rows must be named in at least 80% there too.

| Rebuilt | Verdict |
|---|---|
| At least 50% | **rebuilt** |
| 25 to 50% | **partly** |
| Less | **not shown** |

Sign tests over categories compare each rule with `random`, and the nonlinear with the linear rule.

| Result | Reading |
|---|---|
| Names are rebuilt | A general rule exists for given identities. Selection stays open |
| Unseen words work, names do not | Context, later tokens or rare tokens limit the rule. The tables by context, position and confidence decide which |
| Only seen tokens work | Still memory |
| Only `nonlinear` works | The limit is linearity |
| Right only where the encoder is sure | The limit is the prediction |
| High cosine, low function | Exact vectors matter. The dose test says how exact |
| Both fail while `predicted` works | The state holds the identity, but these rules do not reach the geometry of the input |

A failure does not end continuous feedback. Useful conditioning may never pass near a word vector.

## Analysis on the CPU, apart from the GPU run

It uses the saved pairs and the encoder's own input matrix E. It opens no GPU.

- **Geometry:** spectra of states, targets and E, condition, effective dimensions, energy of test states in the leading directions of the fit, shares of variance from word and context.
- **Estimation:** wide range of ridge weights, regularized whitening, removal of the 1 to 64 strongest directions, and both fits on 1/16 to all of the pairs.
- **Reuse of E.** E also is the output matrix. The state h scores token t by E_t·h, so E's own second moment EᵀE is a natural candidate for the way back. Tested: EᵀE without any fit; centered, and weighted by token index; powers 0.5, 1 and 1.5 of its spectrum; ranks 64, 256 and 1,024; one fitted number for each direction; and a ridge fit that starts from EᵀE. None of them holds a token list at runtime.
- **Reference with a dictionary:** the expected input vector over random subsets of the vocabulary, with and without the target. It shows what a compressed list can do for an entry that it lacks.
- Validation words choose one rule from E. The encoder then reads its output and that of the linear fit, **on the CPU**, with the parts `names, place` and `names, ask`. This is an additional description and has no part in the decision above.
- **A linear round trip cannot select.** For a state that holds several kinds, it returns their mixture.

## Added after the results were seen: `explore`

CPU only, on the saved pairs. **Exploratory, without any verdict.** Reason: the encoder expected the announced word in only 1% of the single words at `place` and 8% at `plain`, but in 74% of the name tokens. Many fit pairs thus joined a state to a word that the encoder did not expect.

- The same fits on: pairs of one context alone; pairs whose announced token is the encoder's first choice; and all states with **the encoder's own first choice as the target**, which needs no announcement. Tokens with a closed key stay out as targets.
- Unseen words with and without a related form in the fit (equal first letters).
- State measures without the reader: the last two fits on the development names, and random errors of known size for `words, plain`.

## Left out

| Item | Reason |
|---|---|
| Rebuilt rows that feed the next prediction | Errors would mix with those of the rule. Each token is predicted after the true earlier tokens |
| Dictionary words of several tokens | No word list without a download. Names supply the sequences |
| True token frequencies | Not in the model files |
| Selection, seeds, generic prompts | Another question |
| Rules from E on the GPU | The approved comparison stays as it is |

Limits: a language model wrote the word lists, and no person checked them. Answers count as right only by the listed name or its simple plural. Nothing here shows an effect on images.
