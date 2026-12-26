# Protocol: one neutral code for every kind as the reference of all judgments

**Status: done, [result](../results/krea2-neutral-references.md). Fixed before the run.** Code: `semantic_expansion/slots/neutral.py`. No training, no images, no new names. One GPU run with loading, encoding and evaluation, at most 5 minutes, the runner stops at 4.6.

The codes of selectors were judged by the nearest stored code that was not read after the tested prompt. 85% of the stored kinds were read after one category only. For this category they have no such code, so a neighbor is named. In the [exact-code control](../results/krea2-residual-selector.md), 300 codes of right kinds gave two different values:

- **the same kind** was named for 56 of 300 (18.7%),
- **a valid kind of the category** for 45%.

The 45% are the observed result of a positive control. They are no mathematical ceiling and no value to divide by.

## The references

Each of the 13,754 kinds outside the 25 reserved categories is read once as `something, <name>`. This has the form of the stored readings, `<category>, <name>`, without a category. States are standardized, pooled and compressed by the stored maps. Kinds that only a reserved category holds are not read. No reserved prompt, name list or stored row enters a value.

**Every kind has a reference, and no reference was read after a tested prompt.** A neutral code is never used as a question for its own kind.

**Check before the reading:** 256 stored readings are repeated with the present encoder and the rebuilt maps. Mean cosine at least 0.99, largest error of the rebuilt map below 0.01. Else the run stops.

## 1. Are the references valid?

Questions: the 300 stored codes of the exact-code control (60 unseen categories, up to 5 kinds each), read after their category.

**Gate: at least 80% find their own kind.** Synonyms do not count for the gate. They are reported apart.

Also reported: distances, ratio of the nearest to the next distance, names by tokens, trained and never-trained kinds, near and far categories, and the same for every stored code of a listed kind.

Three blind readings of the misses and names: relation of the answer to the category (letters of the [relation reading](../architecture/relation-supervision.md)); is the answer the same thing as the intended kind (Y), a broader or narrower form (B) or something else (N); does the name have another common sense outside its category (P) or not (O). For the last question, the neutral code must also lie nearest to the middle of its own category.

## 2. The saved selectors again

The same networks, prompts and seeds as before. First check: the earlier judgment of the rebuilt answers must repeat the earlier file. Sources: both flows at strength 0.5, 1 and 1.5 and at their last step, random residuals of the same angle, the linear map's point, draws by similarity to the point (width 10, now over the neutral references), exact codes.

5 answers for each of the 60 categories are read blind, as before. Known letters stay, so both judgments share one table. Reported: valid share, different valid kinds, clear answers (ratio up to 0.75), trained kinds, unrelated answers, before and after, with 95% intervals over categories, and the order of the methods. **Bias of the earlier judgment:** share of answers with a kind that was stored after several categories, before and after, for each source.

## 3. What does a prompt add to a code?

On stored codes of open categories: angles between codes of one kind after several prompts, to its neutral code, and to the nearest other kind. Retrieval of the same kind with neutral codes and with codes after other prompts, for the same kinds as candidates. Category that can be read from the stored code, the neutral code and their difference. Neutral codes that lie nearly on each other. Kinds with several target codes in training.

**If the gate fails,** these values locate the loss, for the same questions: mean shift, shift of the category (control with other kinds of the category), complete pooled state without compression, mean or last token alone, and a second wording (`an example, <name>`) for the kinds of the unseen categories with the same candidates.

## Verdict

"Clear share" is the share of answers with a ratio up to 0.75, mean over the 60 categories.

| Observation | Verdict |
|---|---|
| Fewer than 80% of the exact codes find their kind | **The references miss the limit.** Selector values are shown, but decide nothing |
| Passed, and both flows have less than half the clear share of the exact codes | **The flows lie between kinds** |
| Passed, a flow reaches half of it, and its valid share is above the draws around the point (interval above 0) | **A flow chooses better than draws around the point** |
| Passed, a flow reaches half of it, but no such gain is shown | **A flow settles on kinds, but no better than draws around the point** |

Earlier verdicts stay as they are. The strengths, the bias and section 3 are exploratory.

## Limits

The categories were used before. One wording of the neutral prompt decides. A neutral prompt cannot say which sense of a name is meant. A pass would show that neutral codes are good references. It would not show that they are better training targets, nor that Krea 2 draws the kind from them.
