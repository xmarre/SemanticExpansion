# A seed can move the frozen encoder to another confident valid kind, but any direction does it equally well

Evidence class: exploratory, 24 categories used in earlier tests, 32 semantic seeds, one request, one layer, one token. Rules were fixed before the run ([protocol](../experiments/krea2-encoder-choice.md)). 100 s from process start to exit, of 120. No training, no images. The 25 reserved categories stay unread.

**Fixed verdict: no statement for both structured arms.** The control with known answers did not pass, so this place is not shown to carry a choice.

**Three things follow all the same.**

1. **Seeds do give different committed valid answers**, not only a flatter distribution: 1.6 to 1.8 per category over 32 seeds, against 0.6 unchanged. Entropy within one seed rises only from 1.31 to about 1.44 bits.
2. **Structured directions have no measurable advantage over random ones** at the same output distance. Most new answers are the encoder's own second or third choice.
3. **As a source of diversity, this equals sampling at temperature 1.5**: the same valid share, the same number of kinds.

## Method in short

The encoder answers `Category: <category>. Name one specific member of this category. Answer with the name only.` The state of the last request token is changed at the output of layer 26 of 36. A kind is a complete answer *with its end*, never a first token. Up to 40 answers for each category were scored, taken from equal numbers of draws in all arms plus listed kinds. Every unlisted answer was read blind for source and probability, and the letters were published before any value was computed.

Cached scores against complete passes: largest difference 0.16 in log probability (limit 1.0). The second strength (0.5 bits) reached only one category before the time limit and is not used.

## Choice of the highest answer

Means over 24 categories. "Committed" is a probability of at least 0.5. Invalid and unscored answers stay in all values except the last block.

| | Unchanged | Category directions | Kind directions | Random |
|---|---|---|---|---|
| **Committed valid answer other than the original one, share of seeds** | 0 | 0.112 | 0.126 | 0.104 |
| **Different committed valid answers over 32 seeds** | 0.63 | 1.63 | 1.79 | 1.67 |
| Different valid highest answers | 0.67 | 2.71 | 2.63 | 2.92 |
| Highest answer differs from the original | 0 | 0.41 | 0.40 | 0.37 |
| Highest answer is valid | 0.67 | 0.65 | 0.67 | 0.65 |
| Probability of the highest answer | 0.70 | 0.64 | 0.64 | 0.64 |
| Margin to the second | 0.55 | 0.51 | 0.49 | 0.50 |
| Valid share | 0.66 | 0.58 | 0.60 | 0.58 |
| Too general / related / unrelated | 0.14 / 0.08 / 0.08 | 0.16 / 0.10 / 0.07 | 0.14 / 0.10 / 0.06 | 0.16 / 0.08 / 0.07 |
| Not scored | 0.05 | 0.10 | 0.10 | 0.11 |
| Entropy within a seed, bits | 1.31 | 1.42 | 1.46 | 1.45 |
| Entropy of the mean over seeds | 1.31 | 2.18 | 2.17 | 2.15 |
| Mutual information of answer and seed | 0 | 0.76 | 0.72 | 0.70 |
| of it on valid kinds | 0 | 0.39 | 0.39 | 0.39 |
| *Valid answers only:* mutual information | 0 | 0.64 | 0.56 | 0.60 |
| *Valid answers only:* effective kinds | 2.1 | 3.5 | 3.3 | 3.3 |

Structured minus random, committed valid other answer: category directions +0.008 [−0.020, 0.035], kind directions +0.022 [−0.008, 0.053]. Different committed valid answers: −0.04 [−0.38, 0.29] and +0.13 [−0.21, 0.42]. Both intervals contain 0. A gain of more than about five percentage points of the seeds is unlikely here. A smaller one is open.

**About half of the information between seed and answer lies on invalid answers.** Mutual information alone would have looked like a success.

**Which answers appear.** 71 to 77% of the new valid highest answers were already second or third. Their mean probability in the unchanged encoder was 0.13 to 0.15. Where the original margin is below 0.5, 50 to 56% of the seeds change the highest answer, otherwise 28 to 31%. So the change works mostly like noise that decides between close competitors. But 22 to 28% of the new valid answers had a probability below 1 in 32 before, so it is not only that.

## Matching

| | Category directions | Kind directions | Random |
|---|---|---|---|
| Divergence of the next token, matched to 0.25 bits | 0.244 | 0.244 | 0.246 |
| **Divergence of complete answers** | **0.217** | **0.206** | **0.200** |
| Length of the change, share of the state | 0.42 | 0.40 | 0.86 |

The match holds for complete answers (ratios 1.08 and 1.03, limit 1.25). The remaining small surplus favors the structured arms. **Structured directions need half the length for the same effect.** They move the output more strongly, but to no better answers.

## Diversity of the distribution

64 real draws for each source, all read, without a limit on scored answers:

| | Valid share | Different valid kinds in 64 answers |
|---|---|---|
| Unchanged | 0.67 | 3.3 |
| **Unchanged, temperature 1.5** | **0.60** | **5.4** |
| Unchanged, temperature 2 | 0.39 | 4.8 |
| Category directions | 0.62 | 5.7 |
| Kind directions | 0.64 | 5.5 |
| Random directions | 0.62 | 5.7 |

No arm differs clearly from temperature 1.5 (category directions +0.3 kinds [−0.5, 1.2]). **The planned comparison from scored probabilities showed a gain of 0.8 kinds in 32 answers for all arms. It is not used:** at higher temperature, much more probability falls on answers that were never scored (21% at 1.5, 54% at 2), so it puts temperature at a disadvantage. The table above was added after the run.

What remains different from temperature: one seed gives one stable preference. This is useful for a semantic seed, but random directions give it too.

## Which categories change

Exploratory, from the saved scores, means of the three arms, rank correlations over 24 categories with 95% intervals ([values](../../results/krea2-encoder-choice/susceptibility.json)):

| | Margin first to second | Entropy | Plausible valid alternatives (at least 3%) |
|---|---|---|---|
| Any other highest answer | −0.82 [−0.92, −0.67] | 0.82 [0.63, 0.93] | 0.39 [−0.03, 0.71] |
| Valid other highest answer | −0.37 [−0.74, 0.06] | 0.31 [−0.09, 0.69] | **0.67 [0.46, 0.83]** |
| Committed valid other answer | −0.12 [−0.50, 0.24] | −0.02 [−0.38, 0.36] | **0.50 [0.17, 0.73]** |

**Uncertainty predicts that something changes, not that the change is valid.** Useful changes need valid alternatives that the encoder already holds with some probability.

**Categories need very different strengths** for the same divergence of 0.25 bits: 0.16 to 0.99 of the state length for category directions, 0.42 to 1.5 for random ones. High entropy needs less (correlation −0.58 to −0.73). So entropy can serve as a rough control signal for the *strength*. The divergence itself can be measured at runtime for one extra pass and is more direct. Neither tells whether the result is valid. Only one strength was scored, so the effect of strength on validity within a category is open. Seeds with another highest answer had a mean divergence of 0.48 bits, the others 0.14.

By type, disjunctions change as often as the rest (0.41) but rarely with a committed valid answer (0.04 against 0.12 to 0.16).

## The control with known answers

The state came from the same request with the hint `The member is <kind>.` and replaced the state of the plain request.

| | Development categories, layer 14 / 18 / 22 / 26 | Evaluation categories, layer 26 |
|---|---|---|
| Named kind reaches at least 0.5 | 0 / 0 / 2 / 8% | 9% |
| Mean probability of the named kind | 0.02 / 0.02 / 0.03 / 0.10 | 0.10, unchanged 0.04 |
| Named kind is the highest answer | not measured | 12% |

**Even a state that comes from a request with the answer rarely sets this answer.** The likely reason is that the encoder reads the name from the earlier tokens in later layers, and these tokens hold only the category in the plain request. A second reason is possible: whether the hinted request itself answers with the named kind was not measured. This is a gap in the protocol. The control is therefore a failure of *this* pair of request and place, and its cause is open.

The fixed control counted committed valid answers of any kind (0.44, limit 0.5). The unchanged encoder reaches 0.63 by the same count, so this was a poor measure of a controlled choice. The named kind is the right one, and it fails far more clearly.

## What the directions hold

At the same layer and token, 32 directions each:

| Difference | Category directions | Kind directions | Random |
|---|---|---|---|
| Kinds of one category | 26% | 37% | 1.2% |
| Categories | 59% | 41% | 1.3% |
| Unrelated objects | 43% | 46% | 1.2% |
| **Two wordings of one request** | **34%** | **31%** | 1.4% |

Directions of high variance hold differences between kinds at this layer too. But they hold differences of *wording* equally well. They are the generally busy directions of the layer and not a space of kinds. The kind directions come from training categories only and are no more specific. The two spaces overlap by 46%.

## Assessment

**Supported.** The frozen encoder can be moved to another valid kind with confidence, without a name and without sampling. It keeps the knowledge for this: the valid share falls by only 6 to 8 points while the kinds become more. Undirected changes in the image transformer did not do this for the main object.

**Not supported.** That a choice of directions helps. Directions from categories and even from kinds do not beat random ones. Together with the wording result, this counts against broad directions of high variance as a tool for the choice, at this layer and token.

**Open.** Whether another place carries a choice. The change here acts late, after the category has been read, and it reaches only the words that follow. The image model reads the rows of the prompt words and of the closing tokens, at 12 layers from 2 to 35. A change at the last request token leaves all rows of the prompt words as they are and alters only the last closing row in the latest layers. So even a success here would not have shown usable conditioning.

**A learned intervention at this place is not justified.** No target state is known here that produces a wanted kind, so training would have neither a reachable goal nor a valid control. Random directions are now the baseline that every structured or learned one must beat.

## Recommendation

**Done: [result](krea2-encoder-sites.md). Only the rows of the name itself carry the kind, or the last request row directly before the answer.** The plan as proposed: find the place where a known choice takes effect, before any further seeded or learned change. Encoder only, no images, no training, at most 2 GPU minutes with loading.

The candidate is the *category words themselves* in an early layer. If a changed category row in an early layer makes the encoder treat the category as one kind, then all later layers compute their own states from it. Studies of factual recall in other language models place the identity of a subject at its last token in early and middle layers ([Meng et al. 2022](https://arxiv.org/abs/2202.05262)). Whether this holds for Qwen3-VL and for kinds is not known.

**A kind in the encoder's answer would not show a kind in the image.** The image model does read these rows, but an earlier image test speaks against a simple transfer. In the [category screen](krea2-category-screen.md), the category rows of a prompt that *names the plant first* replaced the rows of `tropical plants` at all 12 layers, with and without the closing tokens. Alocasia and traveller's palm appeared in 0 of 8 images each. Those category words had read the name and still did not carry it to the image model.

That test does not decide the present question. Its donors were category words *after* a name, not the name's own tokens, and nothing was recomputed after the change. It has two consequences for the plan: the donor must be the row of the **name itself**, and transfer to images is a separate step that needs its own test.

1. **Known answers, 16 development categories.** Replace rows of the category by rows of the *name's own tokens* from the request about that kind: last category word, all category words, last request token (known failure), each at about eight layers. As a comparison, use category words that follow a name, the donor that failed in images. Read complete answers to a question about the subject. **First measure that the named request itself gives this answer.** Count only the named kind.
2. **Only if one place reaches at least 50%:** the seeded comparison of this test at that place, with random directions matched as here and with temperature draws.

| Outcome | Next |
|---|---|
| An early category row carries the kind | Nothing is shown for images yet. Smallest next step: the 12 layers of a pass with a *known* kind, drawn as images, before any seeded or learned version |
| The same, and structured directions beat random ones | After the known kind passes in images, the seeded version follows |
| It carries the kind, but structured directions do not beat random ones | The direction is missing. A small learned intervention there is justified only if the known kind also passes in images |
| No place carries it with one or a few rows | A choice needs coordinated rows, and an intervention at one state inside the encoder should be given up |

Main risks: the encoder may answer with the kind while the rows still do not carry it to the image model, as in the category screen. And an early change can remove the category together with the prototype. Valid share and named kind must therefore be read together.

## Kept from earlier tests, no further work here

- **Copies of text rows with split attention weight** leave the image unchanged to within 1% of the velocity. They are a reusable way to add conditioning rows.
- **More valid secondary objects**, such as heliconia or croton beside an unchanged main plant, are a separate exploratory effect. It can be useful even when the main object stays. Its random control was not matched, so no advantage of its directions is claimed. Both: [response directions](krea2-response-directions.md).

## Limits

- One request form that asks for an answer. The bare prompt of an image was not tested.
- The valid share varies widely by category: near 1 for "a dancewear item", near 0 for "a ham" and "a tuna or mackerel", where the encoder repeats the category or drifts to like-sounding words. All categories stay in.
- By type, the share of committed valid other answers is 0.14 to 0.19 for simple superordinates, 0.12 to 0.13 for attribute-constrained categories and 0.04 for explicit disjunctions, without a clear difference between arms.
- One reader, a language model that knows the project and wrote the test. It saw no source, count or probability. Doubtful letters, such as "German Shepherd" as no hunting dog, apply to all arms alike.
- The three arms share their random coefficients, and one random subspace was drawn.

Files: [`results/krea2-encoder-choice/`](../../results/krea2-encoder-choice/) with `answers.json`, `scores.npz`, `blind.txt`, `letters.txt`, `score.json`, `run.json` and the exploratory `after-the-key.json` with its script. Code of the run: commit `fbc2177`.
