# Protocol: can the useful change of preference be moved to other categories without the excluded name?

**Status: done, see the [result](../results/krea2-preference-shift.md). Fixed before the run.** Code: `semantic_expansion/slots/preference_shift.py`. Plan: `experiments/preference-shift.json`. One run of the frozen encoder, at most three GPU minutes with loading (the runner stops at 165 s). No images, no training, no fitted map, no downloads. The 25 reserved categories are not read, neither for evaluation nor as donors.

**Question.** Together, a wish for variety and the exclusion of the encoder's default [widened its answers](../results/krea2-enumeration.md). Is there one common change of the internal state that does the same in categories it was not taken from?

## 1. Four matched requests

`Subject: {}.{added} Which specific kind is it? Answer with the name only.`

| Cell | Added |
|---|---|
| h00 ordinary | nothing |
| h10 diverse | one sentence that wishes for variety |
| h01 default excluded | `It is not {default}.` |
| h11 both | both sentences |
| Control | both, with the default of a category from another domain |

- **Equal in all cells:** T = 2 at every token, gate of 1% of the strongest token, 16 seeds with equal noise, one name, at most eight tokens, the same reading of the answer.
- **The two earlier effects used unequal procedures** (temperature, continuation, context before the name). They do not establish an interaction. This comparison is made to test it.
- **No request asks for a list.** The run records list marks and line breaks for each answer.
- The wording of the wish is chosen among three on 24 development categories: most different texts with the wish alone.
- The default is the strongest ordinary answer. It is part of h01 and h11, so those are no runtime method.

**Remaining differences:** requests differ in length, so the insertion point has another absolute position. All cells end with the same tokens. The run records lengths and the number of equal last tokens.

## 2. Place and changes

State of the last request token, the one that predicts the first answer token, after block 11, 17, 23 or 29. Later tokens are never changed.

D = h10 − h00, E = h01 − h00, C = h11 − h00, I = h11 − h10 − h01 + h00. The run uses C, and D and E as secondary. All states of all cells after every block are saved, so other parts need no new encoder pass.

**Main place:** the block where the shared change moves the first token's log probabilities most like the real change, on development categories without donors of their own domain. No answer or label is used.

**Checks:** a zero change gives the ordinary result. The own change gives the donor state at its place (relative error reported). After the last block it must give the first-token distribution of the complete request.

**One state is not the request.** With the own change, blocks above the place and all later tokens still read keys and values of the *ordinary* request. The difference between *own change* and *complete request* measures this.

## 3. Donors and evaluation

| Set | Categories |
|---|---|
| Donors of the shared change | 212, up to five from each of 44 domains without any evaluation category |
| Related donors | up to six others from the domains of evaluation categories, for one comparison only |
| Evaluation | the 89 categories of the encoder test, 24 of them **narrow** (at most 1.5 effective kinds in the earlier run, which used other noise) |
| Constraints | 20 prompts with a condition, 20 fixed prompts |

No evaluation category, its default or its exclusion text enters the shared change. Some domain names are neighbors, such as *bird groups* and *birds*. Domains are kept apart, wider themes are not.

## 4. Arms

1. Four cells and the control with an unrelated default.
2. After each place: **shared change** (mean C of the donors, unit strength), **random change** (the same donor changes with random signs, scaled to the same length, another one for each category), **own change** (oracle).
3. At the main place: shared and random at the usual length of a single change, because averaging shortens the mean. Shared D, shared E.
4. Own change after the last block: first token of the complete request, the rest with the ordinary context.
5. At the main place, for categories with at least three related donors: their mean against the mean of equally many donors of other domains.

If time runs short, later arms are left out and listed.

## 5. Labels

As before: V valid specific kind, G too general, C member that breaks a condition of the request, W no member, U unreal or broken, with identity and visual kind. Earlier labels stay. New answers are labeled without arm, place or probability and published before the scoring. A second rater repeats a sample.

**Membership** is V + C. **Valid** is V alone: it satisfies the complete request.

## 6. Values

Main: effective valid visual kinds. Also different valid kinds, share of valid, invalid, general and unreal answers, repeated default, *another kind dominates* (at least half of the seeds on one kind that is not the default), first tokens outside the ordinary gate, kinds never in 48 single answers, kept conditions, each category better or worse. Narrow categories are reported as their own primary group.

## 7. Verdicts, fixed

Mean paired difference to the ordinary request over categories, 95% bootstrap interval, for all and for narrow categories.

| Claim | Rule |
|---|---|
| Positive control: complete request | More kinds (interval above zero), at most 5 points more invalid |
| Own change works at the main place | Same rule |
| **Transfer** | Same rule for the shared change at unit strength, **and** more kinds than the random change |

| Outcome | Reading |
|---|---|
| Transfer | Evidence for steering of preferences without training. Fresh categories come next |
| Own change only | Look at changes that depend on the state |
| Neither | Counts against this place and construction only. Several positions, earlier blocks, attention to the context and nonlinear changes stay open |

An oracle that works does not show that an adapter is feasible. The secondary arms cannot change the verdict.

## 8. Saved states, CPU only

Length, agreement between categories, effective rank, cancellation by averaging, halves of the domains, one domain left out, agreement of D, E, C and I, and whether categories with alike ordinary states have alike changes. Nothing is fitted.

## 9. What "name-free" means here

Three different claims. Only the first is tested.

1. The *change of preference* needs no name of the excluded kind.
2. The semantic choice itself still writes discrete tokens inside the encoder, as in the reference.
3. A conditioning that is fully independent of the vocabulary.
