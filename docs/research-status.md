# Research status

What is known about generic prompts in Krea 2, which routes are closed, and what comes next. State: 26 December 2026, up to the [test with the open phrase](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-open.md). The linked reports hold data, protocols and limits. Verdicts are quoted as published. **Exploratory** marks readings that no rule fixed before the run. Rankings are judgments.

## Current question

**Can the frozen text encoder choose several valid kinds for a marked phrase, so that Krea 2 Turbo draws them and keeps the rest of the prompt?**

No path has clearly passed the plain prompt in images by the deciding rater. The candidate needs no training: a stored, name-free wish for variety, sampling at T = 2, and exclusion of the encoder's own strongest answers. The image values come from five longer prompts. They have been evaluated several times, so they explain and do not confirm.

| Path in images, first rater (second rater) | Distinct valid kinds, all conditions kept | Conditions ignored | Single conditions kept, of 75 |
|---|---:|---:|---:|
| Plain prompt | 3 (3) | 5 (4) | 62 (62) |
| [First path](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-images.md): own default excluded in odd seeds | 5 (5) | 6 (5) | 64 (64) |
| [Ladder](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-ladder.md): up to three own answers excluded, phrase masked | 3 (5) | 6 (7) | 54 (56) |
| [**Ladder, phrase open**](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-open.md) | **5 (6)** | **8 (8)** | 63 (64) |

The values are from the latest joint labeling of all 55 images.

- **The two raters give different verdicts for the open ladder against the plain prompt.** The first rater decides by the protocol: *partly* (5 against 3). The second rater's counts would give *works* (6 against 3).
- **The noise of the labels is as large as some differences.** The masked ladder had the primary value 4 for both raters in its own test, and now has 3 and 5. A difference of one or two kinds shows nothing certain.
- **The phrase must stay open.** In 15 pairs with the same choice and seed, opening it recovers 4 of 4 lost subjects and loses none. All four have weak names, scientific or misspelled. The recovered spiders look like the plain one, so the subject returns and no new kind. One strong name, a mortar, becomes a mixed gun.
- **The ladder brings more kinds, without a clear gain when all conditions count:** 5 against 5 for the first path (second rater 6 against 5).
- **Rare names are often not drawn.** In the [control with six new choices](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-control.md), four names fail even alone in a short prompt. Fixed verdicts: *no clear help* from replacing the phrase, *no clear suppression* by the scene. This is no evidence that Krea 2 lacks these kinds, because other wordings were not tested.
- **Next form of the choice: a pool of 8 answers, filled step by step.** Each entry depends only on the prompt and the entries before it, and the semantic seed picks one. In saved text answers it allows 4.2 different valid kinds, against 2.6 for a pool of 4. This comes from the same five prompts. No image exists for it.
- **Values from text overstate the use.** In 100 open categories, the first path gives 3.87 effective valid kinds at 83% valid, against 2.65 at 76% ([report](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-stored-rows.md)). This does not count what the plain image already shows. With a condition it is 3.02 at 55%, against 2.42 at 62%.
- **The choice is cheap:** 0.2 to 0.4 s, against 5.4 s of diffusion.

## Open decision

**Does the pool of 8 show more valid kinds than the plain prompt on fresh, really open concepts?** The [proposed run](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-open.md#8-one-recommendation) has 36 Turbo images and at most 4.5 GPU minutes, without training. It is **not approved** and has not run. It uses six new concepts in complex scenes, three draws each, and leaves the phrase open. An independent rater checks before any answer exists that a concept allows many visibly different kinds. Primary endpoint: distinct valid kinds with all conditions kept.

| Outcome | Consequence |
|---|---|
| More kinds in most prompts, conditions kept | Design of the ComfyUI integration |
| Kinds rise only without the conditions | The scenes limit the value. The lost conditions are examined |
| No gain | The image model repeats its default although the choice changes. Transmission is the limit |

The design of the ComfyUI integration has not started.

## Strongest evidence

| Finding | Basis | Limit |
|---|---|---|
| The gap exists: Turbo draws 18 of 21 plants by name and shows 1 of these 18 in 24 images of `tropical plants`. With probable labels: 2 of 19 | [Baseline][baseline] | Labels by one vision model, one wording |
| The encoder knows more than it answers: one request for 16 kinds gives 1.97 times the effective valid kinds of the reference, a push at layer 11 | [Enumeration](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-enumeration.md), fixed goal reached | The list is a diagnostic. With a condition, validity falls from 71% to 51% |
| Krea 2 draws most of these kinds: 9 of 10 valid list choices are recognizable, second rater 8 | [Images of listed kinds](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-enumeration-images.md), fixed verdict *drawn* | 5 of 15 choices were invalid, and Krea 2 draws those just as clearly |
| The encoder's choice reaches the image without training: recognizable in 10 of 10 requests, the same as with prompt text. In longer prompts this does not hold for new kinds | [Images of the encoder's choice](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-recurrence-images.md) | Fixed verdict on transmission: *not testable*, with 3 informative requests of 4 needed |
| The strongest token carries the choice. The rest of the mixture adds nothing shown | [Feedback through the embeddings](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-encoder-recurrence.md) | The mechanism is a discrete choice inside the encoder |
| Stored rows of the wish beat the ordinary request (+0.39 kinds [+0.08, +0.69]) and add to half exclusion (+0.58 [+0.26, +0.89]) | [Stored rows](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-stored-rows.md), fixed verdicts | Rows against higher temperature: *inconclusive*, −0.35 [−0.73, +0.02] |
| Rows with half exclusion beat higher temperature: +0.49 kinds [+0.06, +0.86], +14 points of validity | Same report, **exploratory** | Not among the fixed verdicts |
| Widening harms fixed identities: 78% valid falls to 66% with the rows and to 47% with half exclusion | Same report | The user must therefore mark what may vary |
| Separate category rows compete with a name: with these rows masked, 5 of 8 kinds are recognizable, against 2 of 8 | [Mask](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-mask-images.md), [conditions](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-constraint-images.md), [partial strength](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-attenuation-images.md) | Eight prompts for each test, with common names supplied by hand. For the encoder's own choices in longer prompts, the mask [loses subjects](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-ladder.md) |

## Rejected routes

A rejection covers the tested form. It does not show that the wider idea is impossible.

| Route | Why it stopped | What could reopen it |
|---|---|---|
| Slots trained on fixed name lists | [Trained categories are stored, unseen ones are not reached](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-semantic-slots.md) | Supervision by a source that already knows the kinds of new categories |
| Constructor with a second encoder pass | [0 of 6 images](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-rebuilt-states.md), also [with its own closing rows](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-rebuilt-states-wide.md) | A need for states that the encoder cannot write itself |
| Selectors on stored codes, flows, later restoration | [No selector commits to a kind](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-selector-comparison.md). [Clean-code flows](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-clean-code.md) and [restoration](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-restoration.md) work on training kinds only | A target that names new kinds. The [reference check](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-neutral-references.md) must be used, because it corrected earlier shares |
| Encoder scores as teacher for a selector | [First token](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-teacher-selector.md) and [whole name](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-whole-name.md) miss their limits | Better candidates. The attainable maximum is not known |
| Fixed or learned map from the encoder's state to a code | [Reads named kinds](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-encoder-translation.md), does not follow [the encoder's own choice](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-encoder-decisions.md). A [learned memory](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-encoder-competition.md) does not transfer | A requirement to avoid the vocabulary inside the encoder |
| Seeded change of image states | [Other details, no other kind](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-transformer-variation.md). Even [exact named image rows](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-known-difference.md) behind one block mostly set none | A place where a known kind takes effect |
| Added text rows along response directions | [Scene and small plants change, the main kind stays](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-response-directions.md) | A stronger random control, which this test lacked |
| Push inside the encoder | [Random directions do as well](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-encoder-choice.md), and [plain sampling is cheaper](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-first-choice.md) | A direction that beats a random one of equal effect |
| One added preference vector as main route | [The change transfers](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-preference-shift.md) (+0.32 kinds [+0.05, +0.60]). A category's own change gives little more there | A place, or several states, that carry most of the effect of the full request |
| Choice in place of the marked phrase | [No clear help](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-control.md). It needs grammar repair, and one weak name lost its category: a spider became an insect | An automatic repair of the sentence and names that carry their category |
| Full mask of the marked phrase behind the encoder's own choice | [Subjects disappear](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-ladder.md), and return with the [open phrase](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-open.md) | A measure, taken before drawing, of whether a name carries its category alone |
| Sampling alone | [Every token at T = 2](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-every-token.md) gives 1.24 times the kinds of the push. The goal was 1.5 | None as sole mechanism. It is a part of the candidate |

## Unresolved alternatives

- **Trained prefix.** It must beat the training-free candidate, first on prompts with conditions. There the rows show no certain gain, and about a fifth of the answers break the condition.
- **Internal list.** It is the widest source so far, but it breaks conditions and sometimes stops after one name. It is not accepted as the final design.
- **Discrete choice inside the encoder.** The candidate uses one. Whether the final mechanism may do so is not decided.
- **Partly weakened category rows.** An option for later, with a strength that depends on the name. Ten of eleven strong names showed no gain from the full mask, and a wrong mask costs the subject.
- **Copied text rows with split attention weight, and variation of secondary objects.** Both are kept as separate uses.
- **Comparison with existing methods.** [Stage 0][stage0] (Raw hand-over, a public diversity adapter, noise) has not run. No claim to be better than these methods is possible.
- **Not tested for the candidate:** Raw, INT8 weights, LoRAs, ComfyUI and multi-stage workflows.

## Where to find more

| Topic | Document |
|---|---|
| Assessment after each experiment | [selection-assessment.md][assessment] |
| Contracts, counting rules, seeds | [research-contracts.md](research-contracts.md), [evaluation-protocol.md](evaluation-protocol.md) |
| Independent review, finding by finding | [independent-review-adjudication.md](reviews/independent-review-adjudication.md) |
| Relations of the branches | [branch-integration.md](branch-integration.md) |
| Literature, transformer adapters | [literature-matrix.md](literature/literature-matrix.md), [adapter-routes.md](architecture/adapter-routes.md) |
| Causal model, mechanism hypotheses | [semantic-selection-model.md][model], [hypothesis-matrix.md][matrix] |
| Ledger and ranking of 24 December, before the encoder tests | [earlier version][earlier] |

[baseline]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-17kxk3/docs/results/krea2-gap-check.md
[stage0]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-17kxk3/docs/experiments/krea2-stage0.md
[assessment]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/architecture/selection-assessment.md
[model]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-chm6kh/docs/architecture/semantic-selection-model.md
[matrix]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-xf9uyd/docs/architecture/hypothesis-matrix.md
[earlier]: https://github.com/xmarre/SemanticExpansion/blob/5e88c72/docs/research-status.md
