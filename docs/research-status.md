# Research status

What is known about generic prompts in Krea 2, which routes are closed, and what comes next. State: 26 December 2026, up to the [check of the ComfyUI node](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/results/krea2-node-hardening/README.md). The linked reports hold data, protocols and limits. Verdicts are quoted as published. **Exploratory** marks readings that no rule fixed before the run. Rankings are judgments.

## Current state

**The method works for use, with limits.** The user marks a phrase in the prompt. The frozen text encoder names a kind for it, and the name goes behind the phrase as token ids. Krea 2 Turbo then draws more different valid kinds than from the plain prompt. No part is trained. A ComfyUI node exists ([design](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/architecture/comfyui-integration-design.md)). The target is Turbo only. Tests on Raw are no longer planned.

| Distinct valid kinds in images, all conditions kept, rater A / rater B | Plain | Neutral text inserted | Named kind |
|---|---:|---:|---:|
| [Six fresh prompts](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-fresh.md), 17 pairs | 2 / 1 | – | 8 / 6 |
| [Six more prompts, three arms](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-isolation.md), 18 triplets | 1 / 1 | 3 / 4 | 9 / 9 |

- **Fixed verdict against the plain prompt: *works*** in both tests and for both raters. Over the 12 prompts, 8 gain and none loses (p = 0.008, combined after the results, [review](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/reviews/phrase-tests-review.md)).
- **Against neutral text the raters differ:** *works* for rater A, *partly* for rater B. One image with an invalid name makes the difference.
- **What is shown is that naming a kind works.** No test shows that the encoder's choice is better than any other valid name.
- **The node repeats the direction.** In [three new scenes](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/results/krea2-node-hardening/README.md), 12 images show 20 different kinds, against 6 for the plain prompt with the same diffusion seeds (confirmed only: 17 against 3). 45 of 48 conditions are met, against 43. Limits: one rater, no arm with neutral text, and kinds were counted without a check that they fit the phrase.

## Current open question

**How can more of the chosen names fit the marked phrase?** This is the largest measured loss. In the two prompt tests, 61% and 58% of the candidates were valid. In the node check, 64% to 76% were valid, depending on the seed rule. Of the valid new names, about 90% were recognizable in the images.

- **Validity depends on the phrase:** 2 of 8 names fit `a kitchen appliance`, 8 of 8 fit `a road vehicle`.
- **Whether exclusions lower validity is open.** In the node check, random draws without excluded answers are valid in 19 of 20 cases, with them in 123 of 172. In the fixed pools of the same prompts, the entry without exclusions is valid in 8 of 12 cases, and the others in 53 of 84. Exclusions raise the variety: 4.8 against 2.6 different valid kinds in 16 seeds ([ladder](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-control.md#3-exclusions-text-only), text only, exploratory).
- **Two simple repairs lack support.** No score separates valid from wrong names well enough. In a small comparison, the strongest answers were not safer than sampled ones (9 against 11 of 15).

**Recommended next step:** an analysis of all saved and labeled names. Which phrases fail, and do exclusions lower validity? It needs no new images.

## Strongest evidence

| Finding | Basis | Limit |
|---|---|---|
| The gap exists: Turbo draws 18 of 21 plants by name and shows 1 of these 18 in 24 images of `tropical plants`. With probable labels: 2 of 19 | [Baseline][baseline] | Labels by one vision model, one wording |
| The encoder knows more than it answers: one request for 16 kinds gives 1.97 times the effective valid kinds of the reference, a push at layer 11 | [Enumeration](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-enumeration.md), fixed goal reached | The list is a diagnostic. With a condition, validity falls from 71% to 51% |
| Krea 2 draws most of these kinds: 9 of 10 valid list choices are recognizable, second rater 8 | [Images of listed kinds](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-enumeration-images.md), fixed verdict *drawn* | 5 of 15 choices were invalid, and Krea 2 draws those just as clearly |
| The encoder's choice reaches the image without training: recognizable in 10 of 10 requests, the same as with prompt text. In fresh longer prompts, 20 of 22 valid new names are recognizable for each rater ([review](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/reviews/phrase-tests-review.md)) | [Images of the encoder's choice](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-recurrence-images.md) | Fixed verdict of the first test: *not testable*, with 3 informative requests of 4 needed. [Rare species](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-control.md) often fail, also alone in a short prompt |
| The strongest token carries the choice. The rest of the mixture adds nothing shown | [Feedback through the embeddings](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-encoder-recurrence.md) | The mechanism is a discrete choice inside the encoder |
| Stored rows of the wish beat the ordinary request (+0.39 kinds [+0.08, +0.69]) and add to half exclusion (+0.58 [+0.26, +0.89]) | [Stored rows](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-stored-rows.md), fixed verdicts | Rows against higher temperature: *inconclusive*, −0.35 [−0.73, +0.02] |
| Rows with half exclusion beat higher temperature: +0.49 kinds [+0.06, +0.86], +14 points of validity | Same report, **exploratory** | Not among the fixed verdicts |
| Widening harms fixed identities: 78% valid falls to 66% with the rows and to 47% with half exclusion | Same report | The user must therefore mark what may vary |
| Random semantic seeds: one new answer for each seed gives 4.2 different valid kinds in 8 images, independent blocks 4.6, one fixed pool of 8 gives 3.3 | [Node check](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/results/krea2-node-hardening/README.md), text only, 12 prompts | Between the first two no difference is shown, and equality is not shown. The first needs 0.24 s for a new seed, the second 0.92 s |
| The marked phrase must stay open: opening it recovers 4 of 4 lost subjects | [Open phrase](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-open.md) | Five prompts, evaluated several times |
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
| Sampling alone | [Every token at T = 2](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-every-token.md) gives 1.24 times the kinds of the push. The goal was 1.5 | None as sole mechanism. It is a part of the method |

## Unresolved alternatives

- **Is the encoder's choice better than any valid name?** A test needs the same insertion with names shuffled between seeds or taken from siblings. It matters for the scientific claim and not for the use of the node.
- **Better placement through inserted text.** Neutral text raised the kept place from 7 to 15 of 18 images. All changes lie in three of six prompts (p = 0.25 over prompts), and the cause is open. It adds no kinds, so it is a separate opportunity.
- **Choice without the vocabulary.** The method selects discrete tokens inside the encoder. The original aim of a choice without them is not reached.
- **Trained adapter.** It would have to beat about 90% transmission and 60% validity. The labeled names could serve as its training signal.
- **Partly weakened category rows.** An option for later, with a strength that depends on the name. A wrong mask costs the subject.
- **Copied text rows with split attention weight, and variation of secondary objects.** Both are kept as separate uses.
- **Comparison with existing methods.** [Stage 0][stage0] has not run, so no claim to be better than other methods is possible.
- **Little or no evidence:** many images for one prompt with random seeds, large images (one scene, one seed), INT8 image weights, LoRAs on the image model.

## Where to find more

| Topic | Document |
|---|---|
| Review of the phrase tests and the node, system model | [phrase-tests-review.md][review] |
| Assessment after each earlier experiment | [selection-assessment.md][assessment] |
| Contracts, counting rules, seeds | [research-contracts.md](research-contracts.md), [evaluation-protocol.md](evaluation-protocol.md) |
| Independent review, finding by finding | [independent-review-adjudication.md](reviews/independent-review-adjudication.md) |
| Relations of the branches | [branch-integration.md](branch-integration.md) |
| Literature, transformer adapters | [literature-matrix.md](literature/literature-matrix.md), [adapter-routes.md](architecture/adapter-routes.md) |
| Causal model, mechanism hypotheses | [semantic-selection-model.md][model], [hypothesis-matrix.md][matrix] |
| Ledger and ranking of 24 December, before the encoder tests | [earlier version][earlier] |

[baseline]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-17kxk3/docs/results/krea2-gap-check.md
[stage0]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-17kxk3/docs/experiments/krea2-stage0.md
[review]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/reviews/phrase-tests-review.md
[assessment]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/architecture/selection-assessment.md
[model]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-chm6kh/docs/architecture/semantic-selection-model.md
[matrix]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-xf9uyd/docs/architecture/hypothesis-matrix.md
[earlier]: https://github.com/xmarre/SemanticExpansion/blob/5e88c72/docs/research-status.md
