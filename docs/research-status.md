# Research status

What is known about generic prompts in Krea 2, which routes are closed, and what comes next. State: 27 December 2026, up to the [test with many marked phrases](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-marked-phrases.md). The linked reports hold data, protocols and limits. Verdicts are quoted as published. **Exploratory** marks readings that no rule fixed before the run. Rankings are judgments.

## Current state

**The method works for use, with limits.** The user marks a phrase in the prompt. The frozen text encoder names a kind for it, and the name goes behind the phrase as token ids. Krea 2 Turbo then draws more different valid kinds than from the plain prompt. No part is trained. A ComfyUI node exists ([design](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/architecture/comfyui-integration-design.md)). The target is Turbo only. Tests on Raw are no longer planned.

| Distinct valid kinds in images, all conditions kept, rater A / rater B | Plain | Neutral text inserted | Named kind |
|---|---:|---:|---:|
| [Six fresh prompts](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-fresh.md), 17 pairs | 2 / 1 | – | 8 / 6 |
| [Six more prompts, three arms](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-isolation.md), 18 triplets | 1 / 1 | 3 / 4 | 9 / 9 |

- **Fixed verdict against the plain prompt: *works*** in both tests and for both raters. Over the 12 prompts, 8 gain and none loses (p = 0.008, combined after the results, [review](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/reviews/phrase-tests-review.md)).
- **Against neutral text the raters differ:** *works* for rater A, *partly* for rater B. One image with an invalid name makes the difference.
- **What is shown is that naming a kind works.** No test shows that the encoder's choice is better than any other valid name.
- **The node repeats the direction** in three new scenes with 12 images for each row. One rater, no arm with neutral text, and kinds were counted without a check that they fit the phrase.

| Node, same diffusion seeds | Different kinds | Confirmed only | Conditions met, of 48 |
|---|---:|---:|---:|
| Plain prompt | 6 | 3 | 43 |
| [Pool of 8](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/results/krea2-node-hardening/README.md), seeds 0 to 3 | 20 | 17 | 45 |
| [Anchored seeds](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/results/krea2-anchored/README.md), two random sets | 17 and 22 | 13 and 17 | 45 and 44 |

- **Anchored seeds are the choice for random semantic seeds or more than 8 images.** In short sequences the images are about as varied as with the pool of 8, and the conditions are kept equally well (table above). The advantage in long sequences rests on names only: 16.8 different valid kinds for each prompt in 64 draws, against 5.0 with the pool of 8. Over independent blocks, no gain in kinds is shown (11.9 against 11.0 at 32 draws, names only). The advantage there is time for a new seed: 0.32 to 0.48 s against 0.78 to 0.87 s.
- **Marking every phrase works in three tested scenes** with 24 to 28 marked phrases ([test](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-marked-phrases.md)). Both raters give the same fixed verdicts: marking everything is acceptable, the names work, no interference. Names are visible in 69% and 68% of cases, against 13% and 12% for the same names in the plain images. All 192 unmarked conditions are met. The conditions were easy, so a small loss could not show.
- **The main cost is lost objects.** 94% of the marked phrases have a visible object, against 97% and 96% in the plain images. The same few names lose the object with both diffusion seeds.
- **Every phrase now receives a name.** 2.8% of the first answers were unusable, and the node repaired all 44 in 1,580 selected names ([record](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/results/krea2-many-markers/README.md)). A repaired answer is not always a valid name. New names for 16 phrases take 0.4 to 1.0 s for a new seed.
- **State the style in the prompt.** Without it, some combinations of names and diffusion seed give drawings instead of photographs. With `A photograph of`, all four drawn cases became photographs and kept their names. The same names typed as normal text also give drawings, so the insertion method is not the cause ([cycles 3 to 6](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/reviews/cycles-3-to-6.md)).

## Current open question

**How can more marked phrases show a fitting kind?** Two losses remain: names that do not fit the phrase, and small or hidden details that are not drawn.

- **Names:** in 384 saved draws 68% are valid ([report](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-candidate-instructions.md)), in the three scenes with many phrases 82%. Phrases differ from 18% (`a cake decoration`) to 96% (`a string instrument`).
- **Better names have not yet given more valid pictures.** A membership check raises valid names from 58% to 67% (rater A) and from 60% to 70% (rater B). In 32 changed image pairs, valid kinds with all conditions stay at 11 and 11, and 11 and 12. Over 80 draws, 2 and 3 fewer different kinds were counted with the check. No gain is shown, and harm is not shown either ([cycles 3 to 6](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/reviews/cycles-3-to-6.md)). The check stays optional and off.
- **Wording is not the lever.** Five other instructions did not pass the rule fixed before the run. Differences below about one kind for each prompt cannot be excluded.
- **Drawing:** with many phrases, 76% of the *valid* names are visible. Pens, spectacles and exact species fail often. Large objects with clear shapes work.

No next experiment is fixed. The candidates are in [Unresolved alternatives](#unresolved-alternatives).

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
| Other wordings of the instruction | [No arm passed](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-candidate-instructions.md) | A new way to ask with an expected gain above one kind for each prompt |
| Membership check as default | [Better names, no more valid pictures](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/reviews/cycles-3-to-6.md) | An image test with enough prompts that shows a gain |
| Sampling alone | [Every token at T = 2](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-every-token.md) gives 1.24 times the kinds of the push. The goal was 1.5 | None as sole mechanism. It is a part of the method |

## Unresolved alternatives

- **Is the encoder's choice better than any valid name?** A test needs the same insertion with names shuffled between seeds or taken from siblings. It matters for the scientific claim and not for the use of the node.
- **Better placement through inserted text.** Neutral text raised the kept place from 7 to 15 of 18 images. All changes lie in three of six prompts (p = 0.25 over prompts), and the cause is open. It adds no kinds, so it is a separate opportunity.
- **Choice without the vocabulary.** The method selects discrete tokens inside the encoder. The original aim of a choice without them is not reached.
- **Trained adapter.** It would have to beat about 90% transmission and two thirds of valid names. The labeled names could serve as its training signal.
- **Partly weakened category rows.** An option for later, with a strength that depends on the name. A wrong mask costs the subject.
- **Copied text rows with split attention weight, and variation of secondary objects.** Both are kept as separate uses.
- **Comparison with existing methods.** [Stage 0][stage0] has not run, so no claim to be better than other methods is possible.
- **Name in parentheses instead of commas.** In a list, an inserted name looks like one more item ([audit](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/architecture/semantic-insertion.md)). Parentheses could bind it to its phrase. The fixed rule did not require this test, and it was not drawn.
- **Prediction of a phrase's share of valid names.** The phrase is the strongest lever of the user. No rule for a new phrase was tested.
- **Little or no evidence:** more than 28 marked phrases or 373 text rows in images, neutral text of equal length with many phrases, INT8 image weights, LoRAs on the image model.

**Separate findings on large images** ([cycles 3 to 6](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/reviews/cycles-3-to-6.md)). They concern the Scale-Locked node and appear without expansion. At 2048x2048, independent restart noise with 4 steps in each stage, or a single stage, removes the grid pattern (two scenes, two seeds). At 4096x4096, double outlines come from the enlargement of the latent image. This rests on one picture. No default was changed.

## Where to find more

| Topic | Document |
|---|---|
| Review of cycles 3 to 6 | [cycles-3-to-6.md](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/reviews/cycles-3-to-6.md) |
| What the node inserts, and how it reaches the image model | [semantic-insertion.md](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/architecture/semantic-insertion.md) |
| Second research cycle: names, anchored seeds, patterns at 2048x2048 | [second-cycle.md](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/reviews/second-cycle.md) |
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
