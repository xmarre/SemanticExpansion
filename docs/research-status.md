# Research status

What is known about generic prompts in Krea 2, which routes are closed, and what comes next. State: 26 December 2026, up to the [image test of a marked phrase](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-images.md). The linked reports hold data, protocols and limits. Verdicts are quoted as published. **Exploratory** marks readings that no rule fixed before the run. Rankings are judgments.

## Current question

**Can the frozen text encoder choose several valid kinds for a marked phrase, so that Krea 2 Turbo draws them and keeps the rest of the prompt?**

- **Kinds are lost in the choice and in the drawing.** The encoder knows many kinds and mostly answers with one default. In longer prompts, new valid choices are also mostly not recognizable in the image. The cause of this second loss is open.
- **The best candidate needs no training.** It has three parts: a stored, name-free wish for variety, sampling at T = 2, and the encoder's own default excluded in half of the semantic seeds. It gives 3.87 effective valid kinds at 83% valid answers, against 2.65 at 76% for the ordinary request ([report](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-stored-rows.md)).
- **In images it does not reach the goal yet.** Fixed verdict of the [test with five longer prompts](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-images.md): *partly*. Distinct valid kinds with all conditions kept: 5 against 3 for the plain prompt (second rater 4 against 2). Without the conditions, both show 5. Of 15 choices, 6 were valid and new against the paired plain image, and 2 of these are recognizable. Clean valid kinds fall from 12 to 8 of 15 images.
- **The rest of the prompt stays intact:** 64 of 75 single conditions kept, against 61. A new choice costs about 0.2 s, against 5.4 s of diffusion.
- **Values from text overstate the use.** The 3.87 kinds are names in 100 open categories. They do not count what the plain image already shows.
- **Conditions narrow the choice.** In the text test, prompts with a condition give 3.02 kinds at 55% valid, against 2.42 at 62%. This misses the limit of 5 points for lost validity.

## Open decision

**Why are the chosen kinds not drawn: the construction, the long prompt or missing knowledge?** The [proposed control](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-phrase-images.md#7-one-recommendation) has at most 12 Turbo images and 2.5 GPU minutes, without training. It is **not approved** and has not run. It draws the six new valid choices twice: in place of the marked phrase in the long prompt, and alone in a short prompt. A text-only part tests other exclusions than the ordinary default.

| Outcome | Consequence |
|---|---|
| In place of the phrase works | New construction, then the design of the ComfyUI integration |
| Only the short prompt works | The long prompt suppresses the name. Its weight must rise |
| Neither works | Krea 2 does not draw these kinds from the name. The choice must prefer kinds that it can draw |

The design of the ComfyUI integration has not started. It would now fix a construction that does not reach the goal.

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
| Separate category rows compete with a name: with these rows masked, 5 of 8 kinds are recognizable, against 2 of 8 | [Mask](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-mask-images.md), [conditions](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-constraint-images.md), [partial strength](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-attenuation-images.md) | Eight prompts for each test. No single strength does everything |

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
| Sampling alone | [Every token at T = 2](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-every-token.md) gives 1.24 times the kinds of the push. The goal was 1.5 | None as sole mechanism. It is a part of the candidate |

## Unresolved alternatives

- **Trained prefix.** It must beat the training-free candidate, first on prompts with conditions. There the rows show no certain gain, and about a fifth of the answers break the condition.
- **Internal list.** It is the widest source so far, but it breaks conditions and sometimes stops after one name. It is not accepted as the final design.
- **Discrete choice inside the encoder.** The candidate uses one. Whether the final mechanism may do so is not decided.
- **Weakened category rows.** The failed drawings in longer prompts fit a competition between phrase and name, which is not proven. This is the softer form of replacing the phrase. The strength for each prompt is open.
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
