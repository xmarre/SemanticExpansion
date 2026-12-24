# Research status: evidence, ranking and next step

What this project knows about generic prompts in Krea 2, which routes remain, and what should run next. State: 24 December 2026. Details and data are in the linked documents. Evidence classes follow [`research-contracts.md`](research-contracts.md). A ranking or a recommendation is a **judgment**, also where it cites data.

## Summary

- **The gap is real within its limits.** Krea 2 Turbo draws 18 of 21 listed plants by name. It shows 1 of these 18 in 24 images of `tropical plants`.
- **The open problem is choice.** States of a name, added to the generic prompt, give the plant in 15 of 16 images. Nothing tested so far supplies a valid choice without a name.
- **The first learned module stored its lists and did not transfer.** It reaches names of its training categories in 31% of draws, and names of unseen categories in 0.8% and 0%. This is a result about encoder states. No image was made with it.
- **The recommended next step is a measurement of the frozen encoder without training:** does it hold several valid kinds for a generic prompt at all? It is not built and not approved.
- **No Stage 0 image exists.**

| Topic | Document | Place |
|---|---|---|
| Adjudication of the independent review | [independent-review-adjudication.md](reviews/independent-review-adjudication.md) | PR 1 |
| Contracts, seeds, counting rules | [research-contracts.md](research-contracts.md), [evaluation-protocol.md](evaluation-protocol.md) | PR 1 |
| Relations of the branches | [branch-integration.md](branch-integration.md) | PR 1 |
| Literature | [literature-matrix.md](literature/literature-matrix.md) | PR 1 |
| Transformer adapters, self-distillation, other routes | [adapter-routes.md](architecture/adapter-routes.md) | PR 1 |
| Sampling, adapters and Raw (Stage 0) | [krea2-stage0.md][stage0] | PR 2 |
| Status of each mechanism hypothesis | [hypothesis-matrix.md][matrix] | PR 3 |
| Frozen text encoder, interface for added states | [frozen-text-encoder.md][encoder], [injected-conditioning.md][interface] | PR 3 |
| Causal and architectural model | [semantic-selection-model.md][model] | PR 4 |
| Learned slots: feasibility, protocol and first result | [learned-slots.md][slots], [krea2-semantic-slots.md][protocol], [result][slotresult] | PR 5 |

## What changed

1. **Proof of weak natural traces is no longer asked for before a learned module.** A module may add a choice, as long as the unchanged model can draw the result by name.
2. **The question is split.** Knowledge, access, choice, transmission, rendering and detection are separate quantities. A failed readout concerns detection only.
3. **One outcome is stricter.** Scene texts with plant names in the first steps now fail, because pineapple is a relative of a listed plant.
4. **One second reading changed.** With probable labels, settings change coverage. The deciding reading stays undecided.
5. **Raw against Turbo no longer stands for distillation.** Raw also lacks post-training, and guidance, steps and schedule differ.
6. **Runs are guarded.** Seeds, donors, held-out names and the contract version are checked by code before a model loads, in the runners that call the check.
7. **The first trained module narrows the learned route.** Supervision with fixed lists of names is not enough at this size.

## Evidence ledger

All image results are for Turbo unless noted, with labels by one vision model that knew the project. Counts are confirmed labels. The rate of missed small plants is unknown.

### Established within the stated limits

| Finding | Class | Basis | Practical consequence |
|---|---|---|---|
| The model draws many kinds that its generic prompt leaves out: 18 of 21 plants by name, 1 of these 18 in 24 generic images | Empirical | Five wordings for plants and landforms. The gap rule is met for two of them with confirmed labels and for four with probable ones. The others have too few labels for the rule | There is existing knowledge to reach. New claims need each wording reported alone |
| Wording moves the default: Monstera in 14 of 24 or 3 of 24 images | Empirical | `tropical plants` against `plants of the tropics` | One wording is not the category |
| Complete name states are portable: 15 of 16 images, states read after unrelated text | Empirical | 4 plants, 4 images each | Added tokens before the fusion are a working entry point, and the positive reference for a module |
| States of real names can be told apart after the fusion projector, also after another context: 95% on 12 development categories | Empirical | 138 categories, FP8 encoder | Learned states can be tested without images |
| Two tokens with equal output of the fusion projector give equal images | Source fact, checked in a test | Graph up to the projector | A training loss can compare 2,560 values per token and not 30,720 |
| The text states before the image transformer do not depend on the seed | Source fact | Execution path | A fixed change there cannot vary the kind between seeds. It needs a code |
| Named text in steps 2 to 7 is sufficient: 7 of 8. In steps 0 to 1 it gives 1 of 8 | Empirical, small | 4 plants, 2 seeds. The windows differ in length | A module acts in all steps or in the later ones. "Later steps are where the choice happens" is not shown |
| The installed text encoder is a complete language model with a tied output matrix | Source fact and header check | Local file | Added encoder computation needs no download |
| Tokens sampled inside the encoder equal prompt expansion | Derived, checked on a small model | Causal encoder | Such a variant is a baseline and not a solution |
| ComfyUI passes no attention mask to the model | Source fact | ComfyUI `0044fea` | A module must not append padding |

### Weakened or withdrawn

| Earlier idea | Now | Class | Consequence |
|---|---|---|---|
| A useful mechanism amplifies choices that are weakly present in generic runs | Unnecessary assumption. One narrow test found no gain over a random push | Judgment, with one empirical test | Not a priority, and no condition for training |
| A linear readout of image states shows hidden kinds | Failed on Monstera (area 0.35). Its components follow one shared axis | Empirical | Closed. No evidence that kinds are absent |
| Border positions explain that failure | The bias is real. The primary value is the same without the border | Empirical | No new readout for this reason |
| States between names are usable kinds | One averaged token per name: 0 of 16. States from one Gaussian: 0 of 16 with a missing listed plant | Empirical, these constructions only | A module must hit one kind. Learned short codes stay open |
| New scenes in the first steps free other plants | Scene texts fail by their rule. They also remove the category | Empirical, this strategy only | Other changes of these steps stay open |
| A module trained on lists of names learns to ask the encoder for kinds of any category | Not supported. `encoder-adapter`, 102 training categories: 31% hits on training categories, 1% on development, 0.8% on near and 0% on far categories. Later training steps reach 59% on training categories and none transfers on development ones | Empirical: one module, one initialization, states only | No more runs of this form. Learned slots with other supervision stay open |
| Differences between kinds repeat across categories | Copied differences (`moved`) give no hit. Even with the true category centre they add nothing to the centre alone | Empirical, linear differences in fused states, 12 development categories | A copied difference is no mechanism. A nonlinear operation is not tested |
| A random disturbance raises coverage: 5 of 16 | The control was weaker than planned and damaged 7 of 16 images | Empirical | No evidence for a gain. Stage 0 has a better control |
| Distillation causes the gap | Raw shows other scenes, and in 8 images no clear gain in listed plants | Empirical, small | Say "between Raw and Turbo". Image diversity is not coverage |
| The first Turbo step alone fixes the uniform scene | Raw for this step still gives the tall plant in 7 of 8 | Empirical, small | A longer hand-over is a new question |

### Unresolved

| Question | Why it matters | Settled by |
|---|---|---|
| Does the frozen encoder hold several valid kinds for a generic prompt? | The design of encoder slots assumes it. It was never measured | Continuation of generic prompts with the encoder's own output matrix, on development categories |
| Did transfer fail for lack of categories, or because no general operation was learned? | It decides whether a larger list is worth it | Training on many more categories, only if the encoder can supply the targets |
| Does the image model accept states from a learned module like name states? | States that look right can still fail | An image panel, after a module that transfers |
| Can a request without a name, such as "an uncommon kind", already bring other kinds? | It would be a cheap baseline that a module must beat | The phrase and a neutral phrase in images. No module is needed |
| Do Raw, a longer hand-over, the public diversity adapter or noise add kinds? | It sets the strongest method to beat, and shows whether Raw can teach | Stage 0 |
| Are explicit attributes, relations and exclusions kept? | Needed for any use | Constraint test after a pass in images |
| How many small plants do the labels miss? | It limits every zero | Open naming by a person on a random sample |
| Do results hold in ComfyUI, on Raw, on INT8 weights and with LoRAs? | Needed for any use | After a pass. ComfyUI also does not round the timestep as the reference does |

Not needed for the next step: the block in which an unchanged run chooses, and whether a kind is weakly present in it.

## Ranking of the candidates

Every entry is a **judgment** from the evidence above. "Unseen" means categories without training data. Only E has been trained, and only on encoder states.

| Rank | Candidate | State after the first run |
|---|---|---|
| 1 | **E and S with other supervision.** Seeded slots in the frozen encoder, with targets for many more categories that the encoder writes offline | Conditional: only if the encoder names several valid kinds. The form trained on lists is closed |
| 2 | **TC.** Transformer adapter with a code | First if the encoder names one or two kinds or none. It has the same risk: the code can become an index of trained names |
| 3 | **T.** Transformer adapter without a code | Averages the kinds unless training states follow each teacher's path |
| 4 | **F.** First-step adapters | Useful control. The evidence speaks for scenes and against kinds |
| – | **O.** Transition operators (`moved`) | Closed for linear differences |
| – | **G.** Separate generator (`direct`) | Not recommended. It has less access to knowledge than E, which already stored its list |

The place of rank 1 over rank 2 is weak. It rests on the cheap test that can decide it, and not on a positive sign for transfer.

The next table compares the candidates by criteria. **E** is the slot module with adapter, **S** the form that never receives the category (`encoder-inputs`).

| Criterion | E | S | O | TC | G | T | F |
|---|---|---|---|---|---|---|---|
| Contribution to the goal | High if it transfers | High if it works | Low to medium | Medium to high | Medium | Medium | Low for kinds, medium for scenes |
| Supporting evidence | Strong for the entry point. **Against transfer** when trained on lists | Same entry point. Early layers cannot hold a name | **Negative:** no hit on unseen categories | None for changed weights. The teacher is strong | Strong for the entry point | As TC | Named text in steps 0 to 1: 1 of 8 |
| Can a test separate explanations? | Yes, with S, G and O as controls | Yes. A pass excludes a stored list per category | Yes | Partly. A code can become an index of names | Yes, as control | Hard. Noise and kind are mixed | Yes, as control |
| Generalization | Not shown. Open with other supervision | Best argument for it, untested | None for linear differences | Unknown | Only if differences repeat | Unknown | Not aimed at kinds |
| Probability of technical success | Shown on training categories, low on unseen ones with lists | Low | Very low | Medium on training categories | High on training categories, low on unseen ones | Low to medium | High for scenes, low for kinds |
| Training data | 102 categories, about 1,080 names. More are needed | Same | Same states, no training | Images of named prompts from the model itself | Same as E | As TC, with preservation prompts | Few images, or a public file |
| Compute, estimated unless noted | 61 min for one arm with evaluation, **measured** | About 60 min | None beyond the stored states | 4 to 15 h for a pilot | Below 60 min | 4 to 15 h for a pilot | About 2 min of images for the public file |
| Engineering effort | Low: written up to the image test | Low: same code | Low: same code | High | Low as control, medium for use | High | Low: written |
| Cost at inference | One short encoder pass per prompt and seed | Same | Almost none | None per step if fixed, small with a code | Almost none | None after merging | None, or a switch after step 1 |
| Raw and Turbo | Same architecture, transfer untested | Same | Fitted states are tied to one fusion | Separate check, and Raw is about 13 times slower | Tied to one fusion | As TC | Turbo only for the public file |
| Quantization | Image model unchanged. Trained with the FP8 encoder | Same | Same | Must be tested for each format | Same as O | Must be tested | Must be tested |
| LoRAs | Expected to combine. A LoRA on the fusion changes the target | Same | Same | Adds to the same weights | Same as O | Adds to the same weights | Adds to the same weights |
| Semantic guidance and Scale-Locked workflows | One ordinary conditioning tensor can serve all passes. **Not tested** | Same | Needs a patch at the projector, or full states | Active in every pass, untested | Needs a patch, or full states | Active in every pass, untested | Tied to steps, so multi-stage schedules need care |
| Regression risk | Low when off: the prompt's rows stay equal. Added rows do influence them in the image model | Same | Low when off | Changes explicit prompts too | Low when off | Highest: always active | Medium: quality falls if active too long |
| Learned from a failure | Much: lists alone do not transfer | Little now | Linear differences do not repeat | Medium | Little alone | Little | Little beyond this adapter |

**What would change the ranking:** the encoder names several valid kinds: rank 1 holds and gets a new design. It names one or two, or none: TC moves first, and encoder slots are closed or limited. A gain in kinds by an arm of Stage 0 moves F or a Raw teacher up. A phrase without a name that brings several kinds favors S.

## Ten decisions

1. **Is a small learned proof of concept justified?** It was, and it has run. The module learned its training names and did not transfer. A second one is justified only with other supervision, after the encoder has been measured.
2. **Does a contract still prevent it?** No. One sentence in the evaluation protocol still asked for a coverage gain before *any* training. It contradicted the gates and is corrected in contract 2.4. Kept context and quality is an exit condition. Explicit constraints were never tested, so nothing may be claimed about them. Every run needs the owner's approval.
3. **Must Stage 0 come first?** No. No choice in the training stages depends on it. It must come before larger training, before the choice of a Raw teacher and before any claim to be better than existing methods.
4. **What can run independently?** The measurement of the encoder, training on states, the phrase test and Stage 0. The comparison with other methods needs Stage 0. Two GPU runs must not share the card.
5. **Is the frozen encoder a stronger opportunity than a separate generator?** Open. The module inside the encoder carried the *category* of an unseen prompt over, and no kind. A separate generator has no source for unseen kinds except repeated differences, and linear ones do not repeat. Whether the encoder holds a usable choice is the next measurement.
6. **Encoder side, transformer side or both?** The measurement decides. Encoder side if it names several valid kinds, otherwise the transformer side with a code. If a later module gives correct states that fail in images, supervision through the frozen image model comes before a transformer adapter.
7. **What is the limiting factor?** The choice of a valid kind without a name in categories that training did not contain. The first module shows this directly: it stores and does not generalize. Transmission and rendering are shown for name states only, so the acceptance of generated states is part of the same uncertainty.
8. **What can be retired?** Slots trained on fixed name lists, copied linear differences, proof of weak natural traces before training, the linear readout, and Raw against Turbo as a measure of distillation. The demand of the review that the default plant must become rarer is not adopted.
9. **What can be reused?** The gap checks, the 15 of 16 result as positive reference, the labels, the contracts and the stored images as paired baselines. Used seeds may serve paired development comparisons. They cannot confirm anything. The encoded word lists and the measure of hits remain usable. The near and far test categories of the slot run have been read, so a later module needs new ones. The earlier fit over 337 names is not reusable, because it holds names from held-out categories.
10. **Which experiment gives the most for its effort?** The measurement of the frozen encoder: below 10 minutes of GPU time by estimate, no training, no images. Every outcome changes the next design.

## Recommended sequence

**Done:** encoding of the word lists, baselines without training, and the arm `encoder-adapter` with its final reading. Verdict: `undecided` by the formal rule. The protocol fixed before the evaluation that this means no evidence of transfer and does not open the image stage. The other three arms and the image panel are not recommended in this form.

| Step | Content | Cost (estimate) | Consequence |
|---|---|---|---|
| 1 | **Measure the encoder.** Continue the generic prompts of the 12 development categories with its own output matrix. Count valid and different kinds | Below 10 min of GPU time. Code is not written | Several kinds: step 2a. One or two kinds, or none: step 2b |
| 2a | New slot design with targets for many more categories, written offline by the encoder | To be planned | Needs new test categories, a frozen plan and approval |
| 2b | Small test of a transformer adapter with a code | 4 to 15 h for a pilot | Needs its own plan, held-out categories and approval |
| 3 | **Phrase test** in images: `an uncommon kind` against a neutral phrase | 80 images for one category with five forms, about 8 min | A baseline for every module. It can run at any time and needs its own seeds |
| 4 | **Stage 0**, parts 0 and 1 | 96 images, about 14 min plus loading | Must be complete before larger training. Its diversity adapter needs a download of 469 MB, its other arms do not |

- **Step 1 is the next run to approve.** It trains nothing, downloads nothing and makes no image.
- Sampling names with the encoder is prompt expansion. Here it is an instrument and a source of training targets, and not the mechanism.
- A list by the encoder shows what the language model can name. It does not show that Krea 2 can draw it, or that a module can use it without writing words.
- The slot run made no image. Of its seeds, 2104 to 2107 have since been used by an encoder-layer test, 2108 to 2109 by an image test with rebuilt states, and 2110 to 2119 stay reserved.

## The independent review

| | Points |
|---|---|
| **Right** | The gap and the use of name states hold. Pineapple was counted as a discovery. One word hid that the control was weak and damaging. A fixed plant list was wrong. One axis dominates the readout, and the highest-5% value favors the border. A scaling step in unused code leaked between folds. Branches held old rules. Failed averages do not exclude learned modules, and natural traces are not a condition |
| **Wrong, or not supported** | Its fresh seeds were partly used. Its two hypotheses overlap. The default plant need not become rarer. Failure on unseen categories does not prove memorization. The fixed plant list was not without effect: one second reading changes. The border did not cause the failed readout. Distillation as the cause of the gap is not shown, in the project's data or in the cited papers. Kept context was not shown before training |
| **Not tested here** | Its times for training. They are plausible for a small head and say nothing about transfer |

## The project's own work

**Right**

- Rules fixed before the images, and a failed calibration that stayed failed.
- Complete name states as the test of the entry point, with states read after unrelated text.
- Separate counts for confirmed and probable labels, and a check of 30 images by a person.
- Negative results published with their limits.

**Overlooked**

- **It spent too much on natural traces.** Several tests searched for a choice that is already present in generic runs. The goal never required one.
- That a donor can be a relative of a listed plant, and that a verdict in one word can hide a second failure.
- That a list of unrelated names can hold held-out concepts. The review did not see this either.
- That Raw has no post-training.
- That sibling branches drift, that seeds need a registry, and that two of its own rules on training contradicted each other.
- That the encoder is a complete language model whose computation could supply the choice.
- Explicit constraints. No test covers them so far.

[stage0]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-17kxk3/docs/experiments/krea2-stage0.md
[matrix]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-xf9uyd/docs/architecture/hypothesis-matrix.md
[encoder]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-xf9uyd/docs/architecture/frozen-text-encoder.md
[interface]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-xf9uyd/docs/architecture/injected-conditioning.md
[model]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-chm6kh/docs/architecture/semantic-selection-model.md
[slots]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/architecture/learned-slots.md
[slotresult]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/results/krea2-semantic-slots.md
[protocol]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/experiments/krea2-semantic-slots.md
