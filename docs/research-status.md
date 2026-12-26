# Research status: evidence, ranking and next step

> **Update (26 December 2026):** This page preserves the 24 December snapshot below. Current production target is **Krea 2 Turbo only** (Raw testing is removed from the active roadmap; historical Raw findings stay in the evidence ledger). Read first: the [review of both phrase tests](reviews/phrase-tests-review.md), which corrects several statements that follow. Latest evidence: [check of the ComfyUI node](../results/krea2-node-hardening/README.md), 20 against 6 different kinds in three new scenes, conditions 45 against 43 of 48, no neutral arm, one rater. For random semantic seeds one new answer for each seed gives 4.2 different valid kinds in 8 images, independent blocks 4.6 and a fixed pool 3.3. Before: [krea2-phrase-isolation.md](results/krea2-phrase-isolation.md) separates semantic selection (`pool − neutral`: `+8/+7` conditions ignored, `+6/+5` all 4 conditions, `8/9`–`9/9` direct `V+transmitted`) from neutral placement rescue (`neutral − plain`: `place 7→15/18`, `p=0.0039`, zero diversity gain), replicates `pool − plain: works` (`+8/+8`), resolves the WSL `CLOCK_MONOTONIC` `2.87%` drift against Windows host and CUDA events, and supports the isolated Turbo reference in `semantic_expansion/comfyui_ref/` ([comfyui-integration-design.md](architecture/comfyui-integration-design.md)). Prior: [selection-assessment.md](architecture/selection-assessment.md), [krea2-phrase-fresh.md](results/krea2-phrase-fresh.md), [krea2-phrase-fresh-mechanism-audit.md](results/krea2-phrase-fresh-mechanism-audit.md).

What this project knows about generic prompts in Krea 2, which routes remain, and what should run next. State: 24 December 2026. Details and data are in the linked documents. Evidence classes follow [`research-contracts.md`](research-contracts.md). A ranking or a recommendation is a **judgment**, also where it cites data.

## Summary

- **The gap is real within its limits.** Krea 2 Turbo draws 18 of 21 listed plants by name. It shows 1 of these 18 in 24 images of `tropical plants`.
- **The open problem is choice.** States of a name, added to the generic prompt, give the plant in 15 of 16 images. Nothing tested so far supplies a valid choice without a name.
- **The next step is a small learned test on states of the text encoder, without images.** It asks whether a module can reach valid kinds of categories that it never saw.
- **No learned module has been trained and no Stage 0 image exists.** Statements about them are designs and expectations.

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
| Learned slots: feasibility and protocol | [learned-slots.md][slots], [krea2-semantic-slots.md][protocol] | PR 5 |

## What changed

1. **Proof of weak natural traces is no longer asked for before a learned module.** A module may add a choice, as long as the unchanged model can draw the result by name.
2. **The question is split.** Knowledge, access, choice, transmission, rendering and detection are separate quantities. A failed readout concerns detection only.
3. **One outcome is stricter.** Scene texts with plant names in the first steps now fail, because pineapple is a relative of a listed plant.
4. **One second reading changed.** With probable labels, settings change coverage. The deciding reading stays undecided.
5. **Raw against Turbo no longer stands for distillation.** Raw also lacks post-training, and guidance, steps and schedule differ.
6. **Runs are guarded.** Seeds, donors, held-out names and the contract version are checked by code before a model loads, in the runners that call the check.

## Evidence ledger

All image results are for Turbo unless noted, with labels by one vision model that knew the project. Counts are confirmed labels. The rate of missed small plants is unknown.

### Established within the stated limits

| Finding | Class | Basis | Practical consequence |
|---|---|---|---|
| The model draws many kinds that its generic prompt leaves out: 18 of 21 plants by name, 1 of these 18 in 24 generic images | Empirical | Five wordings for plants and landforms. The gap rule is met for two of them with confirmed labels and for four with probable ones. The others have too few labels for the rule | There is existing knowledge to reach. New claims need each wording reported alone |
| Wording moves the default: Monstera in 14 of 24 or 3 of 24 images | Empirical | `tropical plants` against `plants of the tropics` | One wording is not the category |
| Complete name states are portable: 15 of 16 images, states read after unrelated text | Empirical | 4 plants, 4 images each | Added tokens before the fusion are a working entry point, and the positive reference for a module |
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
| A random disturbance raises coverage: 5 of 16 | The control was weaker than planned and damaged 7 of 16 images | Empirical | No evidence for a gain. Stage 0 has a better control |
| Distillation causes the gap | Raw shows other scenes, and in 8 images no clear gain in listed plants | Empirical, small | Say "between Raw and Turbo". Image diversity is not coverage |
| The first Turbo step alone fixes the uniform scene | Raw for this step still gives the tall plant in 7 of 8 | Empirical, small | A longer hand-over is a new question |

### Unresolved

| Question | Why it matters | Settled by |
|---|---|---|
| Can a module learn states of valid kinds, and does this transfer to unseen categories? | It decides the main route | Learned slots, stages A and B |
| Does the image model accept such states like name states? | States that look right can still fail | Learned slots, stage C |
| Does the encoder's knowledge help, or do differences between kinds repeat across categories? | It decides between an encoder module and a simpler one | Arms `direct` and `encoder-inputs`, baseline `moved` |
| Can a request without a name, such as "an uncommon kind", already bring other kinds? | It would be a cheap baseline that a module must beat | Phrase test |
| Do Raw, a longer hand-over, the public diversity adapter or noise add kinds? | It sets the strongest method to beat, and shows whether Raw can teach | Stage 0 |
| Are explicit attributes, relations and exclusions kept? | Needed for any use | Constraint test after a pass in images |
| How many small plants do the labels miss? | It limits every zero | Open naming by a person on a random sample |
| Do results hold in ComfyUI, on INT8 weights and with LoRAs? (Production workflows use Krea 2 Turbo exclusively; Raw parity is not an active requirement) | Needed for any use | After a pass. ComfyUI also does not round the timestep as the reference does |

Not needed for the next step: the block in which an unchanged run chooses, and whether a kind is weakly present in it.

## Ranking of the candidates

Every entry is a **judgment** from the evidence above. No candidate was run on the model in its learned form. "Unseen" means categories without training data.

| Rank | Candidate | Why it stands here |
|---|---|---|
| 1 | **E.** Seeded slots in the frozen encoder, with a small adapter | Best entry point, pretrained knowledge, trainable without images |
| 2 | **S.** Selector vectors that never receive the category (arm `encoder-inputs`) | Cannot store a list per category. Less certain to train |
| 3 | **O.** Transition operators (baseline `moved`) | Little expected, but free. It runs on the states of rank 1 |
| 4 | **TC.** Transformer adapter with a code | Strong teacher. Needs training through the image model |
| 5 | **G.** Separate generator (arm `direct`) | Good control. Reaches unseen categories only if differences repeat |
| 6 | **T.** Transformer adapter without a code | Averages the kinds unless training states follow each teacher's path |
| 7 | **F.** First-step adapters | Evidence speaks for scenes and against kinds. Useful control |

| Criterion | E | S | O | TC | G | T | F |
|---|---|---|---|---|---|---|---|
| Contribution to the goal | High if it transfers | High if it works | Low to medium | Medium to high | Medium | Medium | Low for kinds, medium for scenes |
| Supporting evidence | Strong for the entry point, none for a learned choice | Same entry point. Early layers cannot hold a name | Weak: copied changes of the prompt's own tokens failed, added ones are untested | None for changed weights. The teacher is strong | Strong for the entry point | As TC | Named text in steps 0 to 1: 1 of 8 |
| Can a test separate explanations? | Yes, with S, G and O as controls | Yes. A pass excludes a stored list per category | Yes | Partly. A code can become an index of names | Yes, as control | Hard. Noise and kind are mixed | Yes, as control |
| Generalization | Possible through the encoder | Best argument for it | Only if differences repeat | Unknown | Only if differences repeat | Unknown | Not aimed at kinds |
| Probability of technical success | Medium on training categories, low to medium on unseen ones | Low to medium | Low | Medium on training categories | High on training categories, low on unseen ones | Low to medium | High for scenes, low for kinds |
| Training data | 105 categories, about 1,440 names | Same | Same states, no training | Images of named prompts from the model itself | Same as E | As TC, with preservation prompts | Few images, or a public file |
| Compute, estimated | 15 to 35 min per run | 15 to 35 min | None beyond the stored states | 4 to 15 h for a pilot | Within the 1 to 2 h for all arms | 4 to 15 h for a pilot | About 2 min of images for the public file |
| Engineering effort | Low: written up to the image test | Low: same code | Low: same code | High | Low as control, medium for use | High | Low: written |
| Cost at inference | One short encoder pass per prompt and seed | Same | Almost none | None per step if fixed, small with a code | Almost none | None after merging | None, or a switch after step 1 |
| Raw and Turbo | Production target is Turbo only (Raw testing removed from active roadmap; architecture is shared) | Same | Fitted states are tied to one fusion | Not prioritized (Raw is about 13 times slower) | Tied to one fusion | Not prioritized | Turbo only for the public file |
| Quantization | Image model unchanged. Trained with the FP8 encoder | Same | Same | Must be tested for each format | Same as O | Must be tested | Must be tested |
| LoRAs | Expected to combine. A LoRA on the fusion changes the target | Same | Same | Adds to the same weights | Same as O | Adds to the same weights | Adds to the same weights |
| Semantic guidance and Scale-Locked workflows | One ordinary conditioning tensor can serve all passes. **Not tested** | Same | Needs a patch at the projector, or full states | Active in every pass, untested | Needs a patch, or full states | Active in every pass, untested | Tied to steps, so multi-stage schedules need care |
| Regression risk | Low when off: the prompt's rows stay equal. Added rows do influence them in the image model | Same | Low when off | Changes explicit prompts too | Low when off | Highest: always active | Medium: quality falls if active too long |
| Learned from a failure | Much, if training names work | Much together with E | Little alone | Medium | Little alone | Little | Little beyond this adapter |

**What would change the ranking:** a pass of `moved` or `direct` on unseen categories puts the simpler form first. A pass of `encoder-inputs` makes the adapter unnecessary. Good training results without any transfer, also with more categories, move TC up. A clear gain in kinds by an arm of Stage 0 moves F or a Raw teacher up.

## Ten decisions

1. **Is a small learned proof of concept justified?** Yes. The gap is measured, and complete name states are sufficient at the planned entry point. The plan has a stop rule, and a failure is readable.
2. **Does a contract still prevent it?** No. One sentence in the evaluation protocol still asked for a coverage gain before *any* training. It contradicted the gates and is corrected in contract 2.4. Kept context and quality is an exit condition. Explicit constraints were never tested, so nothing may be claimed about them. The run needs the owner's approval.
3. **Must Stage 0 come first?** No. No choice in the training stages depends on it. It must come before larger training, before the choice of a Raw teacher and before any claim to be better than existing methods.
4. **What can run independently?** Encoding, training and the stop rule on states, and the image test against an unchanged Turbo. The comparison with other methods needs Stage 0. Two GPU runs must not share the card.
5. **Is the frozen encoder a stronger opportunity than a separate generator?** Probably, and this is a hypothesis. A separate generator reads the pretrained state of the prompt, but the kinds of an unseen category must then follow from differences that repeat across categories. The encoder can supply them from its own knowledge. The arm `direct` tests this, and `moved` tests the repetition without training.
6. **Encoder side, transformer side or both?** Encoder side first. If correct states fail in images, the next step is supervision of the same module through the frozen image model. A transformer adapter follows in two cases: the image model ignores correct states even then, or encoder modules learn their training names and do not transfer.
7. **What is the limiting factor?** The choice of a valid kind without a name, and its transfer to unseen categories. Transmission and rendering are shown for name states only, so the acceptance of generated states is part of the same uncertainty.
8. **What can be retired?** Proof of weak natural traces before training, the linear readout, and Raw against Turbo as a measure of distillation. The demand of the review that the default plant must become rarer is not adopted.
9. **What can be reused?** The gap checks, the 15 of 16 result as positive reference, the labels, the contracts and the stored images as paired baselines. Used seeds may serve paired development comparisons. They cannot confirm anything. The earlier fit over 337 names is not reusable, because it holds names from held-out categories.
10. **Which experiment gives the most for its effort?** Stage A of the learned slots, then the free baselines on its states, then the arm `encoder-adapter`. No images. See below.

## Recommended sequence

| Step | Content | Cost (estimate) | Continue if |
|---|---|---|---|
| 1 | **Stage A.** Encode the word lists and test whether the measure tells real names apart | 5 to 10 min GPU | At least 95% of the names are found again in another context, with a margin of at most 0.8 |
| 2 | **Baselines without training** (`moved`, `gaussian`, `dictionary`) on the 12 development categories | CPU, minutes | `moved` fails. If it passes, read it once on the unseen categories and test it in images before any network |
| 3 | **Arm `encoder-adapter`**, checked on development categories | 15 to 35 min GPU, below 25 GB | It reaches its training names |
| 4 | **Other arms**, then one final reading of the 24 unseen categories | Rest of the 1 to 2 h | One arm passes, or is undecided |
| 5 | **Phrase test** as a baseline, before or with step 6 | 80 images, about 8 min | Always |
| 6 | **Image panel** of the slots (stage C) | 128 images, about 13 min | It beats both controls without damage |
| 7 | **Stage 0**, parts 0 and 1 | 96 images, about 14 min plus loading | Its own rules |

- **Steps 1 to 3 are the experiment to approve now.** Together they take an estimated 20 to 45 minutes of GPU time, without images and without a download. Step 3 trains a model, so it needs an explicit yes. Files read: the Turbo weights (text fusion only), the FP8 text encoder and the tokenizer.
- If step 3 does not reach its training names, it says nothing about transfer. The protocol allows one longer run or one correction. The arm `encoder-inputs` can still pass alone.
- Step 2 needs a small change: the command `evaluate` computes the baselines only together with a trained arm.
- Step 5 has no registered seeds yet. Step 6 needs the connection from the slots to the image runner, which is not written.
- Stage 0 can move forward at any time. It must be complete before larger training. Its diversity adapter needs a download of 469 MB, and its other arms do not.
- The test of early against late encoder layers is a diagnostic. It helps to explain a failure of `encoder-inputs` and holds up nothing.

**A pass in steps 1 to 4 is a result about states and not about images.** SUBTEXT, the closest published method, was clearly weaker with a state loss alone than with added supervision through the image model.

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
[protocol]: https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-d7aij7/docs/experiments/krea2-semantic-slots.md
