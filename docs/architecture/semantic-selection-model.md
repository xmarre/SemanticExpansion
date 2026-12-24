# From knowledge to a visible plant: what limits generic prompts

This model replaces the question "which of three explanations is true?" for the coverage gap of Krea 2. It separates eleven quantities, gives the evidence for each, and says whether its open part blocks engineering. The status of single hypotheses is in the [hypothesis matrix](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-xf9uyd/docs/architecture/hypothesis-matrix.md).

Evidence is for Turbo and mostly for `tropical plants`, with labels by one vision model and a scaled FP8 text encoder. Counts are confirmed plants.

## Conclusion

1. **The missing part is selection.** The model can draw most kinds and can receive a kind through added conditioning. Nothing tested so far supplies a valid choice without a name.
2. **No open question about weak kinds in generic runs blocks engineering.** A module that adds a choice needs a working entry point and existing knowledge. Both are shown for name states. It does not need the choice to be present beforehand.
3. **Two uncertainties do matter**, and only experiments settle them: whether states that a *learned* generator makes are accepted like name states, and how much of the gap comes from Turbo and its first steps.
4. **Both can be studied in parallel.** The second decides where a remedy is cheapest. It does not decide whether a learned generator is possible.

## The eleven quantities

| | Quantity | Evidence | Open | Blocks engineering? |
|---|---|---|---|---|
| 1 | Knowledge in the weights | Lower bound only: 18 of 21 plants and 13 of 16 landforms are drawn by name | Kinds that no prompt reached | No |
| 2 | Knowledge accessible through the text encoder | Name states carry the kind. Plant names share structure in the encoder (65% explained by other plants, against 52% by unrelated names) | Whether generic text already holds its members in a usable form | Only for a design that reuses the encoder without training |
| 3 | Access through explicit conditioning | Shown: 18 of 21 by name | Several kinds in one image | No |
| 4 | Generic conditioning and its specificity | The text states before the image transformer are the same for all seeds. The wording shifts the companions: Monstera in 14 of 24 or 3 of 24 | What a more specific state without a name looks like | No. This is what a mechanism has to produce |
| 5 | Distribution of compatible kinds | No measured target. Even coverage of a list is a reference and not a goal | Which spread is natural | No for a proof of concept. Yes for a claim about the right distribution |
| 6 | Selection of a kind | Generic Turbo keeps to a default: the tall banana-like plant in 40 of 40 images. No route without a name brings out missing kinds reliably | Where an unchanged run selects | **No.** A new selection step can be added without knowing this |
| 7 | Transmission of a selected kind | Shown: added name states from another context in 15 of 16, and added name rows after block 7 in 5 of 8 | Whether generated states are accepted as well. Averaged and sampled states did not transmit the wanted kinds. What a generator must produce is in the [interface note](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-xf9uyd/docs/architecture/injected-conditioning.md) | **Yes, for one point:** generated states. A learned proof of concept tests exactly this |
| 8 | Rendering | Shown by name. Blends and unreal plants appear with states between names | Quality with generated states | No, but it is a required measure |
| 9 | Detectability by one measure | A linear readout fails for Monstera, although Monstera is visible in 14 of the images. A blind labeler misses small plants, at an unknown rate | Decoders that account for other variation | **No.** A failed readout says nothing about 1 to 8 |
| 10 | Probability under ordinary sampling | 0 of 24 allows a rate up to 12% for one kind. The tall plant is in 2 of 8 Raw images, but Raw shows no more of the missing kinds | What was introduced between Raw and Turbo, and the part of guidance and the first steps | Not for a generator. **Yes for the choice of place**, encoder or image transformer |
| 11 | A new selection that uses existing knowledge | Not tested. 7 and 8 make it plausible | Whether it can be learned, and whether it transfers to new categories | **It is the engineering question itself** |

## What becomes of the three explanations

| Earlier explanation | Quantities that it mixed | Now |
|---|---|---|
| A. Other kinds are weakly present in a generic run | 6, 9 and 10 | Open and not needed. Presence, detection by one readout, and use by the model are three questions |
| B. Other kinds need added computation or conditioning | 4, 7 and 11 | Sufficient with names: shown. Necessary: open and not needed. An added step is a legitimate mechanism if the images show existing knowledge |
| C. The learned distribution favors a few modes | 5, 6 and 10 | Describes the observation well. Its cause is open: base model, post-training, distillation, guidance, or their mix |

**Raw against Turbo does not isolate distillation.** Krea [describes Raw](https://github.com/krea-ai/krea-2/blob/db3984f/README.md) as a checkpoint without distillation *and* without post-training. The two also differ in steps, guidance and schedule. A difference between them was introduced somewhere between Raw and Turbo, and no comparison of these two models says by which stage. The same limit holds for a hand-over from Raw to Turbo and for an adapter that uses Raw as its reference.

They can all hold together. A failure of A never supported B, and none of the three excludes a learned mechanism.

## Which uncertainties need an experiment

| Question | Needed for | Can wait? |
|---|---|---|
| Does the image model accept states that a learned generator makes? | Every encoder-side mechanism | **No.** First gate of a learned proof of concept |
| Does a change of the first Turbo steps, of guidance or of the base model bring back missing *kinds*, and not only layouts? | The place of the remedy, and the choice of a teacher | No, but it does not have to come first |
| Does a learned choice transfer to held-out kinds and categories? | Any claim of a general mechanism | After the first gate |
| Are explicit attributes, relations and exclusions kept? | Any use | After the first gate. Copied states left no visible foreign content, but explicit constraints were not tested |
| Is a kind weakly present in an unchanged run? | Only a mechanism that amplifies natural differences | **Yes** |
| In which block does an unchanged run select? | Nothing at present | **Yes** |
| Is the gap already in the base model? | Partly answered by the second question | Yes, beyond that |

## Earlier routes: what really ruled them out

| Route | What was tested | Ruled out by | Status now |
|---|---|---|---|
| Amplify natural differences between seeds | Text states after blocks 7 and 14, steps 0 to 1 | One implementation. Later tests show that these steps set the scene and hardly the plant | Not a priority. It needs explanation A, which was an unnecessary assumption |
| Read a kind from generic runs | One linear projection | One instrument with one dominant shared axis | Closed. No result of it would change the next design |
| Sample states from a Gaussian over plant names | One linear, single-mode construction | Evidence for this construction: 0 of 16, with blends | Says nothing about generators with several modes that keep token structure |
| One token per name | Plain averages, 0 of 16 | Evidence for averages only | A learned short code is open. Token structure is a variable to test |
| Rewrite the category tokens | Copied states, up to eight times stronger | Evidence for copied states | Learned changes of these tokens are open |
| Vary the first steps with scene texts | Texts that remove the category | Evidence for this strategy, with a [confounded design](../results/krea2-early-composition.md#corrected-reading) | Other changes of these steps, with the category kept, are open |
| Disturb the first steps at random | A control that was too weak and damaged 7 of 16 images. 5 of 16 with new kinds | Nothing | Open. Needs a matched strength and a check of quality |
| Raw for the start, Turbo for the rest | Hand-over at sigma 0.957, so Turbo still takes its second step. The tall plant is in 7 of 8 | The first Turbo step as the single cause, in 8 images | Open for a later hand-over, at sigma 0.90453. This is a new test of a longer interval, not a repair of an invalid one |
| Let the frozen language model choose inside the encoder | Nothing | An assumption, that every such route is only prompt expansion | Open for some variants. The test is: does the module choose vocabulary tokens at inference whose ordinary encoding gives the same conditioning? If so, it is prompt expansion, also when the states are used directly, because the encoder is causal ([details](https://github.com/xmarre/SemanticExpansion/blob/xmarre/project-thread-xf9uyd/docs/architecture/frozen-text-encoder.md)) |

**The emphasis on finding and amplifying natural choices is retired.** It rested on the assumption that a mechanism must reveal a choice that is already there. The goal needs valid and varied choices that use existing knowledge, whatever their source.

## Rules for new mechanisms

- **Existing or new knowledge:** a kind counts as existing if the unchanged model draws it by name. Training must be checked for kinds that it adds.
- **Selection apart from transmission:** transfers of names show rendering and transmission, and say nothing about selection. Test a generator first with states that rebuild known names. If these fail, the generator or its states are at fault, and the choice was never tested.
- **More kinds apart from a lost default:** all new kinds of the early-composition test stand beside the default plant. Loss of the default alone is no success.
- **A semantic seed is a design wish.** A fixed module can also change how noise maps to kinds. Separate control of the choice is a reason for a seed, and evidence for its necessity does not exist.
- **Gate for learned modules:** the entry conditions for a small reversible feasibility test, a measured gap and a sufficient place, are met. Kept context and quality is its exit condition, by the [research contract](../research-contracts.md#gates-for-learned-modules). The run itself still needs a frozen plan and approval.
