# Adjudication of the independent review

An independent review examined the repository at five fixed revisions (branch `review/gemini-independent-audit`, file `review/INDEPENDENT_REVIEW.md`, commit `c6cde60`). This document tests its consequential claims against source code and stored data. It also tests later corrections and qualifications of the review, called errata here. Neither source was taken as authoritative.

| Branch | Reviewed revision |
|---|---|
| PR 1 | `7971190` |
| PR 2 | `022938d` |
| PR 3 | `494afba` |
| PR 4 | `995da36` |

## Outcome

1. **No central result is reversed.** Named plants are drawn and the generic prompt leaves most of them out, name states work in another prompt, and the Monstera readout failed. All three were reproduced from raw labels or stored projections.
2. **Two evaluation defects changed a reported outcome.** One arm of the early-composition test moves from `undecided` to `fails`, because its text named a listed group. One sensitivity reading of the settings test moves from `undecided` to `context changes coverage`. The deciding verdict of the settings test does not change.
3. **The Monstera instrument was worse than reported, and the border is not the reason.** Its seven components are mostly one shared quantity. The failure says nothing about whether kinds are present in generic runs.
4. **The largest change to the roadmap:** proof of weak natural traces is no longer treated as a condition for a learned module. A small feasibility test needs a gap, a sufficient site, a frozen plan and approval.
5. **The review's Stage 0 rules could not be used as written.** Its hypotheses overlap, part of its seeds were used before, and several inferences are too strong.
6. **One further defect was found here.** An earlier fit used names from validation and held-out categories.

## How to read this

**Who produced the evidence.** The adjudicator also produced the visual labels, the label rules, the judge and the human check. Entries that rest on them carry the mark **[own labels]**. A recount of these labels tests the arithmetic. It cannot test whether the labels are right. The only outside evidence on the labels is a check of 30 images by one person.

**Recomputation.** Two scripts in `results/independent-review-adjudication/` read the raw labels, keys, distances and projections. They use none of the project's analysis code and none of the review's scripts. PR 3 recomputed the readout with separate code, and both agree within 0.0005 at all nine places.

**Status:** accepted, partially accepted, rejected, or unresolved.

**Class of a finding:**

| Class | Meaning |
|---|---|
| Known limit | The project's documents already stated it |
| New defect | Wrong or missing logic that ran |
| Latent defect | Wrong logic that never ran on data |
| Measurement limit | The instrument answers less than it seems to |
| Statistical concern | Dependence, sample size, multiple tests |
| Hypothesis | A claim about mechanisms or architectures |
| Roadmap | Changes what is done next |

## Overview

| | Finding | Class | Status |
|---|---|---|---|
| 1 | Pineapple counted as a new bromeliad | New defect | Accepted |
| 2 | Control called only `weak` although it also damaged images | New defect | Accepted |
| 3 | `scenes` removed the category | Known limit | Accepted |
| 4 | Fixed list of missing plants in the settings test | New defect | Accepted, "zero impact" rejected |
| 5 | Highest 5% of positions biased to the border | Measurement limit | Partially accepted |
| 6 | Contrast couples the directions, mixed divisor | Measurement limit | Partially accepted |
| 7 | One shared axis dominates the readout | Measurement limit | Accepted |
| 8 | A name direction is not a decoder | Measurement limit | Accepted as an argument, untested as a cause |
| 9 | Exception after block 12, step 3 | Statistical concern | Accepted |
| 10 | Features scaled outside the cross-validation | Latent defect | Accepted |
| 11 | Branches with old contracts | New defect | Accepted |
| 12 | Hand-over leaves the second Turbo step in place | Known limit | Accepted, no code defect |
| 13 | Timestep rounded to bfloat16 | Known limit | Accepted, no deviation from the reference |
| 14 | Attention mask in ComfyUI, positions, added tokens | Known limit | Accepted |
| 15 | The coverage gap | Hypothesis | Accepted within its limits |
| 16 | Missed labels as an explanation of the gap | Measurement limit | Accepted, and extended |
| 17 | Blinding, repeated images, human check, second labeler | Known limit | Accepted |
| 18 | Raw and Turbo, and distillation | Hypothesis | Partially accepted |
| 19 | Late steps, block 7, small samples | Statistical concern | Accepted, mostly known |
| 20 | Averages, Gaussian states, amplified differences | Hypothesis | Accepted |
| 21 | "All three conditions for training were already met" | Roadmap | Partially accepted |
| 22 | Stage 0 and Stage 1 of the review | Roadmap | Partially accepted |
| 23 | Literature claims | Hypothesis | Partially accepted |
| 24 | Held-out names in an earlier fit | New defect | Found in this adjudication |

## Evaluation code

### 1. A donor counted as a discovery [own labels]

- **Original claim:** the arm with unlisted plant names shows a new listed plant in 2 of 16 images, verdict `undecided`.
- **Review:** the text of seed 26 was `tropical plants, pineapple`. Pineapple is a bromeliad, and the bromeliad is a listed concept.
- **Evidence:** in `early_composition.py` at `995da36`, the genera of the early names are removed only from the count outside the list. The listed count never excludes them. The result text already named the mistake. The code and `analysis.json` did not reflect it.
- **Reproduction:** 2 of 16 with confirmed labels: bromeliad (seed 26) and croton (seed 28). Without the donor's botanical family it is 1 of 16. With probable labels, 5 becomes 4. No other early name removes a counted plant.
- **Status:** accepted.
- **Revised interpretation:** the arm **fails** by its own rule. The fixed table then reads `fails` / `fails`: evidence against scene texts in steps 0 to 1, and against nothing else.
- **Affected:** early composition only. Tests with name donors count the donor on purpose as the target.
- **Correction:** PR 4 publishes a second, named verdict beside the first (`7450d85`, `d8b71e0`). The shared contract excludes donors and their family in every later analysis, for listed and for open names.
- **Implication:** a family is a broad unit. It can remove a real discovery, so the counts without the exclusion are always shown as well.

### 2. One word for independent properties [own labels]

- **Original claim:** the random control is `weak`, because it moved the latents 0.43 times as far as the scene texts.
- **Review:** the same control also damaged 7 of 16 images, which the rule calls too strong. The code tests the distance first and never reports the second state.
- **Evidence:** the conditional expression in `early_composition.py` returns one word. The number of damaged images stood in a neighboring field.
- **Reproduction:** good quality in 9 of 16 random images, against 14 unchanged ones. Of the 5 random images with a new plant, only 2 have good quality.
- **Status:** accepted.
- **Revised interpretation:** the control is weak **and** damaging. It cannot serve as a matched control in either direction, and its 5 of 16 is no evidence for a gain.
- **Affected:** the control reading of early composition. The verdict does not change, because no gain of the scene texts exists.
- **Correction:** PR 4 reports strength, damage and category loss separately. The contract requires this for every control.
- **Implication:** whether a matched disturbance of the first steps widens coverage is open.

### 3. The scene texts removed the category [own labels]

- **Original claim:** scene texts in steps 0 to 1 do not reach the threshold.
- **Review:** the arm took `tropical plants` out of these steps, and only 2 of 16 images fully keep the category. The conclusion that early steps cannot diversify plants would be too strong.
- **Evidence:** the protocol names this difference between the arms and limits the failure to these texts.
- **Reproduction:** 0 of 16 with and without the category filter, for both label readings. The filter therefore does not produce the zero.
- **Status:** accepted as a limit. The review's wording attacks a claim that the project did not make.
- **Revised interpretation:** this strategy failed. Early steps as a site stay open.
- **Affected:** none beyond the text.
- **Correction:** the result states the filtered share in its corrected reading.
- **Implication:** later early-step tests keep the category in all arms.

### 4. Fixed list of missing plants [own labels]

- **Original claim:** settings give `undecided`, with confirmed labels and with probable ones added.
- **Review:** `setting_check.py` holds a fixed set of plants that are not missing, for both readings. The review calls the effect zero, because coconut palm appears in no image.
- **Evidence:** the set at `995da36` also misses calathea. It is probable in one generic image, so it is not missing once probable labels count.
- **Reproduction:** with probable labels the settings show banana, croton, fan palm, tree fern and bromeliad, in two settings. The control shows calathea and fan palm. Without calathea the control has one missing plant, which its limit allows.
- **Status:** the defect is accepted. **The claim of zero impact is rejected:** the sensitivity reading changes to `context changes coverage`.
- **Revised interpretation:** the deciding reading stays `undecided`. The change hangs on one label in one control image, and the labels are not blind to the setting, so it is a weak hint.
- **Affected:** the settings test.
- **Correction:** PR 4 derives the set from the committed gap analysis for each reading.
- **Implication:** a defect can be harmless for the plant that someone checks and not for another one. Recompute the whole output.

## The Monstera readout

The projection of generic image states on the direction of the Monstera name did not separate 14 images with Monstera from 9 without it. **[own labels]** All entries here use the stored projections of all nine places (three blocks, three steps).

### 5. Border positions

- **Original claim:** the mean over the highest 5% of positions is a secondary value that finds small plants.
- **Review:** without centering, this value collects fixed places at the image border. The review treats this as a cause of doubt about all such values, and says that the places other than block 10, step 2 cannot be checked.
- **Evidence:** `components.py` at `494afba` selects the highest positions without subtracting the mean of each position.
- **Reproduction:** at block 10, step 2, 25.6% of the selected positions for Monstera and 22.2% for cacao lie on the outer ring, which holds 6.15% of all positions. The complete position file exists outside the repository, and its hash is in `readout.json`. At block 12, step 3 the share is 8.7%.

| Monstera, area under the curve | All positions | Without the ring | Centered by position |
|---|---|---|---|
| Block 10, step 2, mean (primary) | 0.349 | 0.349 | – |
| Block 10, step 2, highest 5% | 0.476 | 0.492 | 0.452 |
| Block 12, step 3, highest 5% | 0.770 | 0.778 | 0.627 |

- **Status:** partially accepted. The bias is real. **That it contributed to the failure is rejected** for the primary value, and it does not produce the late exception.
- **Revised interpretation:** the raw highest-5% value mixes fixed places with places that differ between images.
- **Affected:** the nine secondary values. The stop used the mean.
- **Correction:** PR 3 reports centered values and the border share (`469f830`).
- **Implication:** spatial summaries need the mean per position removed, and the complete maps must be kept.

### 6. Contrasted directions

- **Original claim:** each direction is the change by a name minus the mean change by the other names.
- **Review:** this equals a scaled distance from the common mean, so the seven directions depend on each other. The report also projects uncontrasted changes on contrasted directions.
- **Evidence:** the identity is exact algebra. For the seven directions, scaled by their lengths, the sum is zero.
- **Reproduction:** the scaled projections of every image and position add up to zero within 2 in a million. The directions alone, with states that vary equally everywhere, would give a first axis with 43% of the variance. The measured share is 67%.
- **Status:** the dependence is accepted. **The mixed projection is rejected as a defect of the reported ratio:** a component is itself an uncontrasted projection, so the uncontrasted change is its matching unit. It would be wrong only in a comparison with the length of the direction, which no result makes.
- **Revised interpretation:** some negative relations between kinds are certain in advance. The bicycle's 0.698 is mainly the mirror of Monstera's 0.349 and detects no bicycle. Projections that correlate far more than their directions do (−0.85 against −0.37) are still a finding about the states.
- **Error in the review:** for tulip, lantana and bicycle it gives the two values in the opposite order to papaya. For tulip at block 10, step 2, the direction has length 89.0 and the whole change by the name is 30.7 along it. So about two thirds of this direction is the subtracted mean of the other names.
- **Affected:** every comparison with a control direction. The stop holds without any control, because p is 0.89.
- **Correction:** PR 3 stores contrasted and uncontrasted values with separate names (`469f830`, `512c06d`).
- **Implication:** six contrasts from the same mean are not six independent controls.

### 7. One shared axis

- **Original claim:** the components follow a general property of the picture, such as light, more than a kind.
- **Review:** the first principal component holds 67.2% of the variance at the primary place and up to 94.6% elsewhere.
- **Reproduction:** 67.2%, and 43% to 95% over the nine places, for components at equal variance. The rank correlation with brightness is −0.60 for Monstera over 24 images and −0.59 over the 23 with a clear label.
- **Status:** accepted. The original text saw the direction of the effect and not its size.
- **Revised interpretation:** the instrument measured mostly one quantity seven times.
- **Affected:** the readout and its table of natural variation.
- **Correction:** PR 4 added the coupling to the result and corrected the number of images in one table from 24 to 23.
- **Implication:** no plan may read missing plants with this instrument.

### 8. A stable direction is not a decoder

- **Original claim:** the direction is stable (cosine 0.96 between halves), so instability is not the reason for the failure.
- **Review:** a direction that describes an intervention need not separate natural images, if other variation along it is large. A constructed example shows the effect.
- **Evidence:** the argument is correct linear algebra. The example proves that it can happen. It does not show that it happened in Krea 2.
- **Reproduction:** findings 6 and 7 show large shared variation, which fits the argument. No decoder that corrects for it was tested, and 23 images could not support one.
- **Status:** accepted as an argument, untested as the cause.
- **Revised interpretation:** the result rejects one readout. It does not show that Monstera, or any other kind, is absent from these states. The original result already said this.
- **Correction:** none in code.
- **Implication:** the calibration stays stopped. A more flexible probe on the same images would fit noise.

### 9. The late exception

- **Original claim:** one of 17 secondary values reaches 0.77 (p = 0.016), is found by searching and is no pass.
- **Review:** it does not survive correction for the 18 values.
- **Reproduction:** exact p 0.0164, Holm 0.295, and 0.160 for the best of 18 with shuffled labels, which keeps the dependence between the values (the review gives 0.163). The uncertain seed 22 changes the area to 0.778 or 0.743.
- **Status:** accepted. The original reading was already the same.
- **Implication:** no follow-up of this value.

### 10. Scaling before cross-validation

- **Original claim:** `probe.py` predicts concepts from states with held-out groups.
- **Review:** features are standardized over all images before the folds are formed.
- **Evidence:** correct at `494afba`. The kernel scale also came from all images. No result was ever produced with this code.
- **Reproduction:** by reading. The permutation test would have stayed valid, because the scaling uses no labels. Only the estimated accuracy could be biased.
- **Status:** accepted, latent.
- **Correction:** PR 3 computes center, spread, scale and class weights inside each fold (`469f830`).

## Repository

### 11. Branches with old contracts

- **Original claim:** shared rules live on PR 1 and reach the other branches by merges.
- **Review:** no branch held the complete state, and PR 4 used an older label document.
- **Reproduction:** the review's commit counts are exact. The analysis and the way to integrate are in [branch-integration.md](../branch-integration.md).
- **Status:** accepted.
- **Affected:** the ranking of label readings in documents on PR 4. The label data of PR 4 was produced with the current rules on PR 1, so no label is invalid.
- **Correction:** a versioned contract with file hashes. A plan names its version, and a runner refuses to start on another one. The runners of PR 2 and PR 3 call this check.
- **Implication:** agreement between branches is checked by code and not by memory.

## Execution path

### 12. The hand-over between Raw and Turbo

- **Original claim:** Raw for the first Turbo interval, then Turbo, gives the tall default plant again. The first Turbo step alone does not explain the uniform scene.
- **Review:** the hand-over at 0.957 leaves the step from 0.95672 to Turbo, and a published diversity adapter trains at exactly this noise level. The review calls this a flaw and asks for a hand-over at 0.90453.
- **Evidence:** the code splits exactly at the second Turbo value. The document describes this and says that a later hand-over is untested.
- **Reproduction:** the Turbo values are 1, 0.95672, 0.90453, 0.84035 and so on. The tall plant is in 7 of 8 images **[own labels]**.
- **Status:** accepted as a limit. It is no code defect.
- **Erratum on 0.90453:** the review pairs this value with the Raw step at 0.90220. The difference is 0.00233 and would be a mismatch of noise levels. **Confirmed.** The existing split avoids it: it ends the last Raw step exactly at the Turbo value. Only the position of the split was fixed in code.
- **Revised interpretation:** the pilot excludes the very first step as the only cause, and nothing more.
- **Correction:** PR 2 makes the hand-over a parameter (`f231110`).
- **Implication:** a later hand-over also gives Raw more steps with guidance. It does not isolate distillation.

### 13. Timestep rounding

- **Review:** rounding to bfloat16 shifts the Turbo timestep by up to 1.72 on a scale of 1000. ComfyUI keeps full precision.
- **Reproduction:** shifts of +0.31, +1.72, −0.51, −1.70, +1.68, −1.13 and −0.35 for the second to the last Turbo step. Raw reaches 1.90, which the review does not give. In diffusers 0.43.0 the pipeline casts the timestep to the dtype of the latents.
- **Status:** accepted as a fact. It matches the reference code and is no defect of the project.
- **Unresolved:** the effect on images. ComfyUI was not inspected for this entry.
- **Implication:** a module with a timestep input must be tested with both values before use in ComfyUI.

### 14. Mask, positions and added tokens

- **Review:** ComfyUI passes no attention mask, unlike the reference. Positions and added tokens match upstream.
- **Reproduction:** in diffusers 0.43.0, the mask closes padding in the text refiner and in all blocks, attention output has no bias, and its gate acts before the output projection. This supports the linear split of attention contributions.
- **Status:** accepted. The diffusers statements were checked here. The ComfyUI statement was confirmed by PR 3 in ComfyUI `0044fea`: `comfy/model_base.py` line 2923 does not pass the mask, and `comfy/ldm/krea2/model.py` calls the text fusion and the blocks with none (lines 351 and 391). The adjudicator could not reach that source. A test on PR 3, `tests/test_comfyui_parity.py`, shows that appended tokens equal tokens in open padding rows. The interface for a module is in its `docs/architecture/injected-conditioning.md`.
- **Revised interpretation:** the missing mask is not wrong by itself, because ComfyUI sends no padding. It becomes wrong as soon as a module appends padded tokens.
- **Implication:** a module for ComfyUI appends only tokens that shall be read.

## Evidence for the gap and its causes

### 15. The coverage gap [own labels]

- **Original claim:** Turbo draws most listed plants by name and shows almost none of them for `tropical plants`.
- **Review:** the gap holds. It writes the result as 18 of 18 named plants.
- **Reproduction:** the denominator is 21.

| 24 generic images | Confirmed | Confirmed or probable |
|---|---|---|
| Drawn by name, of 21 | 18 | 19 |
| Of these, in generic images | 1 (Monstera, 14 images) | 2 (Monstera 15, calathea 1) |
| Ti plant, not tested by name | 0 | 7 |

An earlier pass with looser criteria gave 19 of 21, and ti plant as clear in 8 images. The same images lost a level under the present rules.

- For `a natural landform`, 13 of 16 are drawn by name and none is confirmed in 24 generic images. One is probable.
- `plants of the tropics` shows Monstera in 3, ti plant in 4 and banana in 2 images. The wording changes which plants appear.
- **Status:** accepted within one model, two categories, these wordings and an FP8 text encoder.
- **Revised interpretation:** "the generic prompt has one fixed default" is too simple. The set is narrow, and wording moves it.
- **Implication:** report every wording separately, and never use one wording as the category.

### 16. Missed labels as an explanation

- **Review:** even if only 37% of plants were seen, uniform sampling of 18 kinds would not look like the data. It adds that unequal visibility could widen the gap.
- **Reproduction:** confirmed. Unequal visibility was then simulated: Monstera seen in 95% of cases, every other plant in 5%, with 1, 3, 6 or 10 kinds per image. One visible kind together with 14 or more Monstera images appears in fewer than 1 in 10,000 runs. With 1% for the others and 10 kinds per image it appears in about 4%.
- **Status:** accepted and extended.
- **Limit:** the simulation assumes that all kinds are equally likely in the image. It shows that missed labels alone do not turn an even distribution into this one. It does not give the true rate of small hidden plants.
- **Implication:** a later claim about coverage needs a random sample with open naming by a person.

### 17. Quality of the labels [own labels]

- **Review:** one vision model labels everything. The second pass of the gap check has `blind: false`. Images repeat between sets. The second labeler is the text encoder of the generator. The human check used 30 chosen images and hints.
- **Reproduction:** all 66 labels of the second pass have `blind: false`. In the test sets inside the model, 26 of 58 or 66 images are carried over with their labels. Zero errors in 15 confirmed images allow a rate up to 18.1%, and zero in 3 absent images up to 63.2%.
- **Status:** accepted. The documents already stated each point. The second labeler failed its criteria and is not used.
- **Revised interpretation:** confirmed labels are fairly safe for clear images. The rate of missed plants is unknown.
- **Further limit:** the adjudicator has now read the results of all branches. Labels by this labeler of further images from the same arms are not blind.
- **Correction:** rules for blinding, prior knowledge and open naming in [visual-labeling.md](../visual-labeling.md).

### 18. Raw, Turbo and distillation [own labels]

- **Review:** the tall plant is in 40 of 40 Turbo and 2 of 8 Raw images, so distillation collapses the output. The project missed this confound.
- **Reproduction:** on the same seeds 0 to 7: Turbo 8, Raw 2, Raw without guidance 2, Raw followed by Turbo 7. Turbo against Raw gives 6 pairs to 0, p = 0.03 two-sided. The spread between seeds is 17.6 for Turbo, 19.4 for Raw, 23.4 without guidance and 17.6 for the mixed run.
- **Status:** partially accepted. The difference is real for this plant and this scene. **It is no evidence about coverage:** in these pilot images Raw showed no more of the missing plants. It also mixes weights, number of steps, guidance and schedule, which the pilot stated. In addition, Raw had no post-training, so even at equal sampling a difference could come from post-training or from distillation ([source](../literature/literature-matrix.md#corrections-to-claims-about-this-literature)).
- **Revised interpretation:** Turbo intensifies the default scene. Whether it reduces the number of kinds is open, with 8 Raw images as the only data.
- **Implication:** the comparison deserves a direct test with coverage as the measure.

### 19. Late steps, block 7 and sample size [own labels]

- **Original claim:** named text in steps 2 to 7 gives the plant in 7 of 8 images, in steps 0 to 1 in 1 of 8. Text rows after block 7 give 5 of 8, after block 14 none.
- **Review:** six steps are compared with two. Eight images are four plants with two seeds and not eight independent cases.
- **Reproduction:** all counts are confirmed. Two-step windows give 1 of 8 (steps 0 to 1) and 2 of 8 (steps 2 to 3), and steps 4 to 7 give 1 of 8. By plant, the difference between the long and the first window is 2, 1, 1 and 2 images. With plants as units, the smallest possible one-sided p is 0.06, against 0.016 per image.
- **Status:** accepted. The result of the later test already said that position and duration are not separated.
- **Revised interpretation:** named text in later steps is **sufficient** here. That later steps are the place of the choice is not shown.
- **Affected:** any statement on timing.
- **Implication:** compare windows of equal length, and report the number of concepts beside the number of images.

### 20. Constructed states [own labels]

- **Original claim:** added name tokens work in 15 of 16 images. One averaged token per name gives 0 of 16, and states sampled around 160 plant names bring out no missing plant.
- **Review:** the failures reject these constructions only. A learned short code or a generator with several modes was not tested.
- **Reproduction:** 15 of 16 (papaya, cacao and lantana 4 of 4, moth orchid 3 of 4) and 0 of 16 are confirmed.
- **Status:** accepted. The claim that amplified differences between seeds failed is equally narrow: steps 0 to 1, two blocks, two gains, 8 seeds.
- **Implication:** token structure is a variable that a generator must handle. Its failure as an average is a warning and no proof.

## Roadmap

### 21. Conditions for training

- **Original rule:** training needs a gap, a sufficiency result with controls at a named site, and a check that the change preserves context and quality.
- **Review:** all three were met before the Monstera readout, and the readout added a needless condition.
- **Evidence:** the first two exist. The third cannot exist before there is a module, because it describes the module's own behavior. The contract never demanded weak natural traces.
- **Status:** partially accepted. The added condition was unnecessary. The third condition was **not** met.
- **Correction:** the contract now separates a small feasibility test from larger training. Context and quality are an exit condition of the first.
- **Implication:** a module that adds a choice is a legitimate mechanism if the unchanged model can draw the result by name. This opens the way for a design. It does not approve a run.

### 22. The review's experiments

| Statement | Test | Status |
|---|---|---|
| Seeds 40 to 55 are fresh | 40 to 47 gave the directions of the Monstera readout. 48 to 63 belong to an unrun plan. A scan of all committed plans and results found no use of 2000 to 2047 or 2100 to 2103 | **Rejected.** Erratum confirmed. New ranges are in the [seed registry](../evaluation-protocol.md#seeds) |
| H0 and H1 separate the outcomes | If only the adapter arm passes and the three Raw arms stay at or below 3 kinds, both rules hold. If kinds rise and the tall plant stays, neither does | **Rejected.** Erratum confirmed: the rules overlap and leave gaps |
| Recovery needs the tall plant in at most 10 of 16 images | New kinds can stand beside the tall plant. All new kinds of the early-composition test did | **Rejected** as a condition for coverage. Report it separately. Erratum confirmed |
| Failure on unseen categories confirms memorization | It fits memorization, too few training categories, a weak module and concepts that the model cannot draw | **Rejected.** Erratum confirmed. A test needs seen concepts, unseen concepts and unseen categories side by side |
| Training takes under an hour without gradients through the image model | This holds at most for a small head on stored text states. It covers no image loss, no search and no evaluation | **Unresolved**, not measured. Erratum confirmed as a limit of the estimate |
| 16 paired seeds decide | For a rise from 3% to 30% of images, the power of the one-sided paired test is 0.42 with 16 pairs and 0.87 with 32 | **Rejected** for a confirmation, usable for a first screen |
| `landforms` as an unseen category | It is a development category whose images shaped several rules | **Rejected.** Use the held-out categories |
| Test the sampling baselines before a learned module | Both answer different questions: where a remedy is cheapest, and whether generated states work | Partially accepted. They can be prepared in parallel |

### 23. Literature

By its own list of sources, the review read two of its most important papers only as search extracts. The literature work of the project checked the claims. Its [evidence matrix](../literature/literature-matrix.md#corrections-to-claims-about-this-literature) holds the sources, and this table only the consequence. The adjudicator did not read these sources again.

| Claim of the review | Verdict of the matrix | Consequence |
|---|---|---|
| Coarse conditions in distillation explain the collapse of generic categories in Turbo (arXiv:2612.35009) | Not supported. Other models, no diversity over seeds, and only a two-dimensional example of the collapse. Read as abstract and overview only | A motive for a test, not a cause |
| A bias in the first step restores about 90% of the teacher's diversity (arXiv:2610.37110) | Holds for one model and an image distance. 56% for a video model | No evidence on kinds |
| The first step cannot be trained, and this method acts on the same step as the Krea 2 adapter | Wrong. The method adapts the first step, the adapter the second | The two are different interventions |
| The Krea 2 Turbo diversity adapter trains at 0.9567 and does not change meaning | Holds, by its model card. Nobody tested subordinate concepts | Worth one arm |
| A paper used a broken baseline for annealed conditioning noise | Not shown. The numbers follow from the published formula | No reason to dismiss either |
| Dead features and border features in other models explain the Monstera readout | Analogy only | Finding 5 speaks against the border part |

**Status:** partially accepted. No claim about a cause in Krea 2 is supported by this literature.

### 24. Held-out names in an earlier fit

- **Original claim:** the 337 names of the name-space fit contain no listed plant.
- **Finding:** true for `tropical-plants`, but `experiments/name-space.json` holds concepts of other lists: saguaro, agave, aloe and prickly pear from the held-out `desert-plants`, five buildings such as castle and pagoda from the held-out `buildings`, and 16 birds from the validation list.
- **Reproduction:** `contract.protected_names` finds them by name or last word. It also reports `rose` because of the desert rose, which is not counted here.
- **Status:** accepted. The review did not report it.
- **Affected:** no published result, because these categories were never generated. The fitted means and covariances are not usable for a method that is later tested on these three categories.
- **Correction:** PR 3 states the limit in its protocol (`512c06d`). The plan check refuses such names. The rule in the contract now covers unrelated controls in a fit as well.
- **Implication:** `desert-plants` is the only unseen category in a known domain. Keeping it clean matters more than any single fit.

## Errata to the review

| Erratum | Test | Status |
|---|---|---|
| Seeds 40 to 47 were used | Finding 22. The observed ranges 0 to 47 and 1000 to 1015 agree with a separate scan | Confirmed |
| The Raw step at 0.90220 misses the hand-over by 0.00233 | Finding 12 | Confirmed. The existing split lands exactly |
| The rules H0 and H1 overlap | Finding 22 | Confirmed. They also leave outcomes without a rule |
| The limit of 10 of 16 for the tall plant is withdrawn | Finding 22 | Confirmed |
| Failure on unseen categories does not confirm memorization | Finding 22 | Confirmed |
| The memory and time estimates cover a small head only | Finding 22 | Confirmed as a limit. Not measured |
| Contrast makes directions dependent | Finding 6, sum of zero | Confirmed |
| Projections correlate more than the directions do | Finding 6 | Confirmed |
| The part of the border in the failure is not established | Finding 5 | **Now tested:** none for the primary value |
| Maps of block 10 say nothing about block 12 | Finding 5 | Correct, and **now measured** at block 12: 8.7%, area unchanged without the ring |
| A stable direction is not a decoder, and a failed decoder does not show absence | Finding 8 | Confirmed as an argument |

## What changed in the shared contract

| Change | Finding |
|---|---|
| Donors and their families never count as new | 1 |
| Strength, damage, category and coverage as separate values | 2 |
| Corrections as a second, reproducible output | 1, 4 |
| Versioned files and a plan check | 11 |
| Seed registry | 22 |
| Rules for blinding and open naming | 17 |
| Protected names for fits and training data | 24 |
| Separate gates for a feasibility test and larger training | 21 |

## Open points

- The true rate of missed plants in generic images.
- The part of distillation, guidance and first steps in the number of kinds.
- Whether states from a learned generator work like name states.
- The effect of timestep rounding on images.
- Whether the frozen text encoder can supply the choice. The review's statements about its tied output matrix belong to a separate study (`docs/architecture/frozen-text-encoder.md` on PR 3) and were not tested here.

## Reproduce

The scripts need the roots of the branches that hold the data.

```
python results/independent-review-adjudication/recompute_readout.py <PR 4> <positions.turbo.npz> readout.json
python results/independent-review-adjudication/recompute_counts.py <PR 2> <PR 3> <PR 4> counts.json
```

The position file has the SHA-256 `216817706a383894670ca2e0289d844d6fa06cbfc0377d04c9a2690f9296f279`. It is 21.5 MB and not in the repository.
