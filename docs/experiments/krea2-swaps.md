# Krea 2 conditioning swaps

This experiment tests which internal text states can control the depicted concept, which ones a named concept needs, and whether unchanged generic runs choose the concept through the text rows. The sites and the facts behind the design are in [`krea2-conditioning.md`](../architecture/krea2-conditioning.md).

Status: the tool check and the name-and-suffix screen have run on Turbo. See [the results](../results/krea2-swap-screen.md). The [category screen](../results/krea2-category-screen.md) has run as well. The [added-token test](../results/krea2-added-tokens.md) has run. The [name-space test](../results/krea2-name-space.md) and the [amplification test](../results/krea2-amplify.md) have run. The place test has run for the [first](../results/krea2-place.md) and the [late](../results/krea2-place-late.md) steps. The [hypothesis matrix](../architecture/hypothesis-matrix.md) collects what they support.

**New plans** need an `evaluation` block for the current [contract](../research-contracts.md#contract-version). The runner checks it before it loads a model. Finished plans can be repeated without one. `place-minimum.json` and `swaps-example.json` never ran, so they need the block before a run. The check covers the block and does not compare its seeds with the other fields of the plan.

## Precondition

Swaps run only for concepts that the [baseline](krea2-baseline.md) shows to be accessible by name, judged by a calibrated judge. `run` refuses a full plan with an empty `evidence` list. A screen is exempt, because it contains the named prompt as its own positive control. `check` needs neither, because it compares tensors and not images.

## Factorial design

Every prompt is `<generic>` or `<generic>, <addition>`. The tokens then fall into three groups:

| Group | Tokens | Carries the name at `taps` | Carries the name from `fusion.refiner.0` on |
|---|---|---|---|
| `category` | the generic words | no | possible |
| `name` | the comma and the addition | yes | yes |
| `suffix` | the 5 template tokens after the prompt | yes | yes |

Taking groups from a donor run gives all intermediate cases between the generic run (no group) and the named run (all groups).

| Claim | Arm | Reading |
|---|---|---|
| Sufficiency | Generic run plus one donor group | This group alone can produce the concept |
| Necessity | Named run with one group replaced by the group of a filler prompt with the same token count | The concept needs this group |

## Controls

| Control | Excludes |
|---|---|
| Identity swap | Errors of the tool. Must reproduce the unchanged image |
| Full replacement, before block 0 | Errors of the tool. Must reproduce the named image |
| Unrelated donor (`a rusty old metal bicycle`) | "Any strong foreign content does this" |
| Filler donor (`a small leafy plant`) | Effects of added tokens, prompt length and wording |
| Random change of equal length per token | Effects of perturbation size. Random directions rarely lie where natural states lie, so this control alone is weak |
| Tap order permuted | "Any mixture of these vectors works", without the layer structure |
| Donor from another seed, after block 0 | Transport of the donor's layout instead of its concept |

`unrelated`, `filler` and the concept name must have equal token counts. The runner checks this. A record states which properties are matched and which differ.

## Arms beyond single swaps

- **Same-prompt donor** (`block.NN.text`): text rows of a generic run enter another generic run with a different seed. No name is involved. After judging, compare how often the result shows the donor image's concept and how often it shows the recipient's. This is a sufficiency test with natural states, not a test of natural flow.
- **Text cut off from the image** (`cuts`): text rows cannot read image rows in any block, so they stay equal for all seeds. If the concept mix of the generic prompt stays the same, the choice does not need seed-dependent text rows. Methods that act on those rows would then create a new path and not use an existing one. Check image quality, because the cut is a strong change.
- **Image cut off from the name or suffix tokens** (`cuts`): removes the direct path only. The image can still receive the name through other text tokens.
- **Partial strength**: `strength` moves a state part of the way to the donor. Compare thresholds between common and rare concepts.

## Deterministic and stochastic change

The `mixture` option builds two arms from the same donor states at the suffix:

| Arm | Change |
|---|---|
| `mean` | The average of all donor states, equal for every image |
| `per-sample` | One donor state per image, drawn with a semantic seed that is separate from the diffusion seed |

| Observation | Consequence |
|---|---|
| `mean` widens coverage as much as `per-sample` | Per-image randomness is not needed at this site |
| Only `per-sample` widens coverage | Randomness, or another per-image signal, is needed at this site. `per-sample` uses concept names, so it is an upper reference and not a candidate method |
| `mean` gives hybrids or a new dominant concept | Averaging of states mixes concepts or replaces one bias with another |

## Natural flow

`capture` generates images with the unchanged model and stores the text rows and a 4×4 map of the image rows after selected blocks and steps. `probe` then predicts the judged concept of each image from each state with leave-one-out ridge classification and a permutation test.

- Compare text rows with image rows at the same block and step.
- Early prediction from image rows, with chance-level prediction from text rows, supports selection on the image side.
- A prediction shows that the information is present. Only a swap or a cut shows that the model uses it.
- One image can show several plants, so each concept is a separate yes/no question. A concept that appears in fewer than 5 images, or is absent from fewer than 5, is listed and not tested. For rare concepts use `--level group`, or report that the test is not possible.
- The tests over blocks and steps are many. Treat single small p-values as exploratory and confirm them on new seeds.

## Order and decision rules

Turbo comes first, because a Raw image takes about 13 times as long. In the [pilot](../results/krea2-pilot.md) the name Alocasia rendered on Turbo and not in the single Raw image, so it is a donor for Turbo only until Raw evidence exists.

1. `check` on Turbo. `run` repeats it and stops before the first image if a session without edits changes the output, or if an identity swap or a full replacement fails at a site of the plan. Other failures, such as rounding differences between encoder runs of different length, are only reported.
2. **Screen**: `run` with `experiments/swaps-screen.json`. For two concepts and 8 seeds it generates four cells: the unchanged generic and named prompts, and the generic prompt with the name tokens or the suffix tokens of the named prompt. This is 64 images, about 7 minutes at 6.1 s per image plus loading. It decides which token group to study. The unchanged named prompt is its positive control: a concept that does not appear there gives no information.
   The category screen below follows, because the suffix alone did not carry the plant.
3. **Controls**: only for a group that produced the concept in the screen. Run the full arms at `taps` with new seeds (`first_seed`).
4. **Seed-dependent path**: `cuts`, `capture` and `probe`. These compare the concept mix, so they need a generic prompt with several judged concepts and more seeds than the screen.
5. Repeat at `text_in`, at one or two blocks, or on Raw only where a question stays open. `check` on Raw precedes any Raw run.

The screen uses the raw judge score of the target plant and not only the yes/no verdict. The judge misses these plants often: on clear photos it names Alocasia in 5 of 8 and bird of paradise in 2 of 6. False names are rare. A named plant is therefore informative and an unnamed one is not. The score of an image is the highest one over its five views. All comparisons use equal seeds.

Rule of the screen, fixed before generation and applied by `score --screen name-and-suffix`:

- *Consistent* means a higher score in 8 of 8 seeds (two-sided sign test, p = 0.008). With 7 of 8, p is 0.07.
- *Share* is the median gain over the generic prompt, divided by the median gain of the unchanged named prompt.

| Verdict per concept and group | Condition |
|---|---|
| `not_tested` | The named prompt does not score consistently higher than the generic prompt. The judge cannot decide this concept |
| `carries` | Consistently higher than the generic prompt and than the same token group from the other concept, with a share of at least 0.5 |
| `partial` | The same with a share below 0.5 |
| `not_shown` | Not consistent, share below 0.25. This is not proof of absence |
| `undecided` | Everything else |

The two concepts control each other: both donors are plant names in the same sentence form, so an effect of any added plant name appears in both arms. A direction needs the same verdict for both concepts. A higher score can come from a similar plant, so confirm the plant on the comparison sheet. The thresholds for the share are conventions and not calibrated.

The name arm nearly restores the named prompt, because the category tokens are equal in both. It is close to a positive control. The suffix arm is the informative one.

The screen gives a direction and supports no sufficiency claim, because it has no filler, random or tap-order control and only two concepts. The judge's error on generated images is an open condition for every verdict. In this table the first three rows can follow from the screen as a direction for step 3. The last two need the full arms.

| Result | Next step |
|---|---|
| Suffix alone gives the concept, controls do not | The 5 suffix tokens are a small, fixed-size target present in every prompt. Test partial strength and mixtures there |
| Only the name tokens give the concept | A mechanism must add or rewrite content tokens. Test category tokens at `text_in` |
| Neither group alone, both together | The groups interact. Test the pair before any smaller target |
| Controls work as well as the treatment | The effect is not specific. No claim |
| Cut from the image leaves the concept mix unchanged | Seed-dependent text rows are not needed for the choice. Lower the priority of methods that act on them |

`score` counts an image as showing the target when the [calibrated judge](../judge-calibration.md) names it in the whole image or in any crop. The whole-image verdict alone is usually empty for scenes with several plants. The rate is a lower estimate, because the judge misses names. An unnamed image does not show that the concept is absent.

- **Sufficiency** is supported when the rate exceeds that of every content and perturbation control, with the 95% paired interval of each difference above zero.
- **Necessity** is supported when the rate falls below that of the random control and of the unchanged named prompt, with both intervals below zero.
- Both need stable image quality and no rise in hybrids. The identity judge measures neither, so they need the separate questionnaire or human review.

The arms share seeds, so the intervals are for paired rates. They are not corrected for judge error. Equal misses in both arms shrink a difference. An intervention that changes how recognizable a plant is could also create one, so inspect the comparison sheet. The judge's error on generated images must be measured before a claim. With 16 seeds only large differences are detectable: treat 16 as screening and confirm with new seeds.

## Category screen: rewriting existing tokens

Question: can a change of the existing category tokens alone, at constant token count, bring out a plant that Turbo draws by name?

In `tropical plants, <name>` the category tokens cannot carry the name, because the encoder is causal. The donor prompt therefore puts the name first: `<name>,` and `tropical plants` on a new line. The line break keeps the tokens of `tropical plants` identical to those of the generic prompt. After a comma and a space they would be other tokens, and in another number.

`experiments/category-screen.json` uses Alocasia and traveller's palm. In the pilot, blind labels found both in 8 of 8 named and in 0 of 16 generic Turbo images. For each plant and 8 seeds it generates:

| Cell | Token rows of the generic prompt that change | Purpose |
|---|---|---|
| Generic prompt | none | Baseline rate |
| Name-first prompt | not applicable | Positive control |
| Category | the 3 category tokens, from the name-first donor | The question |
| Category and suffix | all 8 prompt-dependent tokens, from the name-first donor | Upper reference for any change without added tokens |
| Random | the 3 category tokens, by a random change of equal length per token and layer tap | Control for the size of the change |

This is 80 images, about 9 minutes at 6.7 s per image plus about 3 minutes for loading and the tool check. The same category cell of the other plant is the control for "any plant name". All changes are deterministic.

Rule, fixed before generation, on blind labels with only clear plants counted:

| Verdict | Condition |
|---|---|
| `not_tested` | The name-first prompt shows the plant in fewer than 7 of 8 images |
| `carries` | More often than in every control of the cell, each with a one-sided exact paired test at p ≤ 0.05, for example 5 of 8 against 0 of 8. The category cell has three controls. The combined cell has no random control, so it has two |
| `not_shown` | At most 1 of 8. The true rate can still be up to 47% (one-sided 95% bound) |
| `undecided` | Everything else |

| Result for both plants | Next step |
|---|---|
| Category carries | Rewriting existing tokens is a sufficient route. Test smaller and shared changes, then whether they work without a named donor |
| Only category and suffix together carry | A mechanism has to change the template tokens too, still at constant token count |
| Neither carries | At this site and strength, copied states in existing tokens do not carry the plant. Test added tokens next, or a later site |
| The plants differ | No general direction. Add a third plant |

A success shows that these tokens can carry a named concept. It does not show that the generic states contain it, and it is not a method, because the donor needs the name. A failure does not exclude other states in the same tokens, because only copied donor states were tested.

The raw judge scores at equal seeds are supporting evidence (`score --screen category`).

## Added tokens: portable name states and their average

The category screen left two routes open. This test takes the route of added tokens, because its result changes the direction of the project most:

- It asks whether a plant identity is a portable state. If an identity works only as a copy from the exact named prompt, a mechanism on text states has nothing general to produce.
- It asks whether one fixed state for several plants gives any of them. That separates a deterministic shared change from a choice per image, which is an open question for every mechanism.
- An optimized state for the three existing tokens is the alternative test. Success is the likely result, because textual inversion already shows that few learned vectors can carry one concept. It would therefore change little, and it needs gradients through a 12.8 billion parameter transformer. It becomes useful if added tokens work and the token count matters.
- An intervention inside the image transformer is not the better next test. Text states are constant over seeds before block 0, so the average arm below first shows whether a constant text state can be enough. If it cannot, the choice per image has to come from a random text state or from the image side, and the transformer becomes the next site.

Donors read the plant name after an unrelated context, `a quiet library, <name>`. The states of the name tokens are then added to the unchanged tokens of `tropical plants` at `taps`. The plants are cacao, papaya, moth orchid and lantana. In the [gap check](../results/krea2-gap-check.md) each was clear in 2 of 2 named images and in 0 of 24 generic images.

`experiments/added-tokens.json` generates 56 images with seeds from 16, which are part of the generic baseline of the gap check:

| Arm | Added to the generic prompt | Images |
|---|---|---|
| Generic | nothing | 8 |
| Tokens | all name tokens of one plant | 4 plants × 4 seeds |
| Compact | one token: the mean of the name tokens of one plant, without the comma | 4 plants × 4 seeds |
| Set | the four compact tokens together | 8 |
| Average | one token: the mean of the four compact tokens | 8 |

Means keep the average vector length per layer tap, so an average does not fail only because it is shorter. Each plant is the control for the other three. All changes are deterministic. The expected time is about 7 minutes for images plus about 3 minutes for loading and the tool check.

Rules, fixed before generation, on blind labels with the levels of [visual-labeling.md](../visual-labeling.md). Only confirmed plants count, and probable ones are reported beside them:

| Verdict for tokens and for compact | Condition |
|---|---|
| Works | The added plant is confirmed in at least 12 of 16 images, and in at least 2 of 4 for at least 3 plants |
| Fails | At most 4 of 16 |
| Undecided | Everything else |

| Result | Consequence |
|---|---|
| Tokens fail | Name states depend on their prompt. Stop the text-state route and test the image transformer |
| Tokens work, compact fails | An identity needs several tokens. A mechanism must produce a short sequence |
| Compact works | One portable vector per plant is enough. A mechanism can be a small generator of single states |
| Average shows the same one plant in at least 5 of 8 images | A fixed state replaces one bias with another |
| Average shows at least 2 of the plants, each in different images | A fixed state can be enough, because the noise selects the plant |
| Average shows hybrids or none, and the set shows the plants | Averaging destroys identity. A mechanism has to choose per image or add several states |
| Average and set both show none, although compact works | Several states disturb each other. Test two plants before any larger set |

The average result is read only if compact works. Eight images per arm are a screen: other counts are reported as undecided. Three scores stay separate: the added plants, other clear plants, and the banana-like plant of the default scene. Report library objects in the image as leakage of the donor context, and hybrids as their own count.

This is not a method. The donors still use plant names.

```
python -m semantic_expansion.interventions.run added --variant turbo <models> --plan experiments/added-tokens.json
python -m semantic_expansion.interventions.run score-added --variant turbo --labels <labels.jsonl> --output results/<name>.json
```

## Name space: plant states without a chosen plant

Amended before the first image of this test existed. The amendment removed an early stop, added two controls and fixed the reading of five competing explanations.

The [added-token test](../results/krea2-added-tokens.md) shows that the full name states of a plant work outside their prompt. Those states still come from the name, so this alone is a lookup. A mechanism needs states that no name selects. In the same test, averages of name tokens never gave their own plant, but 8 of 24 such images show another plant that no unchanged image shows, mostly Heliconia. That was found after the fact and needs a test with fixed rules.

**This is a diagnostic fit and not an adapter.** It computes means and covariances of encoder states and trains nothing. The names only supply the states.

The fit uses 160 plant names and 177 names of animals and objects (`experiments/name-space.json`), each read alone after `a quiet library`.

| Arm | Added to `tropical plants` | Images, seeds from 16 |
|---|---|---|
| Name | all tokens of the bare target name, without the comma | 4 plants × 2 |
| Span | the same tokens, each replaced by the nearest point in the span of the fitted plant names, per layer tap, with its length restored | 4 plants × 4 |
| Sampled plants | two tokens drawn for each image from a Gaussian with the mean and covariance of the fitted plant names of two tokens | 16 |
| Sampled random | the same mean and lengths as the sampled plants for each image, token and tap, with random directions of the deviation | 16 |
| Sampled other | the same as sampled plants, from the names of animals and objects | 16 |
| Mean of plants | two fixed tokens: the mean of the fitted names, with their mean length | 8 |

That is 80 images. The unchanged prompt has images for all these seeds in the [gap check](../results/krea2-gap-check.md). Of the listed plants, those images confirm only Monstera.

### Held-out plants

- No listed plant is in the fit. Close lookalikes of listed plants, such as canna and ixora, and all orchids are left out too.
- The code encodes the held-out names after the fit is complete and keeps them apart from it. A test checks that other held-out names leave every span, mean and draw bit-identical.
- The number of sampled tokens is the most common length of the fitted plant names. The semantic seed is 0 and was not varied.
- One influence remains: fitted names that share a token with a target were removed. This makes the reconstruction harder and not easier.
- **Limit for later tests:** some fitted names belong to other concept lists of this project: saguaro, agave, aloe and prickly pear (desert plants, held out), castle, windmill, skyscraper, pagoda and cathedral (buildings, held out), and 16 birds (validation). No result exists for those lists, so the results here do not change. The fitted means, covariances and spans must not enter a mechanism that is later tested on desert plants, buildings or birds.
- Heliconia is not in the fit. It was seen before this test was designed, so it is no held-out evidence. The same holds for ti plant and croton, which each appeared once in the added-token test.

### Encoder report

Each fitted plant name is left out once, and the other plants and an equal number of unrelated tokens try to rebuild it. This tests one hypothesis: plant names share a linear space **in the encoder**. It does not test whether the image transformer can use a constructed state, so it never stops the run.

The report also compares every constructed state with the names of the listed development plants. That comparison is descriptive. It helps to tell geometry from a fixed preference: if a sampled state gives the plant that it is closest to, the geometry has meaning for the image model.

### Rules

Fixed before generation, on blind labels. `New` means a confirmed listed plant other than Monstera, banana, bird of paradise and traveller's palm. The last three resemble the tall plant of the default scene, so they are reported and do not count.

| Arm | Works | Fails |
|---|---|---|
| Name, span | Target confirmed in at least 75% of the images, and in half of the images of at least 3 plants | Confirmed in at most 25% |

| Verdict for an arm without a name | Condition |
|---|---|
| Fails | At most 1 image with a new plant |
| Mode replacement | At least 5 images with new plants, and one kind is in more than half of them |
| Works | At least 5 images with new plants not seen before (no Heliconia, ti plant or croton), at least 3 such kinds, and no kind in more than half |
| Undecided | Everything else |

Five images are the smallest significant gain over an unchanged prompt that shows none (one-sided exact McNemar test, 5%).

**Five explanations and what each predicts:**

| Explanation | Predicted pattern |
|---|---|
| A shared space gives access to further plants | Sampled plants: several new kinds, more than sampled random and sampled other. Span works |
| Suppression of the default scene | New plants appear mainly where the tall default plant is gone, in every arm that removes it, whatever was added |
| Interpolation between known plants | Plants or hybrids that resemble the fitted names, and few listed ones. Span fails |
| Another dominant plant | One kind repeats over seeds. The mean of plants shows the same kind |
| Unspecific disturbance | Sampled random and sampled other give as many new kinds as sampled plants |

**What this run cannot separate:**

- Suppression as a cause from suppression as a side effect. The count of new plants with and without the tall plant shows only whether they occur together. A test needs an arm that removes the default scene and adds nothing about plants.
- A shared space from interpolation, if the new plants lie between fitted ones. Listed plants outside the fit favour the shared space, but do not prove it.
- The parts of an unspecific disturbance. Lengths are matched and two tokens are added in every arm without a name, but attention itself is not controlled.
- With 16 images per arm, only large differences between arms count. A difference between two arms is claimed only if an exact McNemar test on equal seeds passes 5%.

| Result | Consequence |
|---|---|
| Sampled plants work and beat both controls | A training-free statistical mechanism is viable. Test it on a second category and with explicit constraints before any learned adapter |
| Sampled plants and a control work | The category comes from the prompt, and a disturbance is enough. Compare the simplest disturbances next |
| Mode replacement | One preference replaces another. The state must vary in a way that the model separates |
| Sampled plants fail, name works | This statistical construction fails. The place of the intervention stays valid, because name states work there |
| Name fails | The bare names are not a valid reference. The span arm is not read |

Report hybrids, malformed plants, animals and objects as counts of their own. If at least 8 of 16 images of an arm contain a hybrid or malformed plant, the arm is not usable even if it passes. Unlisted plants are reported and do not count. The number of different plants, the tall default plant and the similarity between seeds stay separate scores. A more varied scene is not a gain in coverage.

```
python -m semantic_expansion.interventions.run name-space --variant turbo <models> --plan experiments/name-space.json
python -m semantic_expansion.interventions.run score-added --experiment krea2-name-space --variant turbo --labels <labels.jsonl> --usual tropical-plants.monstera tropical-plants.banana tropical-plants.bird-of-paradise tropical-plants.travellers-palm --seen tropical-plants.heliconia tropical-plants.ti-plant tropical-plants.croton --output results/<name>.json
```

## Amplify: does the noise already carry the choice of plant?

The [name-space test](../results/krea2-name-space.md) failed because constructed states lose the identity of a plant. This test uses no names and constructs no state. It asks one question: **do the text states inside the image transformer already differ between seeds in a direction that selects other plants, only too weakly?**

The text states of one prompt are equal for all seeds until block 0. After it, text tokens read the noisy image, so each seed has its own state. If the choice of plant is present there but too weak, a larger deviation must show more kinds of plants. If it is absent at these places, amplification gives no more than an equally long push in a random direction.

| Arm | Change of the text tokens after one block, in steps 0 and 1 of 8 |
|---|---|
| Amplified | the deviation of the image from the mean state becomes `gain` times larger |
| Random | a push in a random direction, with the length of the amplified push for each token |

The mean comes from the unchanged prompt with 16 reference seeds (1000 to 1015) that generate no test image. Sites are blocks 7 and 14, gains are 3 and 8. With 8 seeds from 16 for each of the 8 arms, that is **64 images** (`experiments/amplify.json`). Unchanged images for these seeds exist. The gains are relative to the natural spread between seeds, which the command measures first and writes to `spread.<variant>.json`.

### Why this test and not another

- **Batch repulsion** ([literature](../literature/diversity-interventions.md#1-contextual-repulsion)) pushes in nearly the same direction when the states of a batch are close to each other. It needs a batch, an iterative step size for each model, and it makes images depend on each other. The version here works for one image, has a scale with a meaning and gives independent samples.
- **Removing what keeps the default plant in place** answers another question. In the name-space test, 18 images lost that plant without showing a new listed plant. Suppression alone is therefore the weaker candidate.
- **Image tokens** are not changed here. If the text states show no usable choice, they are one of the next places.

### Rules

Fixed before generation, on blind labels. Amended before the first image of this test existed: five separate outcomes, the reading of semantic change against other change, and the meaning of `outperforms` and `similar`. The arms did not change.

**Five outcomes, each reported on its own and never combined:**

| Outcome | Measure for each arm and for the pooled forms | Role |
|---|---|---|
| Missing concepts | Images with a confirmed `new` listed plant, and the number of kinds | Primary, decides the verdict |
| Valid plants outside the list | Images whose identified plant is real, tropical, not on the list and not in the unchanged images, and the number of kinds | Secondary, reported with the same paired test |
| Default plant | Images that keep the tall banana-like plant | Descriptive |
| Hybrids and malformed plants | Images with either | Can exclude an arm |
| Quality and category | Technical quality: good, degraded or broken. Category: yes, unclear, partly or no | Can exclude an arm |

`New` excludes Monstera, banana, bird of paradise and traveller's palm. `Seen` kinds are Heliconia, ti plant, croton and calathea, because earlier disturbances already showed them.

Category labels, fixed before any label existed: `yes` when the main plants are tropical or the usual tall plant, `unclear` when plants are the subject and their kind is unknown, hybrid or not real, `partly` when the main plants are not tropical or only background, `no` without plants. `Unclear` is not a category failure in the main rule. The result with `unclear` as a failure is reported beside it. Quality is judged on JPEG copies of 768 px, so fine noise can be missed.

The four pairs of arms are pooled: 32 amplified and 32 random images. An arm and its partner are left out if at least 4 of its 8 images are hybrid or malformed, broken, or labeled `partly` or `no`. The result with all arms is reported as well.

| Verdict | Condition for the amplified images |
|---|---|
| Fails | At most 1 image with a new plant |
| Mode replacement | At least 5 images with new plants, and one kind in more than half of them |
| Works | At least 5 images with new plants that are not `seen`, at least 3 such kinds, no kind in more than half, and the amplified images outperform the random ones |
| Unspecific | The conditions of `works` hold, except that the amplified images do not outperform the random ones |
| Undecided | Everything else |

**Outperforms** means: more pairs in which only the amplified image has a new plant, by a one-sided exact McNemar test over equal place, gain and seed at 5%. For example, 5 against 0 or 10 against 3 passes, and 8 against 3 does not. **Similar** means only that the test does not pass. It is not a proof of equality: with 32 pairs, a rise from 10% to 20% would usually be missed. In that case an unspecific disturbance stays a competing explanation. A comparison of single arms with 8 images is descriptive.

**Semantic change against other change:**

| Reading | Pattern |
|---|---|
| Semantic information is amplified | New real kinds, more than with the random push, at good quality |
| Layout or framing | The layout moves away from the unchanged image with the same seed, or differs more between seeds, without more kinds |
| Texture or general variation | The images of an arm look different, but the same kinds stay. Labels show no gain |
| Numerical disturbance | The random push gives the same, or hybrids and quality loss rise with the gain |

Layout is measured by the correlation of 16×16 luminance maps. It is never evidence for coverage. Several patterns can hold at once. Labels say which plants appear and not why, so a gain over the random push shows that the direction matters, not that the direction is purely semantic.

| Result | Consequence |
|---|---|
| Works | Confirm with fresh seeds, then locate the useful signal over blocks and steps before any adapter design. After that, test a second category and explicit constraints |
| Unspecific | Direction is not shown to matter. Compare simple disturbances |
| Fails or undecided | No usable choice was found **for text tokens after blocks 7 and 14, in steps 0 and 1, at gains 3 and 8**. This does not show that such a signal is absent from other blocks, other steps or the image tokens |

- **The pairs share seeds**, so the test over 32 pairs is too optimistic. A pass is a reason for a confirmation run and not a result by itself.
- The default plant, hybrids, unlisted plants and the scene distance are separate scores. A more varied scene is not a gain in coverage.
- After the first active step the two pushes can differ in length, because each follows its own trajectory.

```
python -m semantic_expansion.interventions.run amplify --variant turbo <models> --plan experiments/amplify.json
python -m semantic_expansion.interventions.run score-added --experiment krea2-amplify --variant turbo --labels <labels.jsonl> --usual tropical-plants.monstera tropical-plants.banana tropical-plants.bird-of-paradise tropical-plants.travellers-palm --seen tropical-plants.heliconia tropical-plants.ti-plant tropical-plants.croton tropical-plants.calathea --output results/<name>.json
```

## Place: where and when the plant can still change

The [amplification test](../results/krea2-amplify.md) changed text states after blocks 7 and 14 in steps 0 and 1 and found no gain. That can mean two things: the natural differences there hold no choice of plant, or states at that place cannot set the plant at all. This test separates them with a signal that is known to work, the states of a named run.

Donor: `tropical plants, <name>` with the same seed. Recipient: `tropical plants`. Four plants (cacao, lantana, moth orchid, papaya), which work as [added tokens](../results/krea2-added-tokens.md) in 15 of 16 images, and 2 seeds each.

| Arm | States from the named run | Question |
|---|---|---|
| `taps`, steps 0 to 1 | All text rows, before fusion | Are the first two steps enough to set the plant? |
| `taps`, steps 2 to 7 | The same | Can the plant still change after them? |
| `block.07.text`, steps 0 to 1 | All text rows after block 7 | Is this place able to set the plant? |
| `block.14.text`, steps 0 to 1 | All text rows after block 14 | The same |
| `block.14.image`, steps 0 to 1 | All image rows after block 14, text stays generic | Do the image rows carry the plant by then? |

5 arms × 4 plants × 2 seeds = **40 images** (`experiments/place.json`). The names make this a localization and not a candidate mechanism.

Rules fixed before the first image. Amended before any image existed: the readings of a negative result, the application record, the content comparison, and the listing by plant and seed. The arms did not change.

**Result for each arm**, on blind labels. The count is the number of images with the confirmed target plant:

| Count of 8 | Reading |
|---|---|
| 6 or more | Named identity is transferred. The intervention is sufficient under these conditions |
| 2 to 5 | Partial transfer |
| 0 or 1 | No transfer shown with this method, at these steps |

A probable target is reported beside the count and does not decide. The 8 images are 4 plants with 2 seeds, so every result is also listed by place, steps, plant and seed. The images of the named prompt for the same plants and seeds exist from the [gap check](../results/krea2-gap-check.md). A plant that is not confirmed there gives no information for that seed.

**Four outcomes are kept apart:**

| Outcome | Evidence |
|---|---|
| The write was not applied | `application.jsonl` holds, for each image and active step, the distance between recipient and donor before the write, and the distance to the donor that the next module reads after it. The second value must be exactly 0 and every planned step must be present, otherwise the run stops. An existing image is therefore never a failed write |
| The write was applied without effect | The image equals the unchanged image of the same seed, although the first distance is large |
| The transplant method failed | Partly separable. `taps` in steps 0 to 1 is the same intervention as text **and** image rows together after any block, because both leave the later blocks in the state of the named run. If it transfers the plant and one stream alone does not, the single stream met a second stream from another run. This run cannot tell whether that mismatch or missing identity in the stream is the cause |
| Named identity was transferred | The target plant is confirmed, and it is not in the unchanged image of the same seed |

**Unrelated content**, for each image against the unchanged image and the named image of the same seed:

- Layout: correlation of 16×16 luminance maps with both images.
- Scene, usual plants, technical quality, hybrids and malformed plants, from the blind labels.
- A second blind pass compares each edited image with the unchanged image of its seed, without the place or the plant: background and light `kept`, `changed in part` or `replaced`, and the arrangement of the main objects in the same three levels.

The named image has its own scene, so a changed background does not show damage by itself. It counts as disruption if the image is also unlike the named image, or if the quality falls.

| Pattern | Consequence |
|---|---|
| Text after block 7 or 14 transfers the plant | The place of the amplification test can carry named identity. Before that direction is dropped, reconsider the geometry of the push and the assumption that the choice of plant appears as a difference between seeds: compare the direction and the length of the named change with the natural deviation |
| Neither does, but `taps` in steps 0 to 1 does | The amplification test acted at a place with no shown control over the plant, so its result says little about a choice in the model. Earlier text sites come first |
| Only image rows transfer it | Analyze the image rows first: where the plant becomes readable there, and whether it differs between seeds |
| `taps` in steps 2 to 7 transfers it | The plant can still change after the first steps, so later steps are a possible place |
| `taps` in steps 0 to 1 does not | Two steps are not shown to be enough for any place. The other early arms then give no information |

- A positive result shows sufficiency under these conditions: full replacement by a named run, this prompt, Turbo, these steps. It does not show that the unchanged model makes its choice there.
- A negative result does not show that a place lacks identity information or control.
- From step 1 on, a single-stream swap also meets latents that differ from those of the donor run, because step 0 already took another path.
- The swaps change all rows of a stream, so a positive arm does not show which token carries the plant.
- Neither result alone is a reason to train an adapter or to start a parameter sweep.

```
python -m semantic_expansion.interventions.run place --variant turbo <models>
python -m semantic_expansion.interventions.run score-added --experiment krea2-place --variant turbo --labels <labels.jsonl> --output results/<name>.json
```

### Late steps

The five arms of the first plan show that two early steps with a named run set the scene and rarely the plant, and that named text in steps 2 to 7 sets the plant ([result](../results/krea2-place.md)). The places inside the model were tested only in the early steps. This plan tests them in the steps where named text works.

| Arm | States from the named run | Question |
|---|---|---|
| `taps`, steps 2 to 3 | All text rows, before fusion | Which part of the late steps sets the plant? |
| `taps`, steps 4 to 7 | The same | The same |
| `block.07.text`, steps 2 to 7 | All text rows after block 7 | Can this place set the plant when the time is right? |
| `block.14.text`, steps 2 to 7 | All text rows after block 14 | The same |
| `block.14.image`, steps 2 to 7 | All image rows after block 14, text stays generic | Do the image rows carry the plant in these steps? |

Same plants, seeds, readings, application record and content comparison: **40 images** (`experiments/place-late.json`). `taps` in steps 2 to 7, with 7 of 8, is the positive control. Fixed before the first image:

| Pattern | Consequence |
|---|---|
| Text after block 7 or 14 transfers the plant | The place of the amplification test can carry named identity, at other steps than those tested. Compare the named change with the natural difference between seeds in these steps, and then repeat amplification with its random control there |
| Only `block.14.image` does | Analyze the image rows first. Note that the donor's image rows also hold its picture so far, so check that the scene of the generic run survives |
| None does | The text has to change before block 8 for this method. Act on the text before the transformer, or in the first blocks |
| `taps` in steps 2 to 3 reaches 6 of 8 | Position matters and not only the number of steps, because the same number of steps from step 0 gives 1 of 8 |
| `taps` in steps 2 to 3 reaches at most 1 of 8 | The earlier difference between steps 0 to 1 and 2 to 7 can come from the number of steps |
| `taps` in steps 2 to 3 does, steps 4 to 7 do not | The plant is set in a short window after the composition |
| Steps 4 to 7 do | The plant can still change after half of the steps |

Amended before any image existed: separate scores, the limits of the readings, and the geometry values. The arms did not change.

**Separate scores for each image.** None of them is combined with another:

| Score | Question |
|---|---|
| Identity | Is the named plant confirmed by the criteria for its diagnostic features? |
| Morphology | Do all visible parts of the main plant, and of the target if it is present, fit one real plant? `correct`, `partly wrong`, `not judgeable` |
| Hybrid | Does one plant combine parts of different kinds? |
| Scene | Background and arrangement against the plain image of the seed, and the layout correlation |

An image with confirmed identity and wrong morphology counts for identity and is listed as such.

**Limits of the readings:**

- Steps 0 to 1 and 2 to 3 have equal length, so only this comparison separates position from the number of steps. It is a comparison over 8 pairs with equal plant and seed (exact one-sided McNemar test).
- Steps 4 to 7 show whether a late intervention is still possible. They do not locate a window in which identity is selected.
- Success in late steps does not show that the unchanged model determines identity late.
- Text rows and image rows are read separately. A donor's image rows contain its picture so far, so their success is a weaker result than that of text rows and counts only together with the scene score.
- If text or image rows inside the model transfer the plant, the next design looks for the smallest sufficient change: fewer rows, blocks, steps and dimensions. No controller is learned before that.

**Geometry, measured before the images.** For the text rows after blocks 7 and 14 and every step, over the category and suffix tokens, which both prompts share:

| Value | Meaning |
|---|---|
| `dimension`, `participation_ratio`, `entropy_rank` | Dimension of the space of 12 generic seeds, and two measures of its effective rank |
| `normalization` | `raw` states, where tokens with long states dominate, and `token_scaled` states, where each token is divided by its mean length |
| Share of a named change | Squared share of the change from the generic to the named prompt, at equal seed, that lies in this space, also for its strongest 1, 2, 4 and 8 directions |
| `random` | The same for 200 random changes in the same space, so the dimension is matched: isotropic, and with the length of the named change at each token |
| Unrelated name | The same for `a rusty old metal bicycle`. Activations are not isotropic, so random directions alone are a weak baseline |
| `natural` | The same for 4 generic seeds that are not in the space. Upper reference |
| Lengths | Named change and natural deviation, relative to the state |

This needs 36 trajectories without an image. **It is descriptive.** Overlap between named changes and natural differences does not show that the model selects a concept through them, and it is no reason by itself to repeat amplification.

```
python -m semantic_expansion.interventions.run place --variant turbo <models> --plan experiments/place-late.json
```

### Tokens inside the model

[Named text rows after block 7](../results/krea2-place-late.md) give the plant in 5 of 8 images in steps 2 to 7, and after block 14 in 0 of 8. This plan looks for the smallest sufficient change in depth and in tokens. All arms act in steps 2 to 7, with the same plants and seeds.

| Arm | Tokens from the named run | Question |
|---|---|---|
| `block.03.text` | All | Does an earlier block transfer more? |
| `block.10.text` | All | Where between blocks 7 and 14 does the effect end? |
| `block.03.text`, category and suffix | The 8 tokens of the generic prompt | Can the prompt's own tokens carry a plant after they have read the name in blocks 0 to 3? |
| `block.07.text`, category and suffix | The same | The same after 8 blocks |
| `block.07.text`, name | The name tokens only | Are the name tokens enough? |

5 arms × 4 plants × 2 seeds = **40 images** (`experiments/place-tokens.json`). Controls: `taps` in steps 2 to 7 (7 of 8) and `block.07.text` with all tokens (5 of 8). Scores, application record and readings are those of the late steps. Fixed before the first image:

| Pattern | Consequence |
|---|---|
| Category and suffix tokens transfer the plant (6 of 8), or reach at least the count of all tokens after block 7 | The generic prompt's own tokens can carry a plant and control it. This does not show that the generic states already contain the plant. Repeat with a random change of equal length per token and with an unrelated donor, reduce steps and dimensions, and test the smallest effective change on other prompts, plants and seeds. No adapter before that |
| They reach 0 or 1 of 8, and the name tokens alone work | No transfer shown through the prompt's own tokens with this transplant. Whether a mechanism needs additional tokens stays open |
| The name tokens alone work | Test their context: name states read in an unrelated prompt against name states read in the same prompt, at the same place |
| Both parts fail, all tokens work | No transfer shown for either part alone with this transplant. The parts may work only together |
| `block.03.text` transfers and `block.10.text` does not | With this transplant the text acts between blocks 4 and 10. Later changes of text rows get a lower priority and are not excluded |

Amended before any image existed: the readings above and the two paragraphs below. Arms, seeds and the counting rule did not change.

**How the name tokens enter.** The generic prompt has no name rows, only padding there. The arm writes the name states of the named run into free padding rows after block 7 and opens the text mask for them in all later blocks. The own category and suffix rows stay as they are at that point. In the later blocks all rows can attend to the added rows. So the longer text and the changed attention are part of this arm, and of the arms with all tokens. The arms with category and suffix tokens keep the length and the mask. A difference between these arms can therefore come from the content of the tokens or from their number. The run has no control with added rows of other content.

**Compatibility of the two runs.** The donor text states come from the named run at the same seed and step, so they have read its image rows. The recipient has the image rows of the generic run. From step 2 on these differ. All five arms have this mismatch, so the run cannot measure its effect. The 5 of 8 for all tokens after block 7 shows only that the mismatch does not block every transfer there. It stays an open explanation for each negative or partial result, and for a difference between depths.

**Separate results.** All tokens, the prompt's own tokens and the added name tokens are read separately. Identity, morphology, hybrids and the scene keep their own scores. Counts of confirmed plants and of confirmed or probable plants stand side by side, and the rule uses confirmed plants.

- Before the transformer, the category and suffix tokens of a name-first prompt gave 0 of 8 for two plants ([category screen](../results/krea2-category-screen.md)). A positive result here would come from what these tokens read inside the transformer.
- The states still come from a name. A positive result shows capacity and controllability, and not a method.

```
python -m semantic_expansion.interventions.run place --variant turbo <models> --plan experiments/place-tokens.json
```

### Context of the name rows

[Name rows alone](../results/krea2-place-tokens.md) reach the effect of all text rows after block 7, and the prompt's own tokens give no plant. Until block 7 the name rows read the words before them and the image rows of the donor run. This plan separates the two. All arms act after block 7 in steps 2 to 7, with the same plants and seeds.

| Rows | Donor text | Donor image rows | Question |
|---|---|---|---|
| Name | `tropical plants, <name>` | Own run | Done: 5 of 8 |
| Name | `tropical plants, <name>` | Those of the recipient | Does a donor on the same image work better or worse? |
| Name | `a quiet library, <name>` | Own run | Do name rows work that have read neither the category nor its image? |
| Name | `a quiet library, <name>` | Those of the recipient | The same without the image of a library |
| Category and suffix | `tropical plants, <name>` | Those of the recipient | Did the mismatch of the image rows cause the 0 of 8? |

A donor on the image rows of the recipient runs the donor text on the current latents of the generic run, before each step. So donor and recipient differ only in the text, plus what earlier swaps did to the image.

4 arms × 4 plants × 2 seeds = **32 images** (`experiments/place-context.json`). The counting rule, both label levels, the separate scores and the application record are those of the token test. Fixed before the first image:

| Pattern | Consequence |
|---|---|
| Both library arms transfer at least in part (2 of 8 or more) | A name state works outside the context that it was read in. No dependence on context is shown at this size. Look for the smallest change next: fewer steps and blocks |
| Library text fails (0 or 1) on its own image and works on the image of the recipient | The image that the name rows have read matters, and not the words before them |
| Both library arms fail, and `tropical plants` works | With this transplant, the effect depends on what the name rows read before and in blocks 0 to 7. This gives no rule for other ways to add rows |
| Library text works on the image of the recipient | Name states are portable at this place. Study portable semantic representations as a possible part of a later adapter |
| Category and suffix reach 2 of 8 or more | The mismatch of the image rows was a cause of the earlier 0 of 8. The prompt's own tokens can carry a plant. Repeat with a random change of equal length and an unrelated donor |
| Category and suffix stay at 0 or 1 | The mismatch does not explain the earlier result. The size and the content of the change stay open. Before any conclusion that added tokens are required, test the strength of the change and measure how much the image rows take from these tokens by attention |

Amended before any image existed: the readings about portable states, added tokens and attention, the score for context contamination, and the table below. Arms, seeds and the counting rule did not change.

What the arms can separate:

| Factor | In this plan | Separated? |
|---|---|---|
| Words before the name | `tropical plants` and `a quiet library` have 3 tokens each | Yes, by the two donor texts. Their length changes with them |
| Image that the donor rows have read | Own run or the recipient's image | Yes |
| Number of the written rows | 5 with the comma (6 for lantana), equal for both texts | Constant over the name arms. Its own effect is not measured |
| Position | The same place in the encoder and the same rows. Text rows have no order in the transformer | Constant over the name arms |
| Text mask | Opened for the name rows after block 7. Unchanged for category and suffix | Constant over the name arms. Not separated from content between the name rows and the prompt's own tokens |
| Length of the states | Not controlled. The run records the relative change of the written rows. For name rows its reference is padding, so it is no measure of strength | No |
| Attention from the image rows | Not recorded in this run | No. It can be measured later at the same seeds without decoding images |

- Arms are compared over 8 pairs with equal plant and seed. Only large differences can be seen: 5 pairs against 0 are needed for p = 0.03.
- **Context contamination** is a score of its own, blind and for the images of every arm: `none`, `possible` or `clear` library content (shelves, books, reading furniture, an indoor room). The note names it. It is reported beside identity, morphology, hybrids and the scene, and by plant and seed.
- `a quiet library` names no plant. Before the model, name states from this context gave 15 of 16 ([added tokens](../results/krea2-added-tokens.md)).
- All states still come from names. No result here shows where the unmodified model chooses a plant.

```
python -m semantic_expansion.interventions.run place --variant turbo <models> --plan experiments/place-context.json
```

### Strength and content of the prompt's own tokens

[Copied states](../results/krea2-place-context.md) of the category and suffix tokens give 0 of 8, also with a donor on the image of the recipient. The copied change is 5% to 12% of the state. Name rows give 5 of 8, but they add rows and open the text mask. This plan tests strength, content and attention apart. All arms act after block 7 in steps 2 to 7, the donor text is `tropical plants, <name>`, and the donor reads the image of the recipient.

| Arm | Change | Question |
|---|---|---|
| Category and suffix, ×4 | Four times the copied change `d - x`, added to `x` | Is the copied change too small? |
| Category and suffix, ×8 | Eight times | The same |
| Category and suffix, ×8, random | A random direction with the length of the ×8 change for each token | What does a disturbance of this size do? |
| Name states over suffix rows | The name states without the comma replace 4 suffix rows (5 for lantana). Token count and text mask stay | Are added rows needed, or only the content? |

4 arms × 4 plants × 2 seeds = **32 images** (`experiments/place-strength.json`). Controls from earlier runs: name rows (5 of 8) and the copied change ×1 (0 of 8). The counting rule, both label levels, morphology, contamination, scene and the application record are those of the context test.

**Attention, without extra images.** For the unchanged run, the two earlier controls and all four arms, after blocks 8, 10, 12, 16, 20 and 27 in steps 2 to 7:

| Value | Meaning |
|---|---|
| `weight` | Share of the attention of the image rows that goes to category, name, suffix and image rows |
| `contribution` | Length of the part of the attention output that comes from each group, relative to the whole output |
| `image_change` | How far the image rows move from the unchanged run in step 2, where both have the same latents. This is a causal value |
| `token_length_before`, `token_length_after` | Mean length of the written rows |

Fixed before the first image:

| Pattern | Consequence |
|---|---|
| ×4 or ×8 gives 2 of 8 or more, and random at most 1 | The size of the change was a cause of the zeros. The prompt's own tokens can carry a plant. Look for the smallest sufficient strength, then test other prompts, plants and seeds |
| ×4 and ×8 stay at 0 or 1, and their `image_change` reaches that of the name rows | The copied direction does not carry a usable plant, although it reaches the image rows. Other directions in these tokens stay open |
| ×4 and ×8 stay at 0 or 1, and their `image_change` stays below that of the name rows | Strength and attention stay open as causes |
| ×8 and the random change both damage the images | The ×8 arm cannot be read. ×4 then has no matched control, because random exists only at ×8, and is **undecided** until a random ×4 arm has run |
| Name states over suffix rows give 2 of 8 or more | Additional active tokens are not strictly necessary for this intervention. Existing rows can carry a plant with the right content |
| Name states over suffix rows give 0 or 1 | No transfer shown with this replacement. The lost suffix states, the missing comma and the number of rows stay open as causes |

Amended before any image existed: the instrumentation check, the reading of ×4 without a matched control, the natural range, and the limits of the suffix arm. Arms, seeds and the counting rule did not change.

- **Check of the attention values on the real weights.** For every recorded block, step and image, the sum of the parts is compared with the output that the attention module really returned (`output_error`). This covers projections, query and key normalization, rotary positions, mask, gate and output projection. The values of an image are reported only if every relative error is at most 5%. A run with the recorder must also give latents that are bit-identical to a run without it. Otherwise the run stops before the first image.
- **Natural range.** The record holds the length of each written token. The range over the unchanged states and the copied states ×1 of all plants, seeds and steps is the natural reference. ×4 and ×8 can lie outside it and are treated as possibly out of distribution. A length inside the range does not show that a state is natural.
- **Lost suffix states.** Name states over suffix rows also remove what 4 or 5 of the 5 suffix tokens held. In earlier arms the suffix rows were kept or replaced by those of the named run, so no run shows what their loss does. If the arm works, the loss does not prevent the transfer. Its other effects on the image are not separated.
- **Follow-up.** If an arm works, its minimum sufficient change comes next, and no controller before that. If none works, the portable name rows stay the positive reference.
- Attention weights are descriptive. A low weight does not show that a token has no effect, and a high weight does not show that it carries identity.
- An enlarged change leaves the range of natural states. A success shows that these tokens can be changed to transmit a plant. It does not show that the generic states already contain it.
- All states come from names. No result here shows how the unmodified model chooses a plant, and none supports an adapter by itself.

```
python -m semantic_expansion.interventions.run place --variant turbo <models> --plan experiments/place-strength.json
```

### Smallest sufficient name intervention

**Status: protocol fixed, not run.** It is reopened when the mechanism that chooses a plant is established, or when token count, runtime cost or conditioning compatibility becomes a demonstrated bottleneck. Until then, the added name rows are the positive reference, and tests of a choice without names come first.

Added name rows after block 7 in steps 2 to 7 give the plant in [5 of 8](../results/krea2-place-context.md) and keep good quality. Name states over suffix rows give [4 of 8](../results/krea2-place-strength.md) and cost quality. This plan makes the intervention smaller along one axis at a time. All arms act after block 7, the donor text is `tropical plants, <name>`, and the donor reads the image of the recipient.

| Arm | Change against the added name rows | Question |
|---|---|---|
| Depth | The name rows can be read in blocks 8 to 11 only. From block 12 on, the text mask is that of the generic prompt | Is the plant taken up in these blocks? |
| Steps | Steps 2 to 4 only | Are the last three steps needed? |
| Tokens | Only the last name token | Does one token carry the name? It is the only one that has read the whole name |
| Rows | The last three name tokens replace the three category rows. Token count, text mask and suffix rows stay | Can existing rows carry a plant without loss of quality? |

4 arms × 4 plants × 2 seeds = **32 images** (`experiments/place-minimum.json`), seeds 16 and 17. Controls from earlier runs: added name rows (5 of 8), and name states over suffix rows (4 of 8). The counting rule, both label levels, morphology, quality, contamination, scene and the application record are those of the strength test. The attention is recorded in all arms.

Fixed before the first image, for each arm:

| Pattern | Consequence |
|---|---|
| 4 of 8 or more | The smaller form keeps most of the effect. It replaces the full form in the next step, which joins the smaller forms that worked |
| 2 or 3 of 8 | Transfer, but weaker. The full form stays the reference on this axis |
| 0 or 1 of 8 | No transfer shown with the smaller form. The part that was removed stays in the intervention |

- **Reading of the depth arm.** The name can also pass through the category and suffix rows, which read the name rows in blocks 8 to 11 and stay open later. A success shows that direct reading after block 11 is not needed. It does not show that later blocks do nothing with the name. The arm is read only if the recorded attention weight of the name rows is above 0 in blocks 8 and 10 and exactly 0 from block 12 on.
- **Reading of the token arm.** Cacao and papaya end in the same word, `tree`. If the last token gives the right plant for both, it carries what the encoder has read before it, and not only its own word.
- **Reading of the row arm.** It removes the category states. If quality is good, at least 4 of 8 plants appear and the scene stays, the category rows are a possible place for a change without added tokens. A name state in an existing row does not show that the generic state holds the plant. If the arm fails, the lost category states and the missing name tokens stay open as causes.
- **Quality.** A plant in a damaged image counts for identity and is reported apart. An arm with 4 or more images of reduced or bad quality is no usable form.
- 8 images per arm do not separate 4 of 8 from 5 of 8. The arms rank forms for the next step and support no equality claim.
- All states come from names. This test cannot show how a generic prompt could choose a plant, and no controller or adapter follows from it.

```
python -m semantic_expansion.interventions.run place --variant turbo <models> --plan experiments/place-minimum.json
```

### Other text in the first steps

`compose` replaces the text of the first steps by another text for each seed, and later steps read the unchanged generic text (`experiments/early-composition.json`). It checks the token counts before it loads a model. `score-compose` applies the coverage rule and the paired test against the random control.

```
python -m semantic_expansion.interventions.run compose --variant turbo <models>
python -m semantic_expansion.interventions.run score-compose --variant turbo --plan experiments/early-composition.json --labels <labels.jsonl> --unchanged <unchanged.json> --output results/<name>.json
```

`application.jsonl` shows that the written states were read in the first steps, that the generic states came back exactly after them (`restored_steps`), and how far the latents then are from the unchanged run (`latent_distance`).

### Components of a kind in generic runs

`components` measures how strongly known generic images already point in the direction that a name gives to the image rows (`experiments/latent-components.json`). Question, rules and readings are in `docs/experiments/krea2-latent-kinds.md` in #4. The command makes no new image and reads no label.

1. It repeats the 24 generic images of the gap check in memory, in their original batches. Every PNG hash must equal the stored one, or nothing is measured.
2. For 8 other seeds, it adds the name rows of each kind after block 7 on the latents of the generic run. The image rows then differ from the generic ones only by the name. The change is averaged over positions and seeds, and the mean over the other names is subtracted.
3. It reads the 24 known runs along these directions. Their latents must equal those of the repeated images bit for bit.

```
python -m semantic_expansion.interventions.run components --variant turbo <models>
```

| Output in `results/krea2-latent-kinds/` | Content |
|---|---|
| `components.turbo.json`: `replay` | Known and repeated hash for each seed |
| `cells[].directions` | For each block and step: `length` of the direction, `half_cosine` between two halves of the seeds, `mean_change_along` its own direction, the same with the direction of the other half, `mean_contrast_along_other_half`, `change_along` for each kind, seed and direction, and `cosine_between_kinds`. `raw_length`, `raw_half_cosine` and `raw_cosine_between_kinds` describe the change without the contrast |
| `cells[].components`, `cells[].highest` | For each measured seed and kind: mean over positions, and mean of the highest 5% of positions. Not centered |
| `cells[].highest_centered`, `cells[].border_share` | Highest 5% after the mean over the measured seeds is subtracted at each position, and the part of the highest positions on the outer ring, against `border_expected` |
| `positions.turbo.npz` | `projection` at every position. `axes` names the axes, `grid` holds rows and columns |

- `mean_change_along` uses the seeds that built the direction and is therefore too high. The value with the other half does not have this bias. Both hold the whole change by one name. Only `mean_contrast_along_other_half` can be compared with `length`.
- The contrasted changes sum to zero over the kinds, so the directions depend on each other and on the choice of kinds. The [recheck](../results/krea2-components-recheck.md) gives the size of this effect.
- A projection describes a state. It does not show that the model uses it.

## Layout and identity

Scene layout and concept identity can have different causes, so `score` reports them separately. A swap can change the plant while the layout of the generic image stays.

The `layout` part correlates 16×16 luminance maps:

| Value | Comparison |
|---|---|
| `to_recipient`, `to_donor` | The arm with the unchanged recipient or donor prompt, at equal seeds |
| `generic_to_name` | The two unchanged prompts at equal seeds. Without a clear distance here, the two values above cannot separate recipient and donor |
| `between_seeds` | The images of one arm with each other. A high value means a uniform layout |

| Identity | Layout | Reading |
|---|---|---|
| Changes to the donor concept | Stays near the recipient | The group carries identity without the layout |
| Changes to the donor concept | Moves to the donor | The group carries both, or the plant itself sets the layout |
| Stays | Moves to the donor | The group carries layout, scale or framing |

The measure is descriptive and not calibrated. It also reacts to lighting and to a large plant in the foreground, and it is never evidence for concept coverage. Confirm a layout reading on the comparison sheet.

## Limits

- Bird of paradise and traveller's palm are confusable for the judge. Do not use one as a control for the other.
- The unrelated donor may appear next to the plants. Judge the target concept, not the overall image change.
- The named text ends in a noun phrase and changes scale and framing as well as identity. The filler donor reduces this difference and does not remove it.
- The conditional pass is changed, the unconditional pass is not. On Raw, guidance multiplies the effect of the change. Turbo has no unconditional pass.
- Rounding in bfloat16 and different attention kernels can produce small differences between runs that are equal in theory. `check` measures them.

## Reproduction

A plan file holds the pairs, sites, seeds, evidence and options. `experiments/swaps-screen.json` is the screen and `experiments/swaps-example.json` is a full plan.

```
python -m semantic_expansion.interventions.run plan --tokenizer <folder> --plan <plan.json>
python -m semantic_expansion.interventions.run check --variant turbo <models> --plan <plan.json>
python -m semantic_expansion.interventions.run run --variant turbo <models> --plan <plan.json>
python -m semantic_expansion.interventions.run capture --variant turbo <models> --hierarchies tropical-plants
python -m semantic_expansion.interventions.run probe runs/<capture run> <judgments.jsonl> --output results/<name>.json
python -m semantic_expansion.interventions.run score --variant turbo --screen name-and-suffix --concept-ids tropical-plants.alocasia tropical-plants.bird-of-paradise --output results/<name>.json
```

`<models>` stands for `--weights <file> --text-encoder <file> --tokenizer <folder> --vae <file>`. The files are the same as for the baseline. All models must be local, and no command downloads anything. The judge accepts JPEG copies with a long side of 768 px and quality 90. Record that conversion with the judgments. The transformer must be full precision. With a scaled FP8 text encoder the runs are marked `native_config: false`, because its rounding error is part of the states under test.

With `--screen`, `score` also writes the raw score comparison to `results/<name>.scores.json`. With `--labels <file>` it applies the rule for blind labels and writes `results/<name>.labels.json`. Omit `--screen` to score a full plan. `--judge-id none` reports only the layout and needs no judgments.

The full example has 22 arms and 4 unchanged reference prompts. At 16 seeds that is 416 images per concept. Swaps after block 0 also run the donor trajectory, which doubles their transformer cost. Swaps before block 0 add one transformer call per batch. Models stay loaded between arms, and a repeated `run` continues unfinished work. `runs/<experiment>.<variant>.progress.txt` shows the images done and the time left over all arms. After each concept, `run` writes a comparison sheet to `runs/`, with one row per arm and equal seeds in each column.
