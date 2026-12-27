# Seeded change inside the image transformer gives other details, not other kinds

**Fixed verdict: failure.** No arm gives more valid kinds than the generic prompt. Every valid image with a nameable main kind keeps the main kind of the unmodified image with the same noise: bird of paradise, peaked cap, distillation flask. Both label sets agree.

**What changes is color, light, badge, leaf pattern and background.** The composition is kept in 32 of 36 images and partly kept in 4.

**Consequence: undirected variation of the image states goes down the list.** A controller that only sets its place, strength and schedule has no demonstrated action that changes the kind. The next question is whether a change of this form can set a kind at all when its direction is *known*.

[Protocol](../experiments/krea2-transformer-variation.md), fixed before the run. One start, 36 Turbo images, 334 of 360 s of GPU time with loading, calibration and a short solver check. No training. 25 reserved categories stay unread. [All images](../../results/krea2-transformer-variation/sheet.jpg).

## Kinds

Four semantic seeds for each arm and category, one diffusion seed. **a** own directions, **b** own directions with a weakened spatial mean, **c** random directions with the same weakening. In brackets: second label set, if different.

| | Generic, other noise | a | b | c |
|---|---:|---:|---:|---:|
| Valid images, mean over the categories | 89% | 100% | 100% | 75% |
| **Hat:** distinct kinds | 1 | 1 | 1 | 1 |
| **Glassware:** distinct kinds | 2 | 1 | 1 | 1 |
| **Plants, main kind of the image:** distinct | 1 | 1 | 1 | 1 |
| **Plants, all plants pooled:** distinct | 7 (5) | 4 (3) | 4 (3) | 1 |
| Kinds that no generic image shows | – | calathea (none) | calathea (none) | none |
| Images with the main kind of the same-noise image | – | 12 of 12 | 11 of 12, 1 unclear (12) | 9 of 12, 3 not valid |

- **No one-for-one replacement either.** The default did not change to a new default. It stayed. (The score file marks glassware as *replaced* for a and b. That is a tie among the generic images: one valid flask of each kind. The arms keep the kind of their own noise.)
- **Calathea is a small foreground plant**, separated from dieffenbachia only by its leaf pattern, and only one rater names it.
- **The generic images are more varied because their diffusion noise differs.** The lower counts of the arms do not show that the change removes kinds. The fair reading is: at fixed noise, the change moves no kind.
- **b against a:** not more. **b against c:** undecided by the rule. Only plants differ, and there c loses the undergrowth.

## Form, style and quality

| Of 12 images | a | b | c |
|---|---:|---:|---:|
| Correct form | 7 (8) | 6 (8) | 2 (2) |
| Good quality | 10 (10) | 6 (8) | 8 (11) |
| Invented object | 0 | 0 | 2 (2) |
| Composition kept / partly | 12 / 0 | 11 / 1 | 9 / 3 |
| Style kept / partly / changed | 9 / 3 / 0 | 5 / 6 / 1 | 5 / 5 / 2 |

All three generic glassware images have wrong or partly wrong form, so form in that category says little. Weakening the mean adds mosaic patterns and a scale in glassware. Random directions break badges, cloth and glass joints, and one hat becomes a flat illustration.

## Did the change act?

Yes. Zero strength gives exactly the same velocity in all three categories. The strengths follow the fixed rule.

| Semantic seed 1 | Plants a / b / c | Hat a / b / c | Glassware a / b / c |
|---|---|---|---|
| Relative change of the states, step 2 | 0.17 / 0.23 / 0.22 | 0.20 / 0.25 / 0.33 | 0.22 / 0.26 / 0.37 |
| **Direct velocity change**, step 2 | 0.24 / 0.28 / 0.29 | 0.25 / 0.30 / 0.48 | 0.24 / 0.25 / 0.31 |
| Direct velocity change, step 7 | 0.10 / 0.11 / 0.05 | 0.11 / 0.12 / 0.07 | 0.11 / 0.13 / 0.08 |
| Smallest cosine to the unmodified velocity | 0.97 / 0.96 / 0.96 | 0.97 / 0.96 / 0.90 | 0.97 / 0.96 / 0.95 |
| Path of the change over steps 2 to 7, σ-weighted | 0.15 / 0.17 / 0.13 | 0.16 / 0.17 / 0.17 | 0.16 / 0.21 / 0.14 |
| Its sum, σ-weighted | 0.13 / 0.14 / 0.07 | 0.15 / 0.15 / 0.09 | 0.15 / 0.17 / 0.09 |

Direct values are read on the same state. Path and sum are relative to the length of the image's own displacement in these steps.

- **The later divergence is larger than the direct effect.** States of two semantic seeds differ by 3% after step 2 and by 25 to 57% after the last step in arms a and b. The model carries the difference on, and the kind still stays.
- **Own directions add up over the steps, random ones partly cancel:** the sum of the part from `d` is 81 to 94% of its path in a and b, and 51 to 58% in c. So the model's own directions *are* special, but for light and color, not for kinds.
- **Norms stay in range:** 0.93 to 1.04 of the norm before the site. No value was not finite.
- **The match of c is incomplete.** Its path is 0.73, 0.95 and 0.65 of b. In glassware this is outside the fixed limits (0.67 to 1.5), so b against c is not read there. In hats, c is much stronger at step 2 and weaker later.

## The spatial mean is mostly not the prototype

| Cosine of μ at block 7, step 2 | |
|---|---:|
| Between two diffusion seeds of one category | 0.985 to 0.997 |
| **Between two categories** | **0.93 to 0.96** |

μ holds 22 to 23% of the squared norm. **It is almost the same for plants, hats and glassware.** So most of it is general content, and arm b tested the weakening of a general component more than that of a prototype. The mean over diffusion seeds minus this general part would be a different test. It is not done here.

## What this shows, and what not

**Shown, for this site, strength, window and form:** seeded change along high-variance directions varies the view and not the kind. High variance is not the same as choice of a kind.

**Not shown:**

- That the image transformer cannot choose. There was **no positive control**: no change of this form with a known effect on the kind was run at this site.
- That steps 0 and 1, several blocks or a stronger change fail as well. A stronger change is not promising by itself: the strongest one (c in hats, 0.48) broke details and kept the kind.
- Anything beyond three prompts and one diffusion seed each. Twelve images for each arm can miss a rare effect.

**A finding that bears on the early window:** the diffusion noise is itself the largest undirected and natural variation of the image states in steps 0 and 1. It gives a peaked cap in 3 of 3 and mainly bird of paradise in 3 of 4 generic images. This makes other undirected noise in the early steps less promising (inference, not tested). A supplied *name* does change the plant in steps 2 to 7 ([7 of 8](krea2-place.md)). **The open part is therefore the direction, not the amount of variation.**

## Reassessment: a lightweight controller

The idea: a small learned part predicts blocks, strengths, subspaces and schedule from the state of the generic prompt and the semantic seed. The frozen generator draws the kind.

| | Earlier: rebuild one kind from a code | Controller of place, strength, subspace, schedule |
|---|---|---|
| **What the network must know** | Each kind | Only how a category opens into kinds, *if* such directions are shared between categories |
| **Unseen categories** | Failed three times: stored kinds return, unseen ones do not | Better in principle. **Not supported so far:** the tested actions change no kind, so there is nothing to select among |
| **Training data** | About ten thousand names with states | Pairs of generic and named prompts through the frozen model. Fewer parameters, but a loss through the image transformer |
| **Independence of semantic seeds** | From a sampled code, but codes lay between kinds | Must be trained. A seed as noise in a subspace gives variation, not distinct kinds |
| **ComfyUI** | Added or replaced text rows. Changed conditioning collides with nodes that refuse it | One hook on image rows. Text, LoRAs and token weights stay. Compiled or quantized blocks need their own check |
| **Scale-Locked refinement** | The same rows work at every size | `d` belongs to one grid and must be resized. A refinement from low σ comes after the window, so the choice must already be in the latent |
| **Cost at runtime** | One more encoder pass | One pass is shared with sampling, one decomposition (about 1 s, not measured alone), no further transformer pass |

**Judgment:** the division of labor is right, but the controller must not be built yet. Place, strength and schedule are useful only for an action space in which some action gives another valid kind. This run gives evidence against the cheapest candidate, the directions of highest variance. If kinds need directions that are special to each kind, a controller of these four values cannot be enough, and the old problem returns.

## Recommendation

**Stop undirected variation. Test once whether directions that change a kind exist at this site, and whether they are shared between categories.** Names serve only as a diagnostic answer, never at runtime.

**Done, with block 7 as a control in place of arm 3: [result](krea2-known-difference.md). Even the exact difference behind block 7 sets no kind, so the failure of this run says little about its directions.** The plan as proposed: eight known names from earlier tests, one diffusion seed, steps 2 to 7, no training. On the same noisy state, the image rows of the named and of the generic prompt are subtracted behind block 10, where name rows have acted.

| Arm, 8 images each | Tests |
|---|---|
| 1. The difference, computed again in each step | Can a change of image rows at this site set a kind at all? |
| 2. The difference of step 2 as one fixed tensor | Does one persistent direction suffice, as in this run? |
| 3. As 2, but only its part in directions from names of *other* categories | Are such directions shared, so that a controller could use them in unseen categories? |

24 Turbo images, about 60 further single steps for the shared directions, at most 6 GPU minutes with loading. Generic and fully named images of the same noise exist.

| Outcome | Next |
|---|---|
| 1 fails | Image rows behind one block are the wrong place. Move the choice to what the image rows *read* |
| 1 works, 2 fails | The direction must follow the state. A schedule alone is not enough |
| 2 works, 3 fails | Kinds need their own directions. The controller is not enough, and the knowledge must come from inside the model by another way |
| **3 works** | A shared action space exists. Then sampling in it and a small controller are worth a training |

## Limits

- One run, three prompts, one diffusion seed for each. Nothing here is a rate for other prompts.
- Raters are language models. The deciding rater had read a description of the arms, but had no key. The author wrote the second set after reading a summary of the first.
- Bird of paradise without flowers is close to banana, and the cropped flask is only a probable kind. The result does not depend on the names: the object is visibly the same.
- References were drawn in batches, the new images singly.

Files: [`results/krea2-transformer-variation/`](../../results/krea2-transformer-variation/) with labels, key, `score.json`, `calibration.json`, `measures.json`, `spread.json`.
