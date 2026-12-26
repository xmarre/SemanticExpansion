# Clean-code prediction: a small gain in decision, only on training categories

**Fixed verdict: no learned flow decides, although the targets and the integration allow it.** Share of answers on training categories that are listed and clear:

| | Listed and clear | Needed |
|---|---:|---:|
| Velocity, stored targets (saved flow) | 0.5% | 37.0% |
| **Clean code, stored targets** | **7.4%** | |
| **Clean code, neutral targets** | **4.4%** (last look 13.7%) | |
| Analytical reference, same integration | 73.6% | |
| Exact codes | 73.9% | |

**On unseen categories, no learned flow gives a single clear and listed answer** (132 categories, 32 seeds each). This holds at every look of the training on dev categories too, while the value on training categories rises. The gain is memory of the training lists.

**Strongest conclusion:** the integration is not the problem, and a better fit to the training lists would not solve the task. On unseen categories, the flows do not make a kind clearer even if the state already points to it (section 4). By this evidence, a decision for *new* kinds needs a source that already knows them.

[Protocol](../experiments/krea2-clean-code.md), fixed before the training. One GPU attempt, 110 s with loading and evaluation, of 5 minutes. One later CPU check, 29 s. No images, no new text, no encoder pass. 25 reserved categories stay unread.

## 1. The change and its two parts

The network forecasts the clean code `p` instead of the velocity. With `x_t = (1 − t) x0 + t x1`, the velocity is `(p − x_t) / (1 − t)`, and `|p − x1|² = (1 − t)² |velocity error|²`. So **the parameterization and the weight of the times change together.** Late times count less than before. The relation held on the real numbers of this training (largest relative error 3·10⁻⁷). Coordinates there and back: error below 10⁻⁷. The integration asks at t up to 31/32 and ends exactly on the last forecast. The new arm has the coordinates of the saved flow, and all 660 compared answers of the saved flow were repeated.

Both arms ran all 16,000 steps (189 steps per second for both). Best look on dev categories: 16,000 for stored targets, 4,000 for neutral targets. For the first arm, best and last are one result.

## 2. The analytical reference decides

For the 48 judged training prompts, the finite list of targets is known (11.5 on average). The true posterior mean replaces the network. Everything else is the same.

| | 32 steps | 256 steps |
|---|---:|---:|
| Listed and clear, stored targets | 73.6% | 74.0% |
| Different listed kinds in 32 answers | 10.1 | 10.1 |
| Same kind with both resolutions | 97% | |

It reaches each target exactly. The rest up to 100% comes from the stored codes themselves, as for the exact codes. With neutral targets, it reaches 100%, because targets and judge are then the same codes.

- **32 steps are enough.** A finer integration does not help the learned flows either (velocity 0.5%, clean code 7.4 → 7.9%).
- **The decision falls early.** At t = 0.25, only 1.04 of the 11.5 targets are still possible for the reference.

*Limit:* the reference treats each prompt alone. The network shares its weights between 7,397 prompts and sees its input with dropout, so its own best forecast is smoother. The reference shows what targets and integration allow, not what this training can reach.

## 3. The flows never develop a kind

Forecast of the clean end on training categories, share of clear answers and angle between the forecasts of two seeds:

| Time | Velocity | Clean code | Clean code, neutral | Analytical |
|---|---:|---:|---:|---:|
| 0 | 0%, 34° | 1.5%, 21° | 0.1%, 23° | 2%, 0.4° |
| 0.25 | 0.1%, 42° | 4.4%, 36° | 0.7%, 33° | **73%**, 60° |
| 0.5 | 0.5%, 51° | 7.2%, 45° | 3.1%, 46° | 74%, 60° |
| 0.75 | 0.5%, 57° | 6.8%, 52° | 3.5%, 56° | 74%, 60° |
| 31/32 | 0.5%, 59° | 7.4%, 53° | 4.4%, 57° | 74%, 60° |

- The nearest kind of the forecast changes only about once, mostly in the first third. So **the flows choose an area early and then never sharpen it.**
- They do not lose a decision: clear on the way but not at the end are 0.1% (velocity), 2.8% (clean code) and 0.5% (neutral).
- The noisy state alone is less clear than the forecast in all flows until the last steps.
- At the last step, the clean-code flows ask for a large velocity (root mean square 4.5 to 5.0 instead of 1.4 for the reference). Their late forecasts still jump.

**The error of the forecast** on states of the training, per value (the targets have a spread of 1):

| Time | Best possible | Velocity | Clean code | Clean code, neutral |
|---|---:|---:|---:|---:|
| 0.05 | 0.53 | 0.71 | 0.65 | 0.66 |
| **0.25** | **0.001** | 0.52 | 0.45 | 0.51 |
| 0.5 | 0 | 0.26 | 0.26 | 0.30 |
| 0.75 | 0 | 0.08 | 0.10 | 0.11 |
| 0.97 | 0 | 0.001 | 0.04 | 0.05 |

At t = 0.25, the target is known in principle, and the networks still miss half of its spread. The clean-code form helps early and harms late. The late loss fits its smaller weight for late times, but the form of the output can also cause it. **This run cannot separate the two.**

**Mixed runs:** if the reference takes over from the learned flow, even at t = 0.75, 70% become clear, but fewer different kinds are left (7.5 instead of 10.1). If the learned flow takes over at t = 0.5, 36% (velocity), 27% (clean code) and 50% (neutral) stay clear. Learned finishing is weak even after a perfect start.

## 4. The flows do not know unseen kinds

*Exploratory, CPU.* States were made from real codes of listed kinds, as in the training. The choice is then already in the state, and each flow only has to finish it. Share of answers with the same kind *and* clear, start at t = 0.5, last looks:

| | Training | Dev | Near | Far |
|---|---:|---:|---:|---:|
| Stored codes: the state itself, no flow | 18% | 17% | 14% | 11% |
| Velocity flow | **35%** | 17% | 9% | 7% |
| Clean-code flow | **25%** | 6% | 3% | 2% |
| Neutral codes: the state itself, no flow | 48% | 46% | 44% | 47% |
| Clean-code flow, neutral targets | **53%** | 19% | 16% | 13% |

**On training categories, a flow sharpens the kind. On unseen categories, it does not help or it blurs the kind that the state already held.** Inside the training categories, the gain also belongs to trained kinds: 18 → 39% (velocity) and 18 → 29% (clean code). Never trained kinds there fall from 18% to 12% and 3%, with neutral targets from 53% to 0%. So the flows have mostly learned single kinds and no general way from an area to one kind.

A small part does transfer: on unseen categories, the velocity flow is above the best linear forecast (9% and 7% against 4% and 3% on near and far), but below the untouched state. At t = 0.75, the pattern is the same and smaller. Compare each flow with its own state only. The nearest kind alone is already right in most of these states, so this tests the finishing and not the choice.

## 5. Unseen categories, blind reading

60 used categories, 5 answers for each source, neutral references. Mean over categories, 95% intervals.

| Source | Valid | Valid and clear | Different valid kinds | Most frequent kind | Valid: trained / never trained | Unrelated |
|---|---:|---:|---:|---:|---:|---:|
| Velocity, stored | 0.54 [0.45, 0.63] | 0 | 1.60 | 0.49 | 0.16 / 0.38 | 0.04 |
| **Clean code, stored** | **0.61** [0.52, 0.69] | 0 | **1.98** | 0.46 | 0.16 / 0.44 | 0.04 |
| **Clean code, neutral** | **0.60** [0.52, 0.68] | 0 | **2.12** | 0.43 | 0.17 / 0.43 | 0.03 |
| Clean code, neutral, last look | 0.60 | 0 | 2.07 | 0.43 | 0.18 / 0.42 | 0.04 |
| Random residual as velocity | 0.53 | 0 | 1.73 | 0.40 | 0.14 / 0.39 | 0.23 |
| Random residual as clean code, stored | 0.58 | 0 | 1.98 | 0.41 | 0.15 / 0.44 | 0.18 |
| Random residual as clean code, neutral | 0.44 | 0 | 1.52 | 0.34 | 0.12 / 0.32 | 0.38 |
| Linear map alone, one answer | 0.85 | 0 | 0.85 | 1 | 0.18 / 0.67 | 0.02 |
| Exact codes | 0.97 | 0.76 | 4.08 | 0.33 | 0.10 / 0.87 | 0 |

| Difference | Valid | Different valid kinds |
|---|---:|---:|
| Clean code, stored − velocity | **+0.07** [0.02, 0.12] | **+0.38** [0.17, 0.60] |
| of these, near / far | +0.11 [0.02, 0.19] / +0.03 [−0.02, 0.07] | +0.40 / +0.37 |
| Clean code, neutral − velocity | +0.06 [0.01, 0.11] | +0.52 [0.30, 0.73] |
| Neutral − stored targets | −0.01 [−0.06, 0.05] | +0.13 [−0.10, 0.35] |
| **Clean code, stored − its random residual** | +0.02 [−0.05, 0.09] | 0.00 [−0.28, 0.27] |
| Clean code, neutral − its random residual | +0.16 [0.09, 0.24] | +0.60 [0.28, 0.92] |
| Clean code, stored − linear map alone | −0.24 [−0.33, −0.16] | +1.13 [0.87, 1.42] |

- **The clean code gives a small gain without a trade:** more valid answers and more different valid kinds than the velocity flow. It is an exploratory gain: many comparisons, used categories, one seed.
- **With stored targets, the learned direction is still not better than a random one** in valid answers. It has fewer unrelated answers.
- The neutral arm beats *its own* random residuals. But these are weaker than the random residuals of the other arms (0.44 against 0.53 and 0.58), because their deviations also carry the shift from stored to neutral codes. Its level is that of the stored arm. This is no proof of a better direction.

**Same form as the judge:** on training categories, the neutral arm at its last look has 13.7% with neutral references and 8.3% with all stored codes. The stored arm has 7.4% and 12.9%. Each arm is ahead in its own form. **Neutral targets have no advantage beyond that.**

**The original judgment** (listed and clear on training categories): velocity 0.5%, clean code 6.3%, neutral 1.6%. The order of velocity and clean code is the same.

## Causes

| Cause | Evidence | State |
|---|---|---|
| Integration | Reference decides with 32 steps, 256 steps change nothing | **Ruled out** on training prompts |
| Targets and coordinates | Reference reaches the value of the exact codes | **Ruled out** |
| Form of the forecast and weight of the times | 0.5 → 7.4%, but far below 37% | A small part, not separable here |
| Neutral targets | Ahead only in the form of the judge | No advantage shown |
| Approximation of the lists | Half of the spread missed at t = 0.25. Loss still falls at the end | **Main cause on training categories.** Capacity, dropout and number of steps are not separated |
| **Generalization** | Zero clear answers on unseen categories while the training value rises. Unseen kinds blurred in section 4 | **Main cause for the goal** |

More steps or a larger network would probably raise the training value. By the evidence here, this would be memory. **This is no proof against continuous flows in general.** It concerns flows that learn kinds from 10,067 training kinds alone.

## Recommended next experiment

**Done with added controls: [images from the clean-code flow](krea2-clean-images.md).**

**Let the image model decide.** Krea 2 knows the kinds, and its sampling could itself settle on one kind from a code between kinds. The project has [one earlier image test](krea2-flow-images.md) of this. It used the flow without the map, whose nearest kind is valid in only 26% of the answers. There, 7 of 12 unclear codes gave a valid kind under both diffusion seeds, but the total was not better than the generic prompt (14 of 24 against 13 of 20). The present selector points to a valid area in 61%. It was never drawn.

- **48 Turbo images:** 4 unseen, used categories that were never drawn before, chosen by a fixed rule before any picture. 4 pictures each from the generic prompt, the clean-code flow with stored targets, and exact codes. The same diffusion seeds for all sources.
- **No training, no new text.** The saved reader turns codes into states. Labels are published before the key.

| Outcome | Next |
|---|---|
| More different valid kinds than the generic prompt, no loss of valid pictures | The image model decides. A clear code is not needed. Larger image test on fresh categories |
| Exact codes work, the flow does not | A code between kinds is not enough. The decision needs a pretrained part before the image model, such as the frozen encoder |
| Exact codes also fail | The reader or the conditioning is the limit. Repair it first |

A valid picture alone is weak evidence, because states of wrong kinds also gave valid pictures in [5 of 10 cases](krea2-reader-control.md). So the endpoint is the number of different valid kinds against the generic prompt under the same seeds. With 16 pictures for each source, only a large effect can be shown.

By earlier times (6.1 s for each picture), about 5.5 minutes with loading, limit 8.

## Limits

- One training seed. All categories were used before, and none of this is a confirmation on fresh data.
- The reader of the pairs is a language model that knew the purpose, but no source and no value. It repeated 168 of 172 earlier judgments.
- "Valid" means that the nearest reference is valid, not that the code is this kind.
- Section 4 was added after the result. It has no intervals and 16 states for each category.

## Reproduce

`python -m semantic_expansion.slots.clean train ...`, then `draw`, `judge` and `probe`. Values, letters and key: [`results/krea2-clean-code/`](../../results/krea2-clean-code/). The flows are kept outside the repository.
