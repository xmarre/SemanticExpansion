# Protocol: does a flow settle on one kind if it forecasts the clean code?

**Status: done, [result](../results/krea2-clean-code.md). Fixed before the training.** Code: `semantic_expansion/slots/clean.py`. Stored codes only: no images, no new text, no encoder pass. At most 5 GPU minutes with loading and evaluation, the runner stops at 4.5. 25 reserved categories stay unread.

The codes of the saved flows lie between kinds, also on their training categories: at most 1.2% of the answers are listed and clear, exact codes 74% ([result](../results/krea2-neutral-references.md)). Question: does the form of the forecast cause this?

## The arms

All arms use the residual form: the target is the way from the linear map's point to the code of a listed kind.

| | Forecast of the network | Target codes | |
|---|---|---|---|
| Reference | Velocity | Stored after the category | Saved, not trained again |
| **Arm 1** | Clean code | Stored after the category | Trained |
| **Arm 2** | Clean code | Neutral codes of the same kinds | Trained |

Network, start values, prompts, kinds, noise, times, dropout, steps, optimizer and moving average repeat the saved flow, number by number. Arm 2 has its own mean and spread for the standardization, because its targets differ. All arms keep the same point, so the point of arm 2 still comes from stored codes. The constant part of this shift lies in the mean.

## What changes with the clean code

Standardized target `x1 = (code − point − mean) / spread`, noise `x0`, state `x_t = (1 − t) x0 + t x1`, velocity `x1 − x0 = (x1 − x_t) / (1 − t)`. A forecast `p` of the clean code gives the velocity `(p − x_t) / (1 − t)`. Therefore

`|p − x1|² = (1 − t)² · |velocity of p − (x1 − x0)|²`.

**Two things change together:**

1. **Parameterization.** The network no longer has to pass the complete noise through its layers.
2. **Weight of the times.** The plain clean-code loss is the velocity loss with the weight (1 − t)². Late times, where a kind is refined, count *less* than before. This alone could harm the decision.

A gain cannot be assigned to one of them. Both have the same best forecast with unlimited capacity.

**End of the integration:** 32 equal steps ask at t = 0 to 31/32, so 1 − t is never below 1/32. The last step ends exactly on the last forecast. The answer is `code = direction of (x · spread + mean + point)`.

**Checks before the training:** coordinates there and back, the relation of both losses on real numbers, the endpoint of the analytical reference, and the same coordinates as the saved flow. Else the run stops.

## Analytical reference

For the plain prompt of the 48 judged training categories, the training draws its kinds evenly from a known finite list. The best forecast is then known: the weight of target k is proportional to `exp(−|x_t − t k|² / (2 (1 − t)²))`, and the forecast is the weighted mean. The same integration follows it, with 32 and with 256 steps. Coordinates, targets and noise are those of the training.

**This uses the answers. It is a diagnostic, never a selector.** Approximation: it treats each prompt as separate. The network also sees other prompts with similar inputs and a dropout on its input, so its own best forecast is smoother.

Also compared, on these prompts: the error of the learned forecast against the best one at six times, and mixed runs that change from the analytical to the learned forecast, or back, at t = 0.25, 0.5 and 0.75.

## The choice through time

At t = 0, 0.25, 0.5, 0.75, 0.875 and 31/32, apart for the **noisy state** and the **forecast of its clean end**: nearest kind, ratio of the nearest to the next distance, distance. Also: size of the velocity, angle between the forecasts of two seeds, angle of the forecast to the final answer, changes of the nearest kind, and answers that were clear on the way but not at the end.

## Evaluation

48 training, 41 dev, 65 near and 67 far categories, 32 seeds, the seeds of the saved flow. Judged by the [neutral references](../results/krea2-neutral-references.md). The original judgment is reported apart. Dev categories choose the best look by the earlier rule (listed, plus listed and clear), now with the neutral references. Best and last looks are kept.

Controls: random residuals at the angle of each arm, the linear map's point, exact codes, the saved flow. Blind reading as before: the 60 used categories, 5 answers for each source.

**Same form as the judge?** Arm 2 is judged by codes of the form that it learned. Each arm is therefore also judged by all stored codes, the form of arm 1. An advantage of arm 2 that exists only with the neutral references is no gain.

## Verdict

**Gate:** share of answers on training categories that are listed *and* clear, best look, before the reader. Needed: half of the value of the exact codes in the same run (about 0.37).

| Observation | Verdict |
|---|---|
| Arm 1 reaches it | **The changed objective brings the decision on training categories.** Then near and far categories decide on transfer |
| Only arm 2 reaches it | **Only neutral targets bring it.** The check of the form decides if this counts |
| Neither, but the analytical reference reaches it | **No learned flow decides, although targets and integration allow it.** Look at approximation, capacity, signal, optimization |
| Neither, and not the reference | **The targets or the integration prevent a decision** |

For an arm that reaches the gate, the same half of the exact codes is asked on near and far categories.

## Added after the result: do the flows know unseen kinds?

Exploratory, on the CPU, with the saved flows. States are made from *real* codes of listed kinds as in the training (`x_t = (1 − t) noise + t target`, t = 0.25, 0.5, 0.75) and then finished by each flow. Here the choice is already in the state. If a flow finishes trained kinds but not unseen ones, it has learned single kinds and no general way to a kind. Comparison: the state itself, and the best forecast under one normal cloud, which knows common directions of change and no kind.

## Limits

One seed. The parameterization and the weight of the times change together. The categories were used before. Nothing here says what an image shows.
