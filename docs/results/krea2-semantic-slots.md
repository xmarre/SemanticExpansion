# Learned semantic slots on Krea 2: results so far

**Status: incomplete. No module is trained, and the unseen test categories are not read.** Protocol: [`krea2-semantic-slots.md`](../experiments/krea2-semantic-slots.md). Numbers: [`first-part.json`](../../results/krea2-semantic-slots/first-part.json), rounded.

| Part | Result |
|---|---|
| Can the measure separate real names? | Yes. All 138 categories were encoded, and the margin limit is 0.588 (at most 0.8 allowed). In another context, 95% of real names on the development categories are hits |
| Baselines without training | All three fail on the 12 development categories: no hit, no name |
| Gradient check | Failed first, passed after a change of the check |
| Training of `encoder-adapter` | Stopped itself at step 100 of 2,000: projected 62 min, limit 60. No checkpoint |
| Model files | Hashes unchanged after every part |

## Why the baselines score zero

A baseline has two parts: a category centre, predicted from the prompt, and a difference that is added to it.

| Form (development categories) | Hit rate | Names | In the category | Unlisted |
|---|---|---|---|---|
| Real names in another context | 95% | 11.8 | 100% | 2% |
| Predicted centre, any difference, four ridge strengths | 0% | 0 | 0% | 0% |
| True centre, copied difference (`moved`) | 11% | 1.0 | 22% | 11% |
| True centre, `gaussian` | 12% | 1.0 | 99.7% | 87% |
| True centre alone, no difference | 14% | 1.1 | 100% | 0% |

- **The predicted centre is wrong.** Its cosine with the true centre is 0.34 to 0.38, and a weaker ridge does not help. So the zero alone says little about differences between kinds.
- **The copied differences add nothing here.** Even with the true centre, which uses the answer, they reach no more names than the centre alone, and most states leave the category. This speaks against a *shared linear* difference in the fused states of these categories. It says nothing about a nonlinear operation through the encoder.

**Consequence for the stop rule.** "Undecided" compares the unlisted share with the `gaussian` baseline. That baseline is zero only because its centre is wrong. With a correct centre, random states around it are unlisted in 87% of cases. A high unlisted share is therefore no sign of valid kinds. This was found before any module was evaluated. **An "undecided" verdict is read as "no evidence of transfer" and does not open Stage C.** "Pass" is not affected.

## Gradient check

The slope of the slot inputs needs very small steps. The ratio of finite difference to gradient is 0.28 at 1e-5 of the parameter length, 0.948 at 1e-6, 0.996 at 3e-7 and 0.998 at 1e-7. The adapter factors agree from 3e-5 on. The gradient is therefore correct, and the first failure came from the step size. The bfloat16 gradient has a cosine of at least 0.999 with float32. All 165 real names passed through the slot path are read correctly.

One update at the planned rate lowers the loss of a real batch the most (0.879 to 0.800; smaller rates less). The rate stays unchanged.

## Training try

| Step | Loss | Gradient norm, mean / max | Steps per second | Allocated / reserved GB |
|---|---|---|---|---|
| 10 | 0.840 | 1.42 / 2.32 | 0.49 | 12.0 / 16.3 |
| 20 | 0.653 | 0.87 / 1.79 | 0.57 | 12.3 / 16.7 |
| 50 | 0.547 | 0.42 / 0.52 | 0.52 | 13.3 / 17.5 |
| 80 | 0.506 | 0.38 / 0.48 | 0.57 | 13.4 / 17.9 |
| 100 | 0.508 | 0.44 / 0.75 | 0.60 | 13.5 / 18.1 |

References for the loss: category average 0.362, another real name 0.751, the same name after another wording 0.017.

All values are finite. The loss is still above the category average, so nothing is learned about kinds yet. 100 steps do not show whether 2,000 are enough. The whole card used at most 19.5 GiB, including other programs.

## Limits

- The word lists were written and audited by a language model. No person checked them.
- Every value describes encoder states after the fusion projector. None shows what the image model does with them.
