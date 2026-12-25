# Residual selector: no difference to the present flow shown, and the judgment itself saturates

**Verdict of the fixed rule: no difference shown.** A flow that learns the way from the linear map's point to one kind gives 31% valid answers on 60 unseen categories. The present flow gives 27%. Difference: +0.04 [−0.05, 0.13]. Both give 0.95 different valid kinds in 5 answers.

**The strongest limit was found after the key was opened.** *Exact* codes of listed, right kinds reach only 45% [36, 54] under the same judgment. The judgment names the nearest stored code that was not read after the tested prompt. For most kinds, no such code of the same kind exists, so a neighbor is named. The valid shares below must be read beside this value.

**A repaired judgment exists: [neutral references](krea2-neutral-references.md).** It gives every kind a reference, and exact codes reach 97%. There, the residual flow has 54% valid answers against 26%, but is not better than random residuals. The verdict and the values below stay as the result of the earlier rule. The 45% are the observed value of a positive control, no mathematical ceiling and no value to divide by. The advice below to train on neutral codes has lost support.

[Protocol](../experiments/krea2-residual-selector.md), fixed before the training. 147 s of GPU time with loading and evaluation, of 5 minutes. No images, no new text, no encoder pass. 25 reserved categories stay unread.

## Blind reading

60 unseen categories, 5 answers for each source. Mean over categories, 95% interval over categories. Judged before the reader.

| Source | Valid | Sibling | Contra-diction | Associated | Unrelated | Different valid kinds | Different kinds | Share of the most frequent kind |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Present flow | 0.27 [0.18, 0.37] | 0.46 | 0.04 | 0.08 | 0.15 | 0.95 | 4.07 | 0.37 |
| **Residual flow** | **0.31** [0.22, 0.41] | 0.47 | 0.07 | 0.08 | 0.06 | **0.95** | 3.60 | 0.45 |
| Residual flow, last step | 0.31 | 0.47 | 0.07 | 0.08 | 0.06 | 0.88 | 3.52 | 0.47 |
| Present flow, strength 0.5 | 0.35 [0.25, 0.46] | 0.50 | 0.06 | 0.06 | 0.03 | 0.88 | 2.78 | 0.59 |
| Residual flow, strength 0.5 | 0.41 [0.31, 0.52] | 0.42 | 0.07 | 0.08 | 0.02 | 0.85 | 2.32 | 0.69 |
| Random residual, same angle | 0.24 [0.17, 0.33] | 0.34 | 0.07 | 0.05 | 0.29 | 0.92 | 4.07 | 0.37 |
| Draws by similarity to the map | 0.28 [0.20, 0.37] | 0.54 | 0.10 | 0.04 | 0.03 | 0.90 | 3.63 | 0.44 |
| Linear map alone, one answer | 0.40 [0.28, 0.52] | 0.43 | 0.10 | 0.07 | 0 | 0.40 | 1 | 1 |
| *After the key:* **exact codes of listed kinds** | **0.45** [0.36, 0.54] | | | | | **1.72** [1.38, 2.08] | | |
| Listed names, control of the readers | 0.95 | | | | | | | |

| Difference | Valid | Different valid kinds |
|---|---:|---:|
| **Residual − present flow** | +0.04 [−0.05, 0.13] | 0.00 [−0.30, 0.30] |
| Residual − random residual | +0.07 [0.01, 0.14] | +0.03 [−0.23, 0.32] |
| Residual − draws by similarity | +0.03 [−0.04, 0.10] | +0.05 |
| Residual − linear map alone | −0.09 [−0.19, 0.01] | +0.55 |
| Residual, strength 0.5 − residual | +0.10 [0.04, 0.16] | −0.10 [−0.32, 0.10] |
| Exact codes − residual | +0.13 [0.03, 0.24] | +0.75 [0.37, 1.13] |
| Exact codes − residual, strength 0.5 | +0.04 [−0.07, 0.14] | +0.87 [0.53, 1.22] |

- The residual flow gives fewer unrelated answers: −0.09 [−0.16, −0.03]. It does not turn them into more valid kinds with certainty.
- Categories without any valid answer: present 32, residual 28, residual at strength 0.5 26, similarity 28 of 60. Two or more different valid kinds: 15, 15, 13, 15.
- **Strength 0.5 is no gain in variety.** It is more often valid because it stays near the map's one answer. Different kinds fall from 3.60 to 2.32. The strengths were fixed before the run, but this comparison is not part of the verdict.
- The verdict does not depend on the saturation: both flows met the same judgment. But the saturation makes a real difference harder to see.

## Near and far categories, trained and new kinds

| | Near (30) | Far (30) |
|---|---:|---:|
| Valid, present flow | 0.36 | 0.19 |
| Valid, residual flow | 0.35 | 0.28 |
| Difference | −0.01 [−0.14, 0.11] | +0.09 [−0.04, 0.23] |
| Unrelated, difference | | −0.15 [−0.28, −0.05] |
| Valid, linear map alone | 0.47 | 0.33 |
| Valid, exact codes | 0.47 | 0.43 |

| | Present flow | Residual flow |
|---|---:|---:|
| Answers that name a kind from the training text | 0.91 | 0.77 |
| Valid answers that name a kind without any training prompt | 0.01 | 0.10 |

The difference in the last row is +0.09 [0.04, 0.16]. The linear map alone has 0.13, so the point brings these kinds, not the learned way. That a clean code of such a kind lies nearest does not prove that the selector formed this kind.

## What residual learning changed

With unlimited data and a perfect network, both flows learn the same distribution. The new target is a **change of coordinates**: the point is a fixed function of the input. With limited data it is a **bias**, and the run shows what the bias does:

| 32 answers for each category | Training | Near | Far |
|---|---:|---:|---:|
| Own category first, present flow | 0.89 | 0.73 | 0.39 |
| Own category first, residual flow | 0.91 | 0.81 | 0.47 |
| Own category first, map alone | 0.91 | 0.82 | 0.47 |
| Angle to the point, present / residual, degrees | 58 / 58 | 57 / 48 | 66 / 46 |
| Angle of real listed kinds to the point, degrees | 64 | 63 | 69 |
| Length of the deviation, residual flow | 0.96 | 0.81 | 0.78 |
| Its radial / tangential part | −0.47 / 0.84 | −0.33 / 0.74 | −0.31 / 0.72 |
| **Cosine with the way to the best listed kind:** present flow | 0.35 | 0.16 | 0.11 |
| Residual flow | 0.30 | 0.05 | 0.04 |
| Random residual | 0.06 | 0.04 | 0.03 |
| Median nearest against next distance, both | 0.97 to 0.98 | 0.97 to 0.98 | 0.97 to 0.98 |

- **The location comes from the map.** The residual flow keeps the map's region and is safer in far categories.
- **The direction does not transfer.** On training categories the residual flow points toward listed kinds. On unseen ones, its direction is hardly better than a random one. It makes the way shorter instead. This explains fewer unrelated answers without more valid kinds.
- **Neither flow commits to one kind**, also not on training categories. Listed and clear there: 1.9% (present) and 0.5% (residual). Exact codes reach 29%.
- The points of training prompts are about as far from the real kinds as those of new prompts (52 against 55 and 64 degrees; 43 with the own category in the map). No strong leak is visible. Far categories lie farther out than anything in training.
- After the reader, 45 to 63% of the answers keep the kind of the code. Exact kinds pass the reader: right and clear in 0.985 (trained) and 0.85 (dev).

**Checkpoints.** Best step: 16,000 (present) and 12,000 (residual). For the present flow, best and last are therefore the same. During training, the location on dev categories rises for the present flow (0.45 to 0.72) and stays flat for the residual flow (0.80 to 0.78). Clear answers stay near zero for both at every look. The training loss still falls at the end.

## The judgment saturates

300 exact codes of listed kinds, up to 5 for each of the 60 categories, judged and read like the answers of the selectors:

| | |
|---|---:|
| The nearest clean code belongs to the same kind | 19% |
| It belongs to a valid kind | 45% |
| Valid where the nearest code is clear (ratio up to 0.75) | 54 of 58 |
| Valid where it is not clear | 81 of 242 |

The code is not the problem in this place. Where another code of the same kind exists, it is found in 91 to 98% ([comparison](krea2-selector-comparison.md)). **The missing part is the inventory:** many kinds were stored after one prompt only, and that code cannot count for this prompt.

This also applies to earlier readings of selector codes with clean stored kinds. Their order remains a fair comparison under one judgment. Their absolute valid shares are too low by an unknown amount, and they are no share of 100%.

## Where the failure lies

| Possible cause | Evidence | Status |
|---|---|---|
| **Measurement** | Exact codes reach 45% | **Shown.** Must be repaired before a further comparison |
| **Representation** | Exact codes identify the kind if a second code exists. They are clear in only 19% here | The code can carry a kind. Whether it does so for all kinds is hidden by the inventory |
| **Commitment (objective or optimization)** | Clear in at most 2% on *training* categories, exact codes 29% | **Supported.** Cause open: too little training, averages between kinds, or traces of the prompt in the targets |
| **Generalization of the direction** | Cosine 0.30 in training, 0.05 on unseen categories | **Supported**, for this training size |
| **Sampling** | Shorter ways give more valid answers, but not more kinds. Longer ways (1.5) are worse | Not the main cause |
| **Coverage of kinds in training** | The residual flow names never-trained kinds in 23% of its answers | No hard barrier. Not isolated |
| **Geometry** | Answers of the residual flow stop too near to the point in unseen categories | Consequence of the uncertain direction |

**This is no evidence that new training text is needed.** Commitment already fails on the present text, and the measurement hides a part of the result.

## Recommended next experiment

**Read every stored kind once after one neutral prompt, and judge the saved flows again.** No training and no images.

It gives each of the 13,754 kinds outside the reserved categories one code without a category. Every kind is then available to the judgment, and no code carries the tested prompt.

| Outcome | Next |
|---|---|
| Exact codes do **not** find their own kind in at least 80% | The code depends too much on its prompt. Repair the representation before any selector |
| They do, and the flows still lie between kinds | Commitment is the cause. Train on the neutral codes as targets, so that the prompt's trace is not learned |
| They do, and a flow is clear and valid clearly more often than the draws around the map | The earlier judgment hid the gain. Images with this flow |

The same codes serve as judge and as possible training targets. Whole names of this number were scored in about 2.5 GPU minutes with loading ([whole-name test](krea2-whole-name.md)), so a limit of 5 minutes is realistic. Whole-name likelihood stays a possible helper for ranking, not tested here.

## Limits

- One training seed. The categories were used before.
- The control with exact codes was added after the key was opened. Its reader had no information about the source, and repeated 231 of 236 earlier judgments.
- The readers are language models. Those of the main table may know the background of the project. They repeated 209 of 219 earlier judgments.
- Listed kinds are incomplete, so "listed" is a lower bound for valid.
- Nothing here says what an image shows.

## Reproduce

`python -m semantic_expansion.slots.residual train --base ... --widths ...`, then `draw`, `judge` and `exact`. `exact.json` holds the rows of "perfect choice" (seeds 0 to 4, the 60 categories) from the answers of the [selector comparison](krea2-selector-comparison.md). `blind-exact.txt` holds its pairs that were not read before, mixed with up to 4 known pairs for each category. Values for each category, letters and keys: [`results/krea2-residual-selector/`](../../results/krea2-residual-selector/). Both flows and the reader are kept outside the repository.
