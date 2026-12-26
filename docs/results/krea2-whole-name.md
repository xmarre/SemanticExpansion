# Whole-name likelihood: better than the first token, but no usable teacher by the fixed rule

**Verdict of the fixed rule: no usable teacher.** With the same 300 candidates and the same width, the corrected likelihood of the whole name chooses a valid kind in 37% of its draws. The limit was 50%. It beats the first token (22%) and the even draw (2%). For the valid share, a gain over draws around the linear map (29%) is not shown: +0.08 [0.00, 0.15], where the interval had to lie above 0.

**The attainable maximum is not known.** The candidates were trained kinds only. Only sampled candidates were read, about 26 names for each category with the controls, not all 300. In 9 of 60 categories no sampled candidate was valid. This does not show that these pools hold none. All sources share the same pools, so the order of the sources does not depend on this.

[Protocol](../experiments/krea2-whole-name.md), fixed before any score. 155 s of GPU time with loading, of 5 minutes. No training, no images. 25 unseen categories stay unread.

## Choices from the same 300 candidates

60 unseen categories, 5 draws each. Mean over categories, 95% interval over categories. All sources but the marked ones have an effective width of 10 kinds.

| Source | Valid | Sibling | Contradiction | Associated | Unrelated | Different valid kinds in 5 draws |
|---|---:|---:|---:|---:|---:|---:|
| **Whole name, corrected (primary)** | **0.37** [0.29, 0.45] | 0.39 | 0.05 | 0.12 | 0.07 | **1.33** |
| First token, corrected | 0.22 [0.16, 0.29] | 0.39 | 0.06 | 0.18 | 0.15 | 0.88 |
| Similarity to the linear map | 0.29 [0.21, 0.38] | 0.47 | 0.10 | 0.06 | 0.07 | 0.87 |
| Even draw (width 300) | 0.02 [0.00, 0.03] | 0.42 | 0.07 | 0.04 | 0.45 | 0.08 |
| *Exploratory:* whole name, raw | 0.36 [0.27, 0.45] | 0.28 | 0.06 | 0.23 | 0.08 | 1.03 |
| *Exploratory:* raw, for each token | 0.30 [0.22, 0.39] | 0.38 | 0.06 | 0.14 | 0.12 | 0.85 |
| *Exploratory:* corrected, for each token | 0.23 [0.15, 0.32] | 0.34 | 0.06 | 0.26 | 0.12 | 0.72 |
| *Exploratory:* corrected, natural weight (width 98) | 0.13 [0.09, 0.18] | 0.50 | 0.07 | 0.14 | 0.16 | 0.65 |
| Nearest to the linear map, one answer | 0.40 [0.28, 0.52] | 0.40 | 0.10 | 0.07 | 0.03 | 0.40 |
| Listed kind, control of the reading | 0.98 | 0 | 0 | 0.02 | 0 | |

| Whole name, corrected, minus | Valid | Different valid kinds |
|---|---:|---:|
| Even draw | +0.35 [0.27, 0.44] | +1.25 [0.95, 1.55] |
| First token | +0.15 [0.08, 0.21] | +0.45 [0.18, 0.72] |
| **Similarity to the linear map** | +0.08 [0.00, 0.15] | **+0.47** [0.22, 0.72] |
| Whole name, raw | +0.01 [−0.07, 0.10] | +0.30 [0.03, 0.58] |

## What each step adds

1. **Restricting the candidates** removes most unrelated kinds, but does not choose. An even draw from the 300 is valid in 2%. The earlier 8% of the first token came from another width and all trained kinds, so the two cannot be subtracted.
2. **The whole name instead of the first token** gives +15 points at the same width. Fragments of names were a real cause of the earlier failure, but not the only one.
3. **The weight** matters as much as the score. The same score with its natural weight is spread over 98 of 300 kinds and gives 13% instead of 37%. So the earlier teacher also suffered from its weight.
4. **Against the linear map**, the gain lies in the variety of valid kinds. A gain in the valid share is suggested, not shown.

## Does the correction raise rare names?

Yes. The draws of the corrected score lie at rank 0.35 of the usual likelihood (0 rare, 1 common), those of the raw score at 0.83. Its rare draws are less often valid: 30% in the rare third (164 draws), 59% in the common third (56 draws). Over all draws, the corrected and the raw score are equally valid. The correction gives more different valid kinds, the raw score more associated things (23% against 12%).

Dividing by the number of tokens does not help. It turns the corrected score toward one-token names (62% of the weight, 5% before) and lowers its valid share to 23%.

Valid share of the primary source by tokens: 75% of 16 draws with one token, 36% of 152 with two, 29% of 84 with three, 42% of 48 with four or more. The groups mix categories, so this shows no clear effect of length.

## After the key was opened

- **What is known about the valid candidates in the pools of 300:**

| | Value | What it says |
|---|---|---|
| Listed kinds in the complete pool | 1.35 for each category on average | Known for all 300, but the lists are incomplete |
| Valid among the sampled candidates | 0 in 9 categories, 1 to 4 in 30, 5 or more in 21, median 2 | **Lower bound** for each pool |
| Even draw, 5 for each category | 5 of 300 draws valid, 1.7% [0.3, 3.3] | Unbiased for the mean of all pools: about 5 valid in 300, with a range of 1 to 10. No value for a single category |
| All other candidates | Not read | **Unknown** |
| Highest valid share at width 10 | At least 0.72 with the kinds that were found | Lower bound of the maximum. The true maximum is not measured |

- So the limit of 0.5 lay below a level that was attainable with the found kinds alone. Missing candidates do not explain the failed verdict by themselves.
- **Ranking within the read candidates (51 categories), valid above not valid:** whole name corrected 0.83, raw 0.78, linear map 0.72, first token 0.70. Corrected minus linear map: +0.10 [0.05, 0.16]. Exploratory, and the candidates that were read were chosen by the sources themselves.
- The two readers repeated 106 of 111 earlier judgments on valid or not.

## Consequences

- **The encoder holds a finer relation than the linear map shows**, once whole names are compared. This supports the view that the information is there and that the readout is the weak part. It does not show where a learned module should read it.
- **A likelihood teacher as the only source of targets is not the next step.** For training prompts, the lists already give targets that were read as valid in 98% (39 of 40). The best teacher here reaches 37% on unseen prompts. Its value on training prompts was not measured.
- **Whether trained kinds suffice for unseen categories is open.** Valid trained candidates seem to be rare among the 300 nearest (about 5 on average), but the pools were not read completely. An evaluation against all stored kinds avoids the question.
- **Whole-name likelihood stays a possible helper, not a source of targets.** It finds more different valid kinds than draws around the linear map. It could rank kinds that are already known to be valid, weight the kinds inside a training list, or separate difficult neighbors. None of these uses was tested.
- **The linear map is the best starting point so far.** Simple draws around it (29%, trained kinds only) are at least comparable to the present flow in the earlier reading (22%, all kinds). Different candidates, so this is no direct comparison.

## Recommended next experiment

**A selector that learns the deviation from the linear map.** The same flow as before, but it starts at the linear map's point and learns the way from there to one listed kind. The code stays continuous. The earlier selector after the linear map had a coarse codebook that destroyed the kinds, so it did not test this idea.

- **Two arms, matched:** the present flow, and the flow on the deviation. Same start, steps, prompts, noise and lists. For training prompts, the linear map must come from other categories, else the deviation is too small in training.
- **Control without training:** draws around the linear map with the same spread.
- **Reading:** categories that were already used, all stored kinds, valid share *and* different valid kinds. The 25 reserved categories stay unread.

| Outcome | Next |
|---|---|
| More valid kinds than the flow *and* than the draws around the map, no fewer different ones | Images with this selector |
| Better than the flow only | The map does the work. A cheaper selector around it suffices |
| Not better than the flow | Locate the cause first: representation, optimization, sampling, coverage of the training kinds, geometry or generalization |

GPU time by the measured speed of the earlier arms: about 3.5 minutes, limit 5. [Protocol](../experiments/krea2-residual-selector.md), [result](krea2-residual-selector.md).

## Limits

- Two readings by one language model, one for each half of the categories. They may know the background of the project. One of them was generous at borders, such as helmets as hats.
- One width was tested. The order of the sources can differ at another one.
- The categories were used in earlier readings.
- The check of the scores: 24 names, mean difference to the plain way 0.06, largest 0.30, rank correlation 0.999. The differences come from half precision and are small against the spread of the scores.

## Reproduce

`python -m semantic_expansion.slots.whole_name pools --base ... --widths ...`, `score --text-encoder ... --tokenizer ...`, then `draw` and `judge`. Scores, key, letters and values: [`results/krea2-whole-name/`](../../results/krea2-whole-name/). The scores of single tokens were kept outside the repository because of their size.
