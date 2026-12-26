# Protocol: four selectors on stored states, exploratory continuation

**Status: done. [Result](../results/krea2-selector-comparison.md).** Fixed before the first GPU step. Code: `semantic_expansion/slots/choice.py`, command `compare`. Settings: [`selector-choice.json`](../../experiments/selector-choice.json).

**This run is a separate, exploratory continuation.** The [rank test](../results/krea2-selector-choice.md) missed its gate, and its rules stopped the comparison. That verdict stays: "not better than the nearest contexts". This run does not repeat or replace it. Its limit is 11 GPU minutes with loading. The program stops at 10.5.

**It cannot confirm transfer.** The near and far categories have been read several times and have shaped this design. They serve as a screen here. A confirmation needs new categories.

## Question

Does a selector turn the category signal of the encoder's expectation into *one* clear kind for each seed? Is the reader the part that does it?

## Arms

| Arm | Input | Choice | Status |
|---|---|---|---|
| A 2×128 | Raw expectation | Two choices among 128 | Original |
| A 6×64 | Raw expectation | Six choices among 64 | Original |
| B flow | Raw expectation | Velocity to a code of 512 values | Original |
| **A 6×64 after the linear map** | Mean code that a linear map forecasts | Six choices among 64 | **Added** |

- Form, reader, training, development choice, judged categories and seeds of the original arms follow the [first protocol](krea2-selector-choice.md), part 2, unchanged. The added arm shares all of them.
- One number of steps for all arms, set from the measured speed. The fourth arm lowers it. The result states the number that three arms would have had.
- **The map never saw the category that it forecasts.** Training categories get forecasts from ten folds. Otherwise the selector would learn from better inputs than new categories give.
- Added looks at 60 and 125 steps are shown and never choose. The rank networks were best at their earliest looks.

## Controls

| Control | What it shows |
|---|---|
| Prompt of another category | Dependence on the prompt |
| **Copy:** the stored state of a kind drawn from the four nearest training contexts | Simple retrieval. It is always clear |
| Perfect choice: exact states of listed kinds | The ceiling under clean judging |
| Linear map without a choice | Localization without a selection |
| Deliberate mixtures of states of equal length: 50/50 to 80/20 | What a ratio of 0.75, 0.50 or 0.25 accepts |
| The present selector | The earlier state |

## Fixed readings

**Primary value: clean valid**, as in the first protocol. The nearest kind is listed, the ratio is at most 0.75, and no row counts that was read after the tested prompt.

1. **The original rules of part 2** decide "passes" for each arm and each way of reading.
2. **Added outcome with uncertainty.** Paired differences over categories, 95% intervals, near and far:
   - *passed:* above 25% of the perfect choice *and* above twice the other prompt in both groups, all intervals above zero;
   - *failed:* one interval lies below zero;
   - *undecided:* everything else.
3. **Against a copy**, in the same way: *better*, *worse* or *undecided*. An arm that is not better than a copy shows no use of the encoder beyond retrieval.

One training seed for each arm. **A difference between two arms is therefore no ranking of the forms**, unless it is large in near and far categories.

## Localization, selection and memory are separate

| Property | Measure |
|---|---|
| Category found | Rank of the own category among all categories of the group, from the mean code over seeds. Beside it the linear map alone |
| One kind chosen by the *selector* | Nearest kind and ratio of the **code**, before any reader |
| One kind made by the *reader* | The same for the state after the reader. An unclear code with a clear trained kind after the reader is work of the reader |
| Commitment | Valid rate and effective number of valid kinds at 0.75, 0.50 and 0.25, all ratios, beside the mixtures |
| Diversity | Distance between the codes of one prompt over seeds, effective number of kinds |
| Memory | Trained and never-trained kinds, by trained, near and far categories. Share that the 4 and 16 nearest contexts hold. Exact codes of new names. Codes between two trained kinds and between two new kinds |

**The ratio 0.75 alone never counts as proof of one kind.** In earlier measurements, mixtures of 55/45 pass it always, and mixtures of 65/35 have a median near 0.25.

## Reading

| Result | Then |
|---|---|
| Codes are clear and valid, beyond a copy | The selector chooses. Next: new categories, then images |
| Valid only with trained kinds | Useful routing among known kinds. No open-ended expansion |
| Category found, codes unclear in all arms | The draw, the geometry, the objective or the reader limits. The comparison of input, codes, readers and mixtures shows where |
| Linear-map arm finds the category better, but its codes are equally unclear | The map helps localization, not selection |
| All arms fail | A limit of these four implementations. It does not exclude this place in the encoder |

**Limits:** lists are incomplete, so an unlisted kind can still be valid. Nothing here shows what Krea 2 draws.

## Added after the run: required for later comparisons

The structured arms of this run could not pass, because no check had passed exact codes through their codebook. The program now holds the check. **It changes no result of this page**, which belongs to commit `b005366`.

1. **Complete path first** (`complete_path`). For each arm, exact codes of trained and dev names pass the codebook, the reader and the judgment. The reader trains before and alone, so its best result is known before any selector is judged. An arm below the limits (70% of trained and 60% of dev names right and clear) does not train its selector and gets no verdict.
2. **Both checkpoints.** `arms.pt` holds the look that dev chose and the last one.
3. **Localization and commitment at every look, also for trained categories** (`listed`, `valid`, `clear`). This separates too little training, a loss of transfer, and goals that compete.

A test in the image model needs the same for the rest of the path: exact codes through the reader that the selector uses, beside the exact states.
