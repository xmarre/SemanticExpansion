# Constructor with wider inputs

Protocol for one training campaign on stored states. Limit: 25 minutes of GPU time for loading, both trainings and evaluation. No selector training, no images, no new text.

Result: [krea2-constructor-widths.md](../results/krea2-constructor-widths.md).

## Question

The first training ([result](../results/krea2-learned-feedback-training.md)) rebuilt unseen names that are nearest to the right name in 90 to 93%, but far from it in absolute terms, and the encoder could read almost none of them. Does the input of 128 values cause this, or does the constructor with its four rows?

| Input | Values | Trained values | What it is |
| --- | --- | --- | --- |
| `128` | 128 | 5,919,232 | The stored constructor. It is judged again and not trained again. |
| `512` | 512 | 6,312,448 (+6.6%) | The same kind of code, 192 directions between and 320 inside categories. |
| `all` | 5,120 | 11,031,040 (+86%) | The complete pooled state: mean and last token state. |

`all` is an upper reference and no design. A selector could not use it: the mean and the last state of a name with one or two tokens hold its token states exactly, so its input already contains the answer. For three and more tokens, the states of single tokens are lost in the mean. Results are therefore given by token count, and names of three or more tokens decide about capacity.

## What is equal and what is not

Equal: trained names, batches and their order, length of the input noise, number of steps, learning rate, loss, four rows, start values of every layer after the first, frozen encoder, evaluation names.

Not equal, and not removable without a different design:

- The first layer has more weights and other start values. For `all`, this is most of the added capacity.
- The noise has the same length but spreads over more directions. It disturbs a wide input less.
- `128` was trained in an earlier process. Its stored weights are judged in the new process, so evaluation is equal.

An improvement of `512` (+6.6% weights) is hard to explain by capacity. An improvement of `all` alone can come from input, capacity or both.

## Limits, set on dev names before any new test result

The first limits stay, and every first verdict stays. They are reported again without change. They came from real names in another wording only, and an exact code that was written with the codebook could not pass them.

The new limits are diagnostic and not a replacement:

- **Geometry.** Negative control: states that hold 65% of one dev name and 35% of another name of the same category and length. The limit is the value that only 5% of these mixtures pass. It is usable if at least 95% of real dev names after another wording pass it and are nearest to the right name. One limit each for the ratio (nearest kind against next kind), for the distance to the intended state and for the ratio of codes.
- **Reading.** The frozen encoder must write the name. Positive control: the own words of the name as rows (at least 80% read). Negative control: rows for another name of the category (at most 10% read as the intended name). If a control fails, the reading counts as unusable.
- The limits are not moved if written codes or rebuilt states fail them.

## Measures

For each name: nearest kind, ratio, distance, cosine and relative error of the conditioning after text fusion on the scale of the image model, closing state, and the text that the encoder reads. Geometry, conditioning and reading are separate results. None of them shows that an image would be right.

Inputs: the name itself, another name of its category, a random vector, and for `128` also the exact code after the codebook. Groups: dev names (first), new names in near and far categories, withheld and seen names in training categories. The first six names of each category are those of the first evaluation. All other names of these categories are added, because names with three or more tokens are few.

Learning curves: the loss on 192 dev names and 192 trained names every 200 steps, without noise.

## Reading of the result

A width **helps** if the paired improvement over `128` has a 90% interval above zero in near and in far categories. Categories are drawn, not names. This is computed for reading, for the share of names nearest to the right name, and for each distance, and again for names of three or more tokens alone.

A width **rebuilds unseen names** if more than half of the names are read in a category, and the 90% interval of the share of such categories lies above 50%, in near and in far.

| Result | Meaning | Next |
| --- | --- | --- |
| `512` rebuilds | 128 values are too few | Compare ways to choose a wider representation. No automatic scaling of the selector. |
| Only `all` rebuilds, also at three or more tokens | The way through four rows works, the code loses too much | A representation that keeps more, before a wider selector |
| Only `all` rebuilds, and only at one or two tokens | The input held the answer | No conclusion about unseen names in general |
| None rebuilds | Input size alone is not the limit | Constructor, loss, optimization and number of names stay open. Four rows are not refuted. |

If time runs short, both trainings get their share of what is left, and the actual steps are reported. A comparison with unequal steps is marked as not matched.

## Loss of information without the GPU

From stored states and selector weights: the exact code, the code after another wording, the code written with 1 to 24 levels, and the codes that the selector chose. For each: distance to the exact code, right nearest name, ratio, and the states that a closed-form rule predicts from it. A chosen code has no single right answer, so it is compared with real codes that were written by the same codebook. The loss of the selector is also split by level, to show which levels a new context can predict at all.

## Commands

```
python -m semantic_expansion.slots.widths limits --base <first training> --out <new folder>
python -m semantic_expansion.slots.widths losses --base <first training> --out <new folder>
python -m semantic_expansion.slots.widths run    --base <first training> --out <new folder> --text-encoder ... --weights ... --tokenizer ... --minutes 24.5
python -m semantic_expansion.slots.widths read   --out <new folder>
python -m semantic_expansion.slots.widths closed --base <first training> --out <new folder>
```
