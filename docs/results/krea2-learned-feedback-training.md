# First training of learned feedback on real states

**By the fixed rules, nothing is shown.** No category passes in any split, also not in the training categories, and no name counts as rebuilt. One of these rules could not be met by the selection at all, so its zeros say little. Behind them, the training learned a **direction** that also reaches new categories, and it does **not** produce states of single kinds. The part that rebuilds a known name already fails, so better choices alone would not help yet.

One GPU run, 14.3 of 30 min. One training seed. No images.

- Design: [learned-feedback.md](../architecture/learned-feedback.md). Protocol: [krea2-learned-feedback.md](../experiments/krea2-learned-feedback.md). Text: [amended replacement text](krea2-replacement-text-review.md).
- Code of the run: commit `33b6469`. Data: `results/krea2-learned-feedback-training/`.

## Verdict by the fixed rules

| Claim | Needs | Found | Verdict |
|---|---|---:|---|
| Rebuild a name from its own code, near, far, withheld and trained names | More than half of the categories, better than the control | 0 | **Not shown** |
| Choose kinds in trained categories | At least 50% valid of 32 seeds and 4 kinds, in more than half of 48 categories | 0 of 48 | **Not shown** |
| The same in near and far categories, all arms | The same | 0 of 48 each | **Not shown** |

### Why are all values zero?

A state counts as a kind only if its distance to the nearest kind is at most `margin` times the distance to the next one. The rule sets `margin` so that 95% of real names pass after another wording. Real names hardly change with the wording, so the limit became 0.080 for states and 0.268 for codes. The highest allowed value was 0.7.

| Test of the rule itself | Pass |
|---|---:|
| Real names after another wording | 95% |
| Real codes of trained kinds, written with the 24 levels of the selector | **2.4%** |
| Real codes of other kinds, written in the same way | **0.03%** |

- **For the selection, the rule could not be met.** Even a perfect choice, written in the selector's own code, fails it. This is a fault of the protocol: the limit was never tried on a perfect answer. The same limit also chose 24 levels, the most that were offered, and it left the choice of the temperature without a signal, so 1.0 was taken.
- **For the construction, the rule is strict but fair.** Its target is the exact state of the name, and real states pass.
- The verdicts stay as they are. **Everything below is a later description and replaces no rule.** "Nearest kind" counts every answer as the kind that is nearest, however far it is.

## Construction: the right direction, no name

| Names | Nearest state is the right name | Ratio, median | Right and ratio at most 0.5 | Reader names more than half of a category |
|---|---:|---:|---:|---:|
| Trained | 97.9% | 0.49 | 51% | 18 of 48 |
| Withheld | 90.2% | 0.72 | 13% | 2 of 41 |
| Near | 91.0% | 0.73 | 9% | 1 of 48 |
| Far | 93.4% | 0.75 | 9% | 4 of 48 |
| Near, code of another member | 1.7% | 0.72 | 0% | 0 of 48 |
| Near, random code | 0.7% | 0.98 | 0% | – |

- **The code controls the result, also for new names.** With the code of another member, the right name disappears.
- **The result is no name yet.** Distances grow with the square of a deviation: a mixture of 65% of one state and 35% of another has a ratio of about 0.29. A ratio of 0.73 is therefore farther from a name than such a mixture.
- **The encoder agrees.** The question passed its controls (it names 87.5% of real names, never a wrong target), and it reads almost no rebuilt new name. High shares of the nearest kind are no proof of identity.
- Trained names also fail in 30 of 48 categories. This is therefore not only a question of transfer.

## Selection: categories transfer, kinds do not

*The comparison in this section includes states that were read after the tested prompt. Shares of listed kinds and the reach of absent kinds are therefore upper readings: [review](../architecture/prompt-trace-review.md).*

Nearest kind behind the second pass, 48 categories of each split, 32 seeds.

| Arm | Trained: listed | Near: listed | Far: listed | Near: listed or accepted | Far: listed or accepted |
|---|---:|---:|---:|---:|---:|
| **1,024 categories (main)** | 73.2% | 27.1% | 18.5% | 57.9% | 53.5% |
| 512, equal steps | 49.0% | 22.7% | 9.6% | 51.8% | 36.9% |
| 512, equal draws for each category | 17.1% | 8.9% | 4.7% | 24.0% | 19.8% |
| Lists only | 61.4% | 26.3% | 20.9% | 53.7% | 52.0% |
| No prompt | 1.4% | 1.8% | 1.4% | 6.4% | 9.4% |
| Main, prompt of another category | 2.4% | 1.6% | 2.6% | 8.5% | 12.3% |

- **The prompt steers the choice in unseen categories and domains.** The main arm lies 25 points (near) and 16 points (far) above the prompt of another category (90% intervals 22 to 30 and 12 to 20).
- **The choice is no kind.** The chosen codes have a median ratio of 0.98: they lie almost as near to a second kind. This holds in trained categories, too (0.975).
- With 32 seeds, near categories get 10 different nearest kinds that are listed or accepted. This variety is partly variety of positions *between* kinds.

### Listed kinds alone against the member check

| Main arm | Categories with at least 50% and 4 kinds, listed alone | With the member check |
|---|---:|---:|
| Trained | 39 of 48 | 47 of 48 |
| Near | **6 of 48** | 28 of 48 |
| Far | **1 of 48** | 25 of 48 |

**The member check cannot carry this difference.** 180 random pairs of a category and a kind outside its list were read without the arm and without the answer of the encoder:

| Pairs | Right | Unsure | Wrong |
|---|---:|---:|---:|
| Accepted by the encoder (120) | 26 | 16 | 78 |
| Refused by the encoder (60) | 0 | 0 | 60 |

Only 22% of the accepted pairs are right, or 35% with the unsure ones. Examples: the wood mouse as a cave animal, glue brush as a dental instrument, the eastern honey bee as "a honey". The check had accepted 9% of wrong pairs in its calibration. The answers of a selector are neighbors of the right meaning, and these are the hard cases. **The wide values are therefore no evidence of valid choice.** The reader is a language model that read strictly, and no person checked the pairs.

A kind "outside the list" is always listed for *another* category, because the bank holds nothing else. Nothing here shows open discovery.

### Seen, related and absent kinds

Share of the listed kinds that at least one of 32 seeds reaches, main arm:

| Kinds | Near | Far |
|---|---:|---:|
| Seen in training | 36% of 97 | 25% of 68 |
| Related | 24% of 124 | 27% of 170 |
| Absent from all training text | 27% of 429 | 19% of 422 |

- The nearest kind is often one that training never held. Training kinds are preferred in near categories, but they are no condition.
- **Of the accepted answers outside the lists, most are trained kinds** (73% of the far ones). The selector repeats trained kinds near the category, and the member check accepts them.

### Words and domains

| Main arm, listed kinds | Near | Far |
|---|---:|---:|
| Last word of the category also ends a training category | 24.1% (31) | 15.0% (26) |
| New last word | 32.7% (17) | 22.6% (22) |

- **The transfer does not depend on shared last words.** Categories with a new last word are at least as good.
- No far domain carries the result. Passing categories (with the member check) come from 11 of 12 domains. Heraldry has none.

### What the encoder knew before

Reach of listed kinds in near categories: 38% for kinds that the encoder enumerates itself, 25% for kinds that it only recognizes, 2 of 8 for kinds that only the training text supports. In far categories: 26%, 20% and 2 of 10. **The choice favors what the encoder already offers.** The third group is too small for a statement. No kind has a shown image in this test, so nothing follows for the image model, and the training text is supervision from outside.

### The encoder's own words

Sampled words of the frozen encoder at the same place pass in 32 of 48 near and 33 of 48 far categories by the fixed rule, which is the member check alone. Counted by the lists, 9% and 13% of the words are right and 0 and 2 categories pass. This is no comparison with the selector: free words can be anything, but a state is always named by a listed kind.

## Did varied contexts help?

| Question | Finding |
|---|---|
| Main arm against lists only, new categories | **No difference.** Near +0.8 points (90%: −3.1 to 4.8), far −2.4 (−5.7 to 0.3) |
| The same in trained categories | +11.8 points (8.9 to 14.8) |
| Trained kinds with at least two narrower requests against none, inside the same category, all 1,024 categories, choice in codes | Reach +27 points (24 to 30). With lists only, the same kinds differ by 5 points, so most of it comes from the requests |
| Withheld kinds of trained categories | 26% with requests, 27% without. **No gain** |

Requests make *their own* kinds easier to reach. They did not teach a more general choice at 0.73 contexts for each kind. This does not show that many more contexts would fail.

## Did more categories help?

| 1,024 against 512 categories, listed kinds | Near | Far |
|---|---:|---:|
| Equal steps | +4.5 points (0.4 to 9.2) | +8.9 (6.4 to 11.6) |
| Equal draws for each category | +18.2 (14.2 to 22.6) | +13.8 (10.9 to 16.7) |

**Breadth helps, mostly in new domains.** The second comparison also doubles the steps, so it mixes both. One seed.

## The selector stores its text

| Steps of the main arm | Training loss | Dev, trained kinds | Dev, new kinds | Dev categories without a trained kind |
|---|---:|---:|---:|---:|
| 251 | 77.4 | 75.9 | 77.4 | 77.7 |
| 1,004 | 48.7 | 85.6 | 96.5 | 95.1 |
| 3,263 | 3.7 | 194.3 | 244.4 | 244.5 |
| 6,275 | 2.0 | 180.5 | 231.9 | 232.1 |

- The best weights come from 125 to 753 of up to 6,295 steps. For all four arms with a prompt this is the first look, so the best point may lie before it.
- **More training improves neither recombination nor new kinds.** Both get worse after about 250 steps, new kinds faster. The rule for the checkpoint therefore did not trade one for the other.
- The loss is a sum over 24 levels, and a uniform guess gives 99.8. Without a prompt it is 79.6, with a prompt 75.4. Exactly one kind of 10,067 would need only 9.2. Almost all of the loss is thus the exact position of single kinds, which a new context cannot predict. **The code asks for detail that only memory can give,** and stopping early leaves blurred positions.

## Run

| Part | Seconds |
|---|---:|
| Loading | 6 |
| Teacher states of 1,222 categories and 16,548 names | 36 |
| Codes, margins, levels | 8 |
| Selectors: main 61, 512 55, equal draws 30, lists only 56, no prompt 61 | 263 |
| Choice judged in codes | 16 |
| Compilation, not used | 11 |
| Constructor, 2,000 of 2,000 steps, 0.17 s each | 338 |
| Evaluation behind the second pass | 111 |
| **Program / with start of Python** | **789 / 858** |

- RTX PRO 6000 Blackwell, driver 621.40, PyTorch 2.16.0 with CUDA 13.2, Transformers 5.27.1, encoder and fusion in bfloat16. Peak 22.0 GB allocated, 38.3 GB reserved.
- The compiled layers gave gradients with a cosine of 0.993 against the plain ones. The limit is 0.999, so the plain layers ran.
- No value was infinite or undefined. Largest gradient before the cut: 4.2 in the constructor, 37 in the selectors.
- Draws of each trained kind: 640 in the main arm before the choice of the steps. The constructor saw 128,000 names, about 13 for each trained name. Its loss still fell slowly at the end (`agree` 0.34 around step 1,100, 0.29 at the end).
- Trained weights of all arms and both trainings, the constructor with its optimizer, the states and the map of the contexts are kept outside the repository.
- 15.7 min of the budget were not used. There was no second training.

## The limiting part: the code of 128 values

A closed-form rule predicts the states of a name directly from its code, without rows, without the encoder and without steps of training. It uses the same trained names and the same measures. 288 names in each group, CPU only.

| Input of the rule | New names, nearest is right (near / far) | Ratio, median (near / far) | Ratio at most 0.5 and right |
|---|---:|---:|---:|
| Code of 128 values, as in the run | 90% / 98% | 0.81 / 0.81 | 0% / 0% |
| Code of 512 values | 95% / 99% | 0.59 / 0.60 | 24% / 20% |
| Complete pooled states | 96% / 98% | 0.14 / 0.13 | 74% / 81% |
| *Constructor of the run, 128 values* | *91% / 93%* | *0.73 / 0.75* | *9% / 9%* |

- **The code tells *which* name is meant and does not hold *how* its state looks.** The checks before the training only asked for the first: the nearest code was right for all of 4,139 names.
- **The constructor is already a little better than this rule** with the same input. More steps can help trained names, but there is no sign that they can close the gap for new ones.
- The last row but one is an upper reference and no candidate: for names of one or two tokens, the pooled states already contain the answer.
- By the fixed limit of 0.080, no new name passes from 128 or 512 values, and 28% to 35% pass from the complete states. The limit is hard to reach by any prediction, so the ratios say more than this count.
- Not excluded: a better nonlinear rule for 128 values, and states that the encoder reads correctly although they are not exact. The wider code also makes the choice harder.

## Answers

1. **Do codes preserve unseen names?** Yes for the identity (nearest code right in 100%, also after another wording). No for the content that a state needs.
2. **Does the construction transfer?** Its direction does (91% and 93% nearest). Its result is no readable name, near 1 of 48 and far 4 of 48 categories. Fixed verdict: not shown.
3. **Does the selection transfer?** The right category, partly. Single kinds, no. Fixed verdict: not shown, by a rule that could not be met.
4. **Do contexts help?** They help the kinds that have them. No gain for withheld kinds or for new categories at this density.
5. **Does breadth help?** Yes, in the exploratory reading: +4.5 points near and +8.9 far at equal steps.
6. **Does it hold in a stricter membership test?** The rise above the controls does. The number of passing categories does not: 28 and 25 become 6 and 1 of 48.
7. **Does it depend on shared words?** No sign of it.
8. **Principal bottleneck.** Most likely the code of 128 values, before the selector and before the amount of text. The evidence is a closed-form rule, not a second training. Second: the selector stores exact positions and generalizes only blurred ones.
9. **Next experiment.** See below.

## Recommended next experiment

*Done. Result: [krea2-constructor-widths.md](krea2-constructor-widths.md). More input helps, but no width rebuilds unseen names by its fixed rule.*

**Can four input rows make the encoder hold a *new* name at all, if the input is rich enough?** Train the constructor alone, twice, with a code of 512 values and with the complete pooled states. Names, splits, steps (2,000), loss and evaluation stay. The constructor of this run is the third point. No selector, no new text, no images. Estimate: 14 to 18 min of GPU time, from 5.6 min for each training here. The stored states are reused.

| Result for new names | Meaning | Then |
|---|---|---|
| The rich input gives readable names, 512 values do not | The width of the code is the limit | A selector that first chooses a coarse position and then fills in the detail with the prompt as context |
| Both do | A moderate width suffices | The same selector with 512 values, then more contexts for each kind |
| None does | Four rows and this training cannot carry new kinds | Another place to feed back. No work on selector or text before that |

**Why not more contexts first?** The finding under "varied contexts" leaves this open, and it stays the next question for the *selector*. But a perfect choice of a kind would now still end in an unreadable state, so its result could not be seen.

**To fix before any run:** the limit of a clear kind must be tried on a perfect answer. It must accept known kinds that passed through the complete chain, and refuse mixtures of two kinds. The answer of the encoder's reader counts beside it.

## Limits

- One training seed, one text, 48 categories of each split. All readings by nearest kind were chosen after the first look at the zeros.
- The names of the reader are stored as counts of categories, not for each name.
- Two language models read the text and the pairs. No person did.
- No statement about images.

## Reproduce the evaluation

```
python -m semantic_expansion.slots.learned_feedback judge --out FOLDER
python -m semantic_expansion.slots.diagnosis draws --out FOLDER
python -m semantic_expansion.slots.diagnosis read --out FOLDER --margin 1.0
python -m semantic_expansion.slots.diagnosis ceiling --out FOLDER
```
