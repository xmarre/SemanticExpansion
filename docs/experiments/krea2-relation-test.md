# Protocol: does the encoder's expectation rank valid kinds above related wrong ones?

**Status: done, [result](../results/krea2-relation-test.md). Each part was fixed before its own run, parts 2 and 3 after the part before them. Exploratory.** Code: `semantic_expansion/slots/relation_test.py`. Stored states only, CPU only, at most 10 minutes. No training of a network, no images, no new text.

The flow selector mostly moves to kinds of neighboring training lists ([reading](../architecture/relation-supervision.md), [images](../results/krea2-reader-control.md)). Either the frozen encoder's expectation already lacks the relation between prompt and kind, or it holds the relation and the selector loses it. The two cases need different work.

## Material

- 100 unseen categories (50 near, 50 far) with read pairs. **Wrong kinds:** siblings, contradictions of a word, associated things (component, accessory, occupant, environment, attribute). Unrelated kinds do not count.
- Only pairs that the flow, the copy of a training list or the control list gave. Pairs that only the linear map gave are left out, because it is the tested map.
- **Valid kinds:** the list of the category and the kinds that were read as valid.
- No code counts that was read after the tested prompt.

The flow and the copy proposed the wrong kinds. They lie near the expectation by construction, so the test is hard. The pairs were seen before this protocol, their scores were not.

## Values

Within each category: share of pairs (valid, wrong) in which the valid kind lies closer to the forecast point. Chance is 0.5. Mean over categories, 95% interval over categories.

| Point | Role |
|---|---|
| **Linear map** from the expectation to the mean code of the kinds, fitted on training categories | Test |
| Mean of the four nearest training lists | Is it more than the topic? |
| Linear map with the expectation of 20 other categories | Kinds that are close to everything |
| Mean of the *other* valid kinds of the category | Positive control: can the code space separate them at all? |
| Linear map with contrast: the target moves away from the 4 or 16 nearest training lists, by 0.25, 0.5 or 1.0 | Do negatives from the present text transfer? Dev categories choose one of the six |

## Decision, fixed

By the linear map against all related wrong kinds:

| Result | Verdict | Next |
|---|---|---|
| Positive control below 0.85 | No test | Another code space |
| At least 0.75, and lower bound above 0.65 | **The expectation holds the relation** | Change the selector and its objective |
| At most 0.60 | **It does not hold the relation** | New training text with one topic in several relations, or another wording of the prompt place |
| Else | Partly | Report by relation. The weakest relation decides the next data |

| Contrast minus linear map, unseen categories | Verdict |
|---|---|
| Interval above 0 | Contrast transfers. Negatives from the present text are worth a training |
| Interval below 0 | It harms |
| Else | No clear gain. No training with such negatives |

Siblings, contradictions and associations are reported separately. They have few categories, so they decide nothing alone. All 70 near and 87 far categories are reported against the unlisted kinds of the four nearest training lists. These kinds were not read, and some may be valid.

## Part 2: the encoder's own output

Part 1 gave no test: its positive control reached 0.68 of 0.85 ([values](../../results/krea2-relation-test/score.json)). The stored codes carry a trace of their prompt, so few valid kinds have a usable code (median 3), and 45 of 100 categories fell out. Part 2 asks the same question without codes, reader or fitted map.

- The stored expectation contains the last state of the encoder. With the token table, it gives the probability of each next token after `<prompt>, specifically a`. No layer runs, CPU only, at most 5 minutes.
- **Value of a kind:** log probability of the first token of its name after this category, minus the log of its mean probability over all categories. A kind that is likely everywhere gains nothing.
- Same pairs, same three relations, same thresholds. A wrong kind that shares its first token with a valid one is left out.
- **Positive control:** valid kinds against listed kinds of 20 other categories, at least 0.85.
- **Same source:** valid kinds that the flow or the copy proposed, as the wrong ones were. Listed names were written by a language model and partly checked against an encoder, which may favor them. "Holds the relation" also needs a lower bound above 0.5 here, else the verdict is "partly".

The first token is only a part of a name (*wool* carder bee). A failure can come from this limit.

## Part 3: both on the same kinds

Added after part 2, whose verdict is "partly" ([values](../../results/krea2-relation-test/score-tokens.json)). Parts 1 and 2 judged different categories and kinds, so their values cannot be compared. Part 3 uses only kinds that both can judge. **Value:** own output minus linear map, mean over categories, 95% interval. Above 0: the map to the code space loses relation that the encoder has. Else: not shown. It changes no earlier verdict.

## Limits

One reader made the pairs and knew the hypothesis. A linear readout that fails does not show that the encoder lacks the knowledge. The categories have informed the design and are no fresh evidence.
