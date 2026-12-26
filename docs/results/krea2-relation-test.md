# The encoder's own output holds part of the relation, and the map to the code space loses it

**The frozen encoder ranks valid kinds above related wrong ones in 70% of the pairs. The linear map from the same expectation to the code space reaches 51% on the same pairs, which is chance.** The verdict of the fixed rule is *partly*: the limit was 75%.

**Status: exploratory. Stored states only, CPU only, three runs of 20, 16 and 16 seconds.** No training of a network, no images, no new text. Protocol: [krea2-relation-test.md](../experiments/krea2-relation-test.md). Parts 2 and 3 were fixed after the part before them. Data: [`results/krea2-relation-test`](../../results/krea2-relation-test).

## Question

The flow selector moves mostly to kinds of neighboring training lists instead of kinds of the category ([images](krea2-reader-control.md), [reading](../architecture/relation-supervision.md)). Does the encoder's expectation lack the relation, or does the learned path lose it?

## Result

Share of pairs in which the valid kind ranks above the wrong one, inside one category. Chance is 0.5. Mean over unseen categories and 95% interval.

**Part 1, linear map to the code space: no test.** The positive control, the mean code of the other valid kinds, reached 0.68 of the needed 0.85. The median category has only three valid kinds with a usable code, so this control is noisy. It does not show that the code space cannot separate the kinds. No contrast with the nearest training lists helped: +0.025 [−0.060, 0.116].

**Part 2, the encoder's own output, first token of each name: partly.**

| Wrong kinds | Categories | Valid kinds above them |
|---|---:|---:|
| All related | 87 | **0.70 [0.64, 0.76]** |
| Siblings | 67 | 0.73 [0.66, 0.80] |
| Associated things | 21 | 0.70 [0.58, 0.81] |
| Contradictions of a word | 10 | 0.60 [0.41, 0.78] |
| Listed kinds of other categories (positive control) | 87 | 0.91 [0.90, 0.93] |

Valid kinds that came from the same source as the wrong ones: 0.80 [0.64, 0.93], 22 categories. The listed names therefore do not explain the effect.

**Part 3, both on the same categories and kinds.**

| Pairs | Categories | Encoder's own output | Linear map | Difference |
|---|---:|---:|---:|---:|
| Read, related wrong kinds | 74 | 0.70 | 0.51 | **+0.19 [0.09, 0.29]** |
| Near, unlisted kinds of the four nearest lists | 60 | 0.75 | 0.60 | +0.14 [0.07, 0.21] |
| Far, the same | 73 | 0.82 | 0.61 | +0.20 [0.13, 0.27] |
| Dev, the same | 31 | 0.71 | 0.51 | +0.21 [0.10, 0.30] |

## What this changes

- **The frozen expectation is better than what was learned from it.** The relation is partly present before any training. More text is not the only way to it.
- **"Generalization beyond the training lists" becomes more specific.** The error arises, at least partly, in the learned step from expectation to code. Whether the map or the code space loses the relation is open, because part 1 had no valid positive control.
- Contradictions such as *harmless* are the weakest point, with 10 categories.
- The earlier [encoder test](krea2-encoder-knowledge.md) fits: after a cue, the encoder itself writes a valid kind in about half of the draws, although with few different kinds.

**This is no proposal to choose words at runtime.** The token table served as a measuring instrument. A mechanism that weighs a vocabulary at runtime is outside the goal. The encoder's own output can be a **teacher during training**: it grades every stored kind for every prompt, also kinds that no list holds.

## Limits

- The size of the difference is uncertain. The wrong kinds were picked by closeness in context or code space, which is hard for the linear map above all. The encoder's output had no part in that choice.
- First token only. Parts of names, such as *wool* carder bee, stand for the whole.
- The flow selector was not tested here, only the linear map from the same expectation.
- One reader made the pairs and knew the hypothesis. The unlisted kinds of the nearest lists were not read, and some may be valid. The categories have informed the design.

## Recommended next experiment

**Done: [result](krea2-teacher-selector.md).** The gate failed, and the teacher's own choices are mostly unrelated kinds. The proposal was:

**One bounded campaign with a gate: the encoder's own output as the teacher.**

1. **CPU, about 1 minute:** for the unseen categories, the mean code of the stored kinds, weighted by the encoder's own output. It is the missing positive control. *Gate:* it ranks valid above related wrong kinds better than the linear map (interval of the difference above 0) and reaches at least 0.65. If it fails, the code space loses the relation, and no training follows.
2. **GPU, at most 5 minutes, only after the gate:** the same flow selector, trained once on the lists and once on kinds that the teacher weights, with equal steps. Best and final checkpoints stay. *Decision:* share of valid kinds in a blind reading of categories that no earlier reading used, and the number of distinct valid kinds beside it.

| Outcome | Next |
|---|---|
| Gate fails | Another code or direct state target |
| Teacher gives more valid kinds and no fewer distinct ones | Images of the new selector |
| More valid, fewer distinct kinds | The teacher is too narrow. Flatten its weights before images |
| No gain | The selector form or the loss is the limit, not the supervision |

## Reproduce

`python -m semantic_expansion.slots.relation_test --base ... --widths ... --out score.json`, then with `--text-encoder` and `--tokenizer`, then with `--paired`. The stored states are not in the repository.
