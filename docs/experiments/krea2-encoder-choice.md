# Protocol: can a seed make the frozen encoder choose another valid kind?

**Status: done, [result](../results/krea2-encoder-choice.md). The text below was fixed before the run.** Code: `semantic_expansion/slots/encoder_choice.py`. Plan: `experiments/encoder-choice.json`. One run with the frozen text encoder of Krea 2, at most 120 s from process start to exit, loading included. The runner stops at 108 s. No training, no images, no downloads.

**Question.** Do different semantic seeds, applied as a change of one state in a middle layer, give different, valid and *confident* answers? Or do they only make the original distribution flatter?

## Request and complete answers

The request is `Category: <category>. Name one specific member of this category. Answer with the name only.` in the image template of the encoder. In [an earlier test](../results/krea2-encoder-knowledge.md) 90% of its answers were valid, but with only 2.4 effective kinds. This is the fault under study, in a form in which an answer has a clear end.

**An answer is complete.** Its probability is the product of all token probabilities and of the probability that the answer ends there. A first token alone never counts as a kind. Answers that name one kind are added up after the reading.

- **Unconditional values** use the full vocabulary. The probability of invalid answers stays in. Everything that was not scored is one separate class, "not scored".
- **Values over valid answers only** are scaled to a sum of 1 and always stand apart, with the valid share beside them.

For each category and strength, up to 40 answers are scored: the most frequent ones in an equal number of draws from every arm, plus up to 12 listed kinds. Sampling only decides which answers are scored and serves as a diagnostic baseline. It is no part of any runtime design.

## Place

The state of the last request token at the output of one layer. The next word is predicted there. Later tokens of the answer read the change through attention. Candidates are the layers 14, 18, 22 and 26 of 36.

**Choice of the layer, on 16 development categories.** The same request with the hint `The member is <kind>.` gives a state in which the answer is known. It replaces the state of the plain request. The earliest layer at which at least 50% of the kinds reach a probability of at least 0.5 is used. If none does, the best one is used and the verdict can only be "no statement" unless the control below passes.

**Control on the evaluation categories.** Eight known kinds of each category pass the same replacement, drawing, scoring, reading and counting as the arms. This tests whether the place can carry a choice and whether the measurement finds it. It is an oracle control. No arm uses these states.

## Arms, 32 semantic seeds each

| Arm | Directions |
|---|---|
| **Category directions** | 32 main directions of the states of 1,024 training categories |
| **Kind directions** | 32 main directions of differences between hinted kinds *within* one training category. 400 categories, four kinds each |
| **Random directions** | 32 random orthogonal directions with the spectrum of the first arm |

All three arms use the same coefficients for a seed. No evaluation category enters a direction. Kinds that an evaluation category lists were removed from the training kinds. The 25 reserved categories are neither read nor used.

**Evaluation:** 24 categories, 12 near and 12 far from the training set, drawn at random from those used in earlier tests. By type: 8 simple superordinate, 10 attribute-constrained, 6 explicit disjunctions. No other type is covered.

## Strength

The distance between two output distributions is the Jensen-Shannon divergence in bits (0 to 1). For each category, the mean over seeds is matched on the distribution of the next token. The target is 0.25, in a second round 0.5. If one arm does not reach it, the target falls to the highest value of the weakest arm, so the stronger arms are weakened. The divergence over complete answers is then measured separately, together with displacement, entropy and valid share. The matching must hold for complete answers: a ratio of the arm to the random arm above 1.25 permits no success, a ratio below 0.8 permits no failure.

## Two evaluations

**1. Choice of the highest answer.** For each arm: highest answer, its probability, margin to the second, class, and difference from the unchanged encoder. **Committed** means a probability of at least 0.5.

**2. Diversity of the distribution.** Expected number of different valid kinds in 32 answers, one for each seed, computed from the probabilities. Baselines: 32 answers of the unchanged encoder, and of the unchanged encoder at the temperature that has the same valid share. Temperature cannot change the highest answer, so it has no place in the first evaluation.

**Mutual information** between kind and seed is entropy of the mean distribution minus mean entropy within a seed. It is reported in full, for the part on valid kinds, and scaled over valid kinds. A confident unrelated answer also raises it, so it is no evidence alone.

## What the directions hold

At the same layer and token, the share of four differences that lies in each subspace: kinds of one category, categories, unrelated objects, two wordings of one request. Expected for random directions: 32 of 2,560, or 1.25%. Evaluation kinds enter this measurement only.

## Reading

Listed kinds count as valid. All other answers are read by category, in random order, without arm, seed, frequency or probability: valid kind, too general, related but no member, unrelated. The letters are published before any value is computed.

## Verdict

At the target of 0.25, for the category directions and for the kind directions separately. Intervals are 95% over categories, for paired differences.

| Result | Verdict |
|---|---|
| Fewer than half of the known kinds become a committed valid answer | **No statement.** Place or measurement does not carry a choice |
| Share of seeds with a committed valid answer other than the original one not clearly above random directions | **Failure** |
| Clearly above, but the arm is not matched | **No statement** |
| Clearly above and matched, **and** more different committed valid answers than random directions, at least 2 on average, **and** at least 80% of the valid share of the unchanged encoder | **Success** |
| Clearly above and matched, but one of the last three parts is missing | **Partial** |

The target of 0.5 is exploratory. Categories are processed in a random order, so a stop by time leaves a random subset. Its size is reported.

A failure counts against this layer, token, construction and strength. It does not show that the encoder cannot make an internal choice. A success does not show that the changed state gives useful conditioning for the image model, and it holds for this request, not for the bare prompt.
