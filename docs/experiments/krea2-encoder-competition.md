# Protocol: a small trained translator with a learned competition

**Status: done, see the [result](../results/krea2-encoder-competition.md). The text below is as fixed before the run.** Code: `semantic_expansion/slots/encoder_competition.py`. Plan: `experiments/encoder-competition.json`. One training run on saved states, at most 300 s from process start to exit, loading included. The runner stops at 275 s. No encoder pass, no images, no downloads, no new data. The 25 reserved categories are neither read nor used.

**Question.** [Linear maps do not follow the encoder's own choice](../results/krea2-encoder-decisions.md), although the change of the state points the right way. Is a competition missing, or only a better objective?

## Arms

All read the unchanged state (layers 32 and 35) and the change by the seed, each value in units of its spread.

| Arm | Form |
|---|---|
| **Learned memory** | a linear map, plus 8 heads. Each head compares its query with 2,048 learned directions of 64 values. A softmax with learned sharpness lets them compete, the winners write |
| **Linear map** | the same without the memory |
| *Learned memory and first token* | the same network with the embedding of the first token as one more input. Diagnosis: reads the vocabulary |

The softmax is the only nonlinear step in the network. So a difference between the first two arms belongs to the competition. The memory starts from random numbers, not from codes, names or states.

The closed-form maps of the test before stay as an independent baseline. They were fitted on all 960 categories, the new arms on 864.

## Data

The 16,276 own choices and the named requests of the test before. 10% of the categories, drawn at random, serve for development only. Each draw takes up to four *different* answers of a category with equal chance, and then one of its rows. So a repeated default counts once.

**No reference takes part in training or in any choice of a setting.** Rivals in the objective are answers of training categories only. Development uses answers of training and development categories. The 13,754 references serve for the judgment.

## Objective, equal for all arms

| Part | Weight | Rewards |
|---|---:|---|
| Right code against all answers of training categories (temperature 0.05) | 1 | the exact kind |
| Right code against answers of the same category | 0.5 | the kind against its siblings |
| Squared distance to the right code | 1 | a usable code, with the right length. Being first is not enough |
| 1 − cosine between the change of the output and the change of the right code, for pairs of different answers in one category | 0.5 | the direction of the change, which transfers to new kinds |

The same kind in another category is not a rival. Pairs come from the four drawn answers, at most six for each category and step. No list of pairs is built. The first and third part do not imply the last one: both can be low while siblings move along a wrong line.

## Equal chances

Same steps (2,500), same number of drawn examples, same AdamW, same schedule. Two learning rates and two dropout rates for *every* arm, one training each. The best setting of each arm by development score, then two more trainings with other random numbers. **Score:** mean of the share of right answers and the share of right and clear answers in development categories. The best checkpoint and the last one of every run are kept. Reported: parameters, examples, seconds, curves, and whether the best checkpoint is the last one, which would mean an unfinished training.

If time runs short, only settings that all arms have finished count, and all arms get the same number of runs.

The judged run of an arm is the one with the best development score. The others show the spread.

## Values

States, answers, letters, level of confidence and references of the tests before. 132 unseen categories and 64 training categories outside every fit, 32 seeds each. With intervals over categories and the number of categories:

- Both of two choices followed, random pairing, exact kind of a changed confident choice, valid nearest kinds, different valid kinds, codes that stay at the unchanged kind.
- **Exact and clear together**, clear alone, ratio of the nearest to the second distance (quantiles), cosine to the right code, length of the output.
- **Positive control:** the exact code of each answer on the same path.
- **Split by kind:** trained (own or named), and new (in no training or development row). Also training answers, development categories, and pairs with one first token.

## Verdicts, fixed

1. *Ready for images:* memory with at least 0.50 for both followed, 0.35 exact, and 0.20 exact and clear. The control sets the scale.
2. *The rule of the tests before*, unchanged.
3. *Competition:* memory better than the linear map if the interval of the difference lies above 0 for both followed or exact. The same for new kinds only.
4. *Objective:* linear map better than the closed form, by the same rule.
5. *First token:* reached if the lower end of both differences is above −0.10.

New nearest kinds are read blind, letters are published before any value.

## Reuse or dictionary?

Measured for the judged runs: used and unused directions, effective number for each head, highest weights, categories and kinds that share a direction, heads in common with the most similar training answer for trained and for new kinds, heads that change with the seed, share of nearest kinds that were trained. One intervention: the memory output fixed to its mean. Attention values alone show neither composition nor memorizing. The split by new kinds is the stronger evidence.

## Reading

| Outcome | Meaning |
|---|---|
| Linear map much better than the closed form | The old objective was a main fault |
| Memory better than linear, also for new kinds | The competition transfers |
| Memory better only for trained kinds | A dictionary of the training answers |
| Only the arm with the first token succeeds | Explicit first-token information helps this network. This does not show that directions of the vocabulary are necessary |
| All fail | Separate the reasons: training answers right but new ones wrong (too little variety), training answers unclear (objective or code), best checkpoint last (training too short), arms alike (single row) |

A failure does not leave recurrent feedback as the only way.
