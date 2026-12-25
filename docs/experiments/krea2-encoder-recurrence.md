# Protocol: continuous feedback through the encoder's own embedding matrix

**Status: done, see the [result](../results/krea2-encoder-recurrence.md). The protocol was fixed before the run.** Code: `semantic_expansion/slots/encoder_recurrence.py`. Plan: `experiments/encoder-recurrence.json`. One run with the frozen text encoder, at most 120 s from process start to exit, loading included. The runner stops at 110 s. No training, no images, no downloads. The 25 reserved categories are neither read nor used.

**Question.** [Learned translators](../results/krea2-encoder-competition.md) do not carry the encoder's seeded choice to new kinds. Can the encoder complete its choice alone, if it reads a weighted mean of its own token embeddings? And does such a mean do more than its strongest token?

## Feedback

1. The seeded requests of the tests before: 132 unseen categories, the unchanged request and 32 seeds, same directions and strengths.
2. The final normalized state times the embedding matrix gives scores. Krea 2's encoder has one matrix for input and output. The run records its size, precision, and whether a separate output matrix was loaded.
3. Softmax at T. **The row is the weighted mean of all token embeddings**, with no filter from any data. Left out are the two end tokens, because they carry the stop, and rows of the matrix that belong to no token.
4. A mean of different directions is short. So the row gets the weighted mean length of its embeddings. A subset is also read without this step.
5. The encoder reads the row and gives the next state. At most four rows.

**T: 0.25, 1, 1.5, 2.5.** Baseline: only the strongest token at each step, which is the encoder's usual written answer. This baseline is discrete token generation and counts as that.

**Stop, without any known answer:** the rows end before the step at which an end token has the highest score, or after four. Compared with *always four rows*, and with *the length of the written answer (oracle)*. All three come from one reading, because later rows cannot change earlier ones.

## Conditioning

The rows stand behind the prompt in the image template. Saved: the 12 layers that Krea 2 reads, the fused states, the 512-value code. The written answer begins with a capital letter and without a space, unlike the stored names. So the run compares two fixed places, behind `,` and behind `, `, on 256 of the encoder's own answers in *training* categories and takes the better one for all arms.

## Does the rest of the mixture matter?

- **For all rows:** the strongest tokens *of the same soft loop* go through the same reading. The difference is the effect of all other tokens on the conditioning.
- **On 32 categories drawn before the run, for T = 1, 1.5 and 2.5:** the strongest token removed; and all *other* weights moved to random tokens, with the same concentration.
- **Recorded for each T and row:** highest weight, effective tokens by entropy and by inverse participation, cosine to the strongest token, length, chance of the end.

## Values

Answers, letters, confidence and 13,754 references of the tests before. Positive control: the exact code of the answer in its usual spelling.

- Exact, clear, **exact and clear**, both of two choices followed, direction between two choices, for confident changed choices; the same for new kinds; valid nearest kinds and different kinds over the seeds.
- For *all* seeds with a valid answer, confident or not: exact, and exact and clear, by answers of one token, two to four, more than four, shared first token, and by the mixing of the first row. Confident answers have a narrow first row by definition, so this second view is needed for the question of mixing.
- Where a kind is lost: strongest tokens against the written answer, cosine at each of the 12 layers, own answer nearest among the answers of its category before and after the 512 values.

## Verdicts, fixed

1. **T works** if *exact and clear* on confident changed choices is at least 0.20 and at least half of the strongest-token baseline.
2. **T is distributed** if the first row of these choices mixes at least 4 effective tokens (median, entropy).
3. *Distributed feedback works* if one T fulfills both. *Only feedback near one token works* if a T fulfills only the first. Otherwise no T works, and the baseline says whether the conditioning path itself carries a written answer.
4. **Other tokens add something** at T if the soft rows are better than their own strongest tokens in exact, both followed, or exact and clear (interval above 0).

## Reading

| Outcome | Next |
|---|---|
| Distributed feedback works | A small image test |
| Only near one token | The mechanism is token selection in continuous form. Its practical value is reported, its use is a decision about the project |
| The strongest token does as well as the mixture | No added value of the mixture is shown |
| The baseline fails too | The loss is in the reading behind the prompt, not in the feedback. The layers show where |
| All T fail | Holds for this construction, scaling, length and these temperatures only |

The rows and the states between them are kept. They could later teach an adapter single steps instead of a complete kind.
