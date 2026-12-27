# Protocol: do fixed internal rows widen the choice better than more heat?

**Status: done, see the [result](../results/krea2-stored-rows.md). Fixed before the run.** Code: `semantic_expansion/slots/stored_rows.py`. Plan: `experiments/stored-rows.json`. One run of the frozen encoder, at most 2 GPU minutes with loading (the runner stops at 110 s). No images, training or downloads. The 25 reserved categories are not read.

**Question.** A sentence that wishes for variety and names no kind [widened the choice](../results/krea2-preference-shift.md). If it stands before the subject, its keys and values are the same for every prompt and can be stored once. Does this do more than a higher temperature?

**Operating model:** the user marks the phrase that may vary. Unmarked text is never widened. Open categories, categories with a condition and fixed identities are therefore reported apart. The fixed ones show the damage of a wrong mark.

## Prompts

100 open categories, 30 with a condition, from other categories, 20 fixed identities. No answer of this encoder to these categories was used before. Taken in turn over the domains in random order. **Narrow:** open categories with at most 1.5 effective kinds in an ordinary arm with *other* seeds.

## Arms

Sixteen equal seeds, sampling at every token, T = 2, gate of 1%, one name, at most eight tokens, unless stated.

| Arm | Purpose |
|---|---|
| Ordinary; ordinary with other seeds | Reference; group *narrow* |
| Ordinary, hotter | Same gate |
| Ordinary, hotter, wider gate | Gate of 0.1%, in case the first cannot reach the variety |
| **Wish as stored rows** | Main arm |
| Neutral stored rows of nearly equal length | Length and format |
| Wish before the subject, as text | **Caching:** must equal the stored rows |
| Wish after the subject, as text, same sentence | **Moving:** differs only in the place |
| Ordinary and stored rows, each with the own default excluded | Joined with the first eight seeds of the arm without exclusion: *half excluded* |

**Temperature:** chosen on 24 development categories alone, nearest to the number of different texts of the stored rows. The **main heat arm** has the same gate, unless only the wider gate comes within 5%.

**Check of the rows:** equal tokens, positions and mask. The first-token distribution as text and as rows is compared with the numerical spread of the same text in other batches.

## Preferences at equal histories

For every start of the four most frequent ordinary answers, the next-token distribution under each request. The ordinary distribution is raised to the power that comes closest (Kullback–Leibler divergence).

- **Share explained by one temperature:** a generous upper estimate, because a flatter distribution is also closer to a reordered one. Rank correlation, the favorite and new tokens inside the gate are reported beside it.
- **Raised tokens:** first tokens inside the gate that are at least twice as likely as under the best temperature, at most five. Each is completed by the strongest continuation and labeled. Lowered tokens the same way.

## Labels and verdicts

Labels as before: valid specific kind, too general, breaks a condition, no member, unreal. Without arm, published before scoring, second rater on a sample.

Main value: effective valid visual kinds. Paired differences over prompts, 95% interval, for open categories and for narrow ones.

| Verdict for each pair | Rule |
|---|---|
| First is better | Interval above zero and at most 5 points more invalid answers |
| Second is better | The same with changed roles |
| **Inconclusive** | Anything else. **This is no evidence that both are equal** |

| Rows against the main heat arm, open categories | Next step |
|---|---|
| Better, and better than neutral rows | Stored rows are the training-free baseline, and a small trained prefix is a candidate |
| Heat better | Temperature is the simpler tool |
| Inconclusive | Decide by ranking changes, validity and the arm with half exclusion, without claiming equality |
