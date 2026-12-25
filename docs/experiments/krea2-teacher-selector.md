# Protocol: the encoder's own output as a teacher for the flow selector

**Status: gate done and [failed](../../results/krea2-teacher-selector/gate.json), so nothing trained. The addition at the end was fixed after the gate and before its own reading. Exploratory.** Code: `semantic_expansion/slots/teacher_selector.py`. Stored states only: no images, no new text, no encoder pass. The gate runs on the CPU. The two trainings follow only after a passed gate, at most 5 GPU minutes together, loading and evaluation included.

The frozen encoder's next-token output ranks valid kinds above related wrong ones better than a linear map to the code space does (0.70 against 0.51, [relation test](../results/krea2-relation-test.md)). Two questions follow. Can a code carry this relation? Does a selector choose better kinds if the encoder's output weights its training targets?

**The teacher exists in training only.** The selector maps an expectation and noise to a code. It sees no vocabulary, no name and no teacher when it is used.

## The teacher

- **Value of a kind for a prompt:** log probability of the first token of its name after `<prompt>, specifically a`, minus the log of the mean probability of this token. This is the correction of the relation test. One change: the mean runs over the 1,024 *training* categories and the prompt itself, not over all categories. So no evaluation prompt influences the teacher of a training prompt.
- **Eligible:** a kind whose value is above 0. The prompt makes it more likely than an average prompt does.
- **Weight:** the factor itself, exp(value). It is not the probability. A kind that is likely after every prompt gains nothing, so the frequency of a word has no direct influence. No temperature, no other form is tried.
- **Correction for shared first tokens, fixed before any value was seen:** kinds with the same first token divide its weight equally. Otherwise a token with 50 names would count 50 times.
- The remaining limit: the first token stands for the whole name. Kinds that share it get the same score, right or wrong.

## Gate, CPU

**Material:** the read pairs of the relation test, categories in which both the encoder's output and codes can judge (74). Valid kinds: listed, or read as valid. Wrong kinds: siblings, contradictions, associated things. A wrong kind that shares its first token with a valid one is left out, as before.

**Tested point:** the mean code of all stored kinds, weighted by the teacher. A code that was read after the judged prompt never enters: not in the mean, and not as a judged code. **Value:** share of pairs (valid, wrong) in which the valid kind lies closer to the point. Mean over categories, 95% interval over categories.

| Result | Verdict |
|---|---|
| Teacher at least 0.65, **and** the interval of teacher minus linear map above 0 | **Passed.** Both trainings run |
| Else | **Failed**, with the condition that failed. No training |

A failure limits this weighted mean. It does not show that the code space cannot carry the relation. A mean may lose what a single draw keeps.

**Diagnostics. They never replace the gate:**

- **Judged pair left out.** For each pair, both kinds leave the mean and the other weights fill up to one. A value near the gate's means that the surrounding kinds carry the relation. A value near 0.5 means that the point only repeats the scores of the judged kinds.
- The teacher with trained kinds only, which is what the training uses. The teacher without the correction for shared tokens. Teacher and linear map without the direction that all codes share. The first tokens alone, without a code.

## What the teacher teaches, reported before the training

- Share of kinds with a shared first token, number of different scores for each kind, largest group.
- Weight on first tokens of several kinds and of ten or more kinds, with and without the correction.
- Entropy, effective number of kinds and of first tokens, largest share, share of the ten largest.
- Weight on the listed kinds, and which kinds dominate over all training prompts.
- **Explicit constraints:** for the narrower requests of the training text (*a dog breed bred to hunt game*), does the teacher rank the kinds that fit above the other kinds of the category? The same with the whole category as the prompt is the control.

These values do not change the weights.

## Training

| | Listed kinds | Teacher |
|---|---|---|
| Selector, start, steps, batches of prompts, noise, optimizer | same | same |
| Reader and its training | same | same |
| Choice of the checkpoint on dev categories | same rule | same rule |
| **Kinds that a prompt can get** | its list, evenly | **all trained kinds**, by the weights |
| Stored code of a drawn kind | the row of the list, often read after this prompt | any trained row of the kind |

**Support and weights change together.** The comparison judges the complete intervention. It cannot say which of the two causes a difference. Before the training, exact kinds must pass the path behind the selector (at least 0.70 right and clear for trained names and 0.60 for dev names), else the run stops. The best and the last checkpoint of both arms are kept and both are judged. The run stops before its limit of 4.75 minutes.

## What counts as unseen

The teacher weights only kinds that the training lists already hold, and no withheld name. So both arms see the same set of identities, and "never trained" means the same for both: no code of this kind in any fitted part.

| Group | In this comparison |
|---|---|
| Never seen in fitting | Withheld kinds and kinds of evaluation categories that no training list holds |
| In the teacher's supervision | Trained kinds only |
| Never in an original training list | None in either arm's targets |
| Known kind in a new category | Reported as "listed" and "trained" |
| Unseen kind in an unseen category | Reported as "listed and never trained" |

No teacher value of a dev, near or far prompt enters the training.

## Evaluation

**Automatic, all 41 dev, 70 near and 87 far categories, 32 seeds, before and after the reader, codes read after the tested prompt left out:** place of the category among all categories (localization), share of listed kinds, number and effective number of different kinds, share of the most frequent kind, nearest and next distance (clarity), share of trained kinds, most frequent answers over all categories. The controls are the linear map, a copy from similar contexts and the prompt of another category.

**Blind reading, primary:** 25 unseen categories (5 near, 20 far) that no reading of kinds and no picture used so far. They did enter earlier averages, so the comparison stays exploratory. For each arm the nearest kinds of the first 12 seeds, before and after the reader. The pairs of category and kind are read without the arm, one letter each: valid, sibling, contradiction of a word, five kinds of association, unrelated. A few listed kinds stand among them as a control of the reading. The letters are published before the key is used. The reader is a language model without access to the key. It may know the background of the project.

**Verdict,** by the code before the reader and the best dev checkpoint, paired over categories:

| Teacher minus lists | Verdict | Next |
|---|---|---|
| Interval of the valid share above 0, effective number of valid kinds at least 90% of the lists' | **More valid kinds** | Images of the new selector |
| Interval above 0, fewer kinds | **More valid answers, but fewer kinds.** Not sufficient | Flatter teacher before any image |
| Interval below 0 | **Worse** | Locate the cause, see below |
| Else | **No difference shown** | Locate the cause, see below |

If the teacher does not help, these causes must be told apart before another experiment: first-token scoring, the kinds it can choose from, the geometry of the codes, a narrow teacher, too few steps, the form of the selector. One negative comparison does not show that supervision is irrelevant.

## Limits

One training seed. 25 categories can show a difference of about 0.1 or more, not a small one. The nearest stored kind is not what an image shows. The reader behind the selector was tested with exact codes only, not with unclear ones.

## Addition after the gate: are the teacher's own choices valid?

The gate failed at 0.633 of 0.65. The median weight of the teacher on listed kinds is only 12%. The remaining 88% lie on kinds that no one has read for these prompts. If most of them are wrong, a selector that copies the teacher perfectly is still wrong. This limit is independent of the code space, so it is measured without any code. It changes no verdict and starts no training.

- **Drawn:** 3 kinds of the teacher, by its fixed weights, for 60 unseen categories (30 near, 30 far) of the earlier reading of relations and for 40 training categories. Trained kinds only, as in the planned training. Stored states, CPU.
- **Mixed with them:** for the unseen categories 3 answers of the present flow and the answer of the linear map, both as nearest stored kind of the code, and one listed kind for every category as the control of the reading. The pairs show no arm. One new reading judges all, with the same letters. The letters are published before the key is used.
- **Primary value:** share of valid kinds in the unseen categories, mean over categories, 95% interval over categories.

| Result | Verdict | Meaning |
|---|---|---|
| Teacher minus flow has its interval above 0, and the teacher reaches 0.5 | **A better source than the present selector** | The first token suffices as supervision. The code or the mean is the weak part |
| Interval above 0, teacher from 1/3 to 0.5 | **Better, but mostly not valid** | Usable only with a better score of the whole name or together with the lists |
| Else | **Too noisy** | A teacher needs the whole name before any training |

The flow and the linear map choose from all stored kinds, the teacher from trained kinds only. This favors neither side clearly, but the comparison is one of sources, not of methods.
