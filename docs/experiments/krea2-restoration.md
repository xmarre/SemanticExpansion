# Can one network restore a clear kind that it never saw?

**Status: done, [result](../results/krea2-restoration.md). Fixed before the run.** Code: `semantic_expansion/slots/restore.py`. One training, at most 5 GPU minutes with loading and evaluation (the runner stops at 4.6). Stored codes only: no images, no downloads, no encoder pass. 25 reserved categories stay unread.

The saved selectors give codes [between kinds](../results/krea2-weakened-codes.md). This test asks whether the missing step, from an unclear code to one kind, can be learned without knowing prompt or category.

**Two questions, never mixed:**

- **Restoration:** a known kind was corrupted. Does the network give it back?
- **Selection:** a selector output has no hidden true kind. Does the network turn it into *some* clear, valid kind, and do different seeds still give different kinds?

## The network

27.8 million values, with the estimate of the level. **Its only input is one code.** No prompt, no category, no list. It learns the way from a corruption to a kind and follows it in 32 steps:

`state = (1 − a) · corruption + a · kind`, a from 0.1 to 1.

Corruptions, one third each: even noise, noise along differences of real codes, and the mean of 1, 2, 4 or 8 other kinds of the same category. Up to 20,000 steps of 1,024 states.

**Choices on dev categories only:** the look, and the start level (0.3, 0.45, 0.6, or the level that the network reads from the code). Criterion: listed, plus listed and clear, as mean over the selectors. The last look is reported too.

## No leakage

| Rule | Reason |
|---|---|
| Training rows come from training categories only | Unseen categories |
| Out: every kind that is stored after or listed for a dev, near or far category | Overlapping categories |
| Out: every kind that no earlier training used | Unseen kinds in known categories |
| Out: other spellings, and narrower or broader names with the same last word | Aliases by name |
| Out: every kind whose neutral code is closer than 25° to a held kind | Aliases by meaning (*fake* and *false mustache*: 16°) |

References judge answers and may hold the unseen kinds. They are no part of the network. The linear map and the flows are older and saw their own training kinds, so only the *restoration step* is free of leakage. The lists of the reserved categories are not read, so an overlap with them is not checked.

## Inputs

1. **Corrupted exact codes.** Even noise and noise along real differences, at 30, 45, 60 and 70°.
2. **Mixtures.** Two siblings (50:50, 70:30), a listed kind with a near kind outside the list (50:50, 70:30), the mean of eight siblings. No original has to be recovered. Reported: first kind, second kind, another.
3. **Saved outputs** of three flows, their random residuals and the linear anchor, 32 seeds.

**Matching:** the noise angle whose distance to the nearest reference is closest to that of the clean-code flow. **Equal distance does not make the corruption equal.** Therefore the shape is compared too: ratio, distance to the 50th nearest kind, part in the strongest 64 directions, distance to the mean code.

## Controls

Untouched, exact clean codes (does the network damage them?), best linear forecast at a level chosen on dev categories, nearest training kind.

## What counts as clear?

0.74 was the highest ratio among eight exact image controls. It was no limit, and **no image was drawn between 0.74 and 0.92.** The limit is therefore set by the whole population, by a fixed rule and before the training: **90% of the exact codes of training categories that find their own kind pass.** It counts only if at most 10% of even mixtures of two siblings pass, else 0.75 stays. All results are also given at 0.75.

Clear is a geometric property. It does not say what an image shows.

## Measures

Clarity, category validity (blind reading for 60 used unseen categories, 5 seeds), contradictions of the prompt's condition, different valid kinds, share of the most frequent kind and of the ten most frequent, share of kinds from the training, unseen kinds and categories, movement to another region (a kind outside the nearest 20 of the input), unrelated kinds.

The blind reading covers clean-code flow, its random residual, anchor and velocity flow, each with all treatments. Pairs of prompt and kind that were read earlier keep their label.

## Decision, fixed

**A. Restoration of unseen kinds** passes if, in unseen categories at the matched angle, *same kind and clear* is at least 0.10 above untouched, linear and retrieval, for one form of noise.

**B. Real outputs** pass if, for the clean-code flow or its random residual, all hold:

- valid and clear: at least 0.20 above untouched, and at least 0.10 above linear and retrieval, with intervals above 0
- valid: at most 0.05 lost. Different valid kinds of five seeds: at most 0.2 lost
- unrelated and contradictions: at most 0.05 more each
- exact codes keep at least 90% of their recognition

| Outcome | Meaning |
|---|---|
| B passes | The step improves real outputs. Next: images with full and weakened category. If only the random residual passes, it is the simpler candidate to replace the flow |
| Only A passes | It works on artificial corruption. **No reason to replace the selector.** Compare the shapes |
| Only trained kinds improve | Memory, too little support or different corruption. Read from distance to the training kinds and shapes, no further study |
| Nothing improves | This mechanism does not work |

**Without B, further conditional flows and later denoising move down the list.** Next is a choice inside the frozen encoder or image model.

**A failure counts against this mechanism with these about ten thousand kinds.** It does not show that the code space is unsuited or that a continuous choice is impossible.

## Limits

One seed, one network size, one form of training. The 60 categories were used before. Two sources can pass B, which doubles the chance of a false success.
