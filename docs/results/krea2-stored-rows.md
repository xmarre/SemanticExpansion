# Fixed internal rows make the choice more valid, heat makes it wider, and the own default is the missing part

**Result. The fixed verdict against heat is *inconclusive* for the number of kinds: 3.04 against 3.38, difference −0.35 [−0.73, +0.02]. The two do different things.** Stored rows of one name-free sentence raise validity by 9 points and double the narrow categories. Heat widens categories that are already broad and costs 7 points of validity. **Best arm: stored rows, with the encoder's own default excluded in half of the seeds. It gives 3.87 kinds at 83% valid, against 2.65 at 76% for the ordinary request.**

One run of the frozen encoder, 87 s of 120 s with loading, all arms complete. No images, no training. 100 fresh open categories, 30 with a condition, 20 fixed identities. Protocol, fixed before the run: [stored rows](../experiments/krea2-stored-rows.md).

## 1. Kinds and validity

Effective valid visual kinds in 16 seeds, and share of valid answers.

| Arm | Open, 100 | Narrow, 28 | Not narrow, 72 | Condition, 30 |
|---|---:|---:|---:|---:|
| Ordinary | 2.65, 76% | 1.03, 69% | 3.28, 79% | 2.42, 62% |
| Neutral stored rows | 2.01, 69% | 1.02, 69% | | 1.94, 54% |
| Hotter, same gate (T = 10) | 3.21, 73% | 1.27, 68% | 3.96, 75% | 2.59, 55% |
| **Hotter, wider gate (T = 2.5, main heat arm)** | 3.38, 70% | 1.66, 68% | 4.05, 71% | 2.53, 50% |
| **Wish as stored rows** | 3.04, **85%** | 2.11, 81% | 3.40, 87% | 2.64, 62% |
| Ordinary, half default excluded | 3.29, 74% | 2.26, 69% | 3.69, 76% | 2.92, 58% |
| **Stored rows, half default excluded** | **3.87, 83%** | **3.24, 79%** | 4.11, 85% | 3.02, 55% |

| Fixed verdict | Open | Narrow | Condition |
|---|---|---|---|
| Rows against main heat arm | **inconclusive** | inconclusive | inconclusive |
| Rows against neutral rows | rows better, +1.02 [+0.65, +1.42] | rows better | rows better |
| Rows against ordinary | rows better, +0.39 [+0.08, +0.69] | rows better, +1.08 [+0.61, +1.56] | inconclusive |
| Rows added to half exclusion | better, +0.58 [+0.26, +0.89] | better, +0.98 [+0.46, +1.51] | inconclusive |

*Inconclusive* is no evidence that both are equal. The validity difference between rows and heat is certain: +16 points [+12, +20].

**Exploratory, not among the fixed verdicts:**

- **Rows with half exclusion against the main heat arm:** +0.49 [+0.06, +0.86] kinds and +14 points of validity. In narrow categories +1.58 [+0.91, +2.19].
- **In categories that are not narrow, heat gives more kinds than the rows alone:** 0.65 more [0.20, 1.12], at 17 points less validity.
- The rows sometimes replace one favorite by another: in 19% of the open categories another kind takes at least half of the seeds (ordinary 4%), for example *Sourdough* for *a bread*.

## 2. Heat was matched on development categories

- With the 1% gate, no temperature up to 10 reaches the variety of the rows (7.5 against 8.9 different texts). Only the 0.1% gate does, at T = 2.5. The main heat arm therefore also has a wider gate.
- On the fresh categories the match was too generous for heat: 8.9 different texts against 7.1. The arm with the same gate is closer, with 7.4 texts, 3.21 kinds and 73% valid.

## 3. Moving and caching the sentence

| Change | First token, total variation | Kinds, open | Valid |
|---|---:|---:|---:|
| **Caching:** text before the subject to stored rows | 0.018 (same text in other batches: 0.012) | 0.00 [−0.07, +0.07] | −0.3 points |
| **Moving:** after the subject to before it | 0.280 | −0.20 [−0.51, +0.11] | **+6 points [+3, +9]** |

- **Stored rows reproduce the text at the same place**, with equal tokens, positions and mask. 93% of all seeds give identical tokens. The rest fits the numerical spread of the 8-bit encoder, but this share has no reference value of its own. The chosen tokens must be stored for stable repetition.
- Moving changes the request. In front, the wish is more valid. The gain in kinds is not shown to differ.
- The rows cost 17 fixed positions and no second pass.
- Any sentence in front is not harmless: the neutral one *loses* 0.64 kinds and 7 points.

## 4. Preferences at equal histories

| Open categories | Rows | Neutral rows | Excluded default |
|---|---:|---:|---:|
| Share of the first-token change that one temperature explains, at most | 41% | 24% | 35% |
| The same for later tokens | 60% | 34% | 65% |
| Best temperature for the first token, relative to the ordinary one | 1.19 | 1.12 | 1.59 |
| Same favorite first token | 57% | 65% | 13% |
| New tokens inside the gate | 2.8 | 1.5 | 3.8 |

**At least 59% of the change at the first token is no temperature.** It reorders the kinds. The estimate is generous to temperature, chosen for each history.

**The promoted alternatives are mostly valid:** 82% of 213 first tokens that the rows raise beyond any temperature lead to a valid kind, against 64% of 227 lowered ones and 70% of the different ordinary answers. Neutral rows raise tokens that are valid in only 43%. In prompts with a condition, 65% of the raised and 51% of the lowered ones are valid.

So the rows move weight from wrong and general answers to specific ones. Too general answers fall from 11% to 2%.

## 5. Conditions and fixed identities

- **Conditions:** no certain effect of the rows, +0.22 kinds [−0.55, +0.81], validity 0 points [−7, +7]. 23% break the condition (ordinary 21%). **Half exclusion alone helps:** +0.50 kinds [+0.13, +0.88] at −4 points of validity [−11, +2]. With the rows added, the gain of +0.60 [+0.05, +1.10] costs 6 points [−14, +1] and fails the 5-point limit.
- **Fixed identities lose** under every widening: 78% to 66% with the rows, 47% with half exclusion. With the user's mark as operating model, such text is never widened. This is the cost of a wrong mark.

## 6. Assessment

1. **Name-free rows are a real change of preference, but not a general replacement for heat.** They repair validity and narrow categories. The variety of broad categories needs sampling.
2. **The largest single need stays the own default.** Excluding it in half of the seeds adds +0.83 [+0.59, +1.07] kinds to the rows, −2 points of validity. It needs no inventory: the encoder writes its own strongest answer once for each prompt. But it uses a discrete identity inside, so it is not vocabulary-free.
3. **Training-free reference from now on:** stored wish, T = 2, half of the seeds with the own default excluded. It passes the rules on open categories and needs no list.
4. **An adapter is not needed yet.** A trained prefix would have to beat this reference, first on conditions, where the rows show no certain gain and a fifth of the answers break the condition in every arm.
5. **Open:** none of these answers was drawn. The [image test](krea2-enumeration-images.md) used a list and single categories, not a marked phrase inside a longer prompt.

## 7. One recommendation

**Done, see [a marked phrase in longer prompts](krea2-phrase-images.md). A small end-to-end image test, at most 30 Turbo images and 5 GPU minutes: does the reference beat the plain prompt in real images, with the rest of the prompt protected?**

| Five longer prompts, each with one marked phrase and fixed parts around it | Images |
|---|---:|
| Plain prompt, three seeds | 15 |
| Reference: marked phrase completed by the encoder's own choice, three semantic seeds | 15 |

Equal diffusion seeds, phrases by a fixed random order from categories not used here, wrong choices kept. Judged blind: different valid kinds, the fixed parts, quality.

| Outcome | Next step |
|---|---|
| More valid kinds, fixed parts kept | The reference is ready for a ComfyUI design |
| Kinds not wider in images | The plain prompt already varies more than the encoder's answers suggest, or the category pulls the image back |
| Fixed parts damaged | Protect the rows of the unmarked text first |

## Limits

- One run, one set of seeds, one encoder in 8-bit precision, one sentence, one neutral sentence.
- 5,213 answers labeled blind by independent language models and published before scoring. A second rater repeated 810: same letter 96%, valid or not 98%. On its 19 open categories both label sets agree on every sign and on which intervals cross zero.
- The narrow group comes from an ordinary arm with other seeds of the same run.

## Files

`results/krea2-stored-rows/`: run, answers, histories, labels, `score.json`, `limits.py` with exploratory values. First-token logits of seven requests (0.32 GB, sha256 `c1ddf44a57e5…`) are kept locally. Code: `semantic_expansion/slots/stored_rows.py`.
