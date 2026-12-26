# Integrated assessment after the wide image test: the choice comes next

**Conclusion: the next experiment tests whether a generic prompt and a seed can select a kind. It does not improve the constructor.** The images do not show reconstruction as the main obstacle, and the present selector fails before the constructor is reached.

**State: part 1 of the recommended experiment ran and missed its gate narrowly, so part 2 did not run: [result](../results/krea2-selector-choice.md). A separate [exploratory comparison](../results/krea2-selector-comparison.md) followed, and no selector commits to a kind.** **Latest: [review of both phrase tests](../reviews/phrase-tests-review.md): the gain over the plain prompt holds over 12 fresh prompts (8 up, 0 down). Naming a kind is shown to work, a better choice by the encoder is not. The validity of candidates (about 60%) and random seeds are now the bottlenecks. Its corrections apply to the statements that follow. Before: [three-arm Turbo mechanism isolation](../results/krea2-phrase-isolation.md) (54/54 images, contract `2.9`, Krea 2 Turbo only — Raw removed from active roadmap): semantic selection (`pool` vs `neutral`) drives all identity diversity (`+8` A / `+7` B conditions ignored, `5/6` prompts up; `+6` A `works` / `+5` B `partly` all 4 conditions; `8/9` A & `9/9` B direct `V+transmitted`) and cuts hybrids in half (`3→1` A, `4→2` B); neutral insertion (`neutral` vs `plain`) drives all placement rescue (`7→15/18`, `+8/-0`, `p=0.0039`) with zero diversity gain (`13/18` identical to `plain`); `pool` vs `plain` replicates *works* (`+8/+8`, selection `14/18` & `13/18`, rendering `13/13` & `11/12`, `6/6` repeatable, `4/48` soft-exclusion repeats noted). Isolated ComfyUI integration reference implemented in `semantic_expansion/comfyui_ref/` ([design](comfyui-integration-design.md)); production ComfyUI untouched. Before: [six fresh open concepts](../results/krea2-phrase-fresh.md): frozen end-to-end verdict *works* from both blind raters (8 vs 2 A, 6 vs 1 B on 17 matched pairs; invariant to missing `p5.pool3`), rendering *passed* (8/10 A, 10/11 B, invariant), selection split (11/18 *failed* A, 12/18 *passed* B; pool validity 50–52%), with a placement confound and `k=0` tail leaks, audited in [mechanism, filtering & timing audit](../results/krea2-phrase-fresh-mechanism-audit.md). Before: [the ladder with an open phrase](../results/krea2-phrase-open.md): an open phrase recovers all four lost subjects and weakens one strong name. Different valid kinds with all conditions 5 against 3 for the plain prompt and 5 for the first path, conditions ignored 8 against 5 and 6. The present recommendation is a test with fresh, open concepts and a pool of 8 candidates. Before: [a ladder of exclusions with a closed phrase](../results/krea2-phrase-ladder.md): the ladder gives more kinds in images (8 against 5 for the plain prompt, conditions ignored), but the closed phrase loses the subject in 4 of 15 images. With all conditions kept 4 against 3. Before: [the choice in place of the phrase](../results/krea2-phrase-control.md): no clear help. Of six choices 1 is recognizable behind the phrase, 2 in place of it and 2 alone, so four names fail without scene and category words too. A fixed ladder of exclusions raises the kinds in text from 2.6 to 4.8. Before: [a marked phrase in longer prompts](../results/krea2-phrase-images.md): the encoder's own choice behind a marked phrase keeps the other conditions and costs 0.2 s, but adds one new kind in five prompts. Of 15 choices six are valid and new, two of them recognizable. Before: [fixed internal rows against heat](../results/krea2-stored-rows.md): stored rows of a name-free sentence raise validity and narrow categories, heat widens broad ones. The best training-free arm joins the rows with an excluded own default in half of the seeds: 3.87 effective kinds at 83% valid against 2.65 at 76%. Before: [a preference change moved to other categories](../results/krea2-preference-shift.md): the mean change of other categories widens the choice without a name (+0.32 effective kinds of 2.90), but one state holds only a part of the effect, and even the own change of a category gives little more there. The wish for variety and the excluded default add up, an interaction is not shown. Before: [images of the listed kinds](../results/krea2-enumeration-images.md): Krea 2 draws 8 to 9 of 10 valid choices that single answers mostly never give, but also draws the wrong choices clearly. Before: [one request for several kinds](../results/krea2-enumeration.md) reaches 1.97 times the valid kinds of the push. The encoder knows the kinds, and its single answer hides them behind one default. Excluding that default in half of the seeds reaches 1.58 times without a list. Both fail on conditions or fixed prompts, so the user should mark what may vary. Before: [sampling at every token](../results/krea2-every-token.md) gives 1.24 times the valid kinds of the push and is the best training-free sampler so far. In a quarter of the categories the encoder is almost sure of one answer, and its own checks do not carry. Before: [a wider first token](../results/krea2-first-choice.md) gives at most 1.2 times more valid kinds without loss of validity. A push inside the encoder shows no advantage over sampling the unchanged first token, and one first token often hides several kinds. Before: [the encoder's own choice reaches Turbo images](../results/krea2-recurrence-images.md) as well as the same answer in the prompt, without training. The choice itself is now the limit: half of the semantic seeds repeat the default. Before: [continuous feedback through the encoder's own embeddings](../results/krea2-encoder-recurrence.md) carries the encoder's choice to new kinds without training. The strongest token does this work, and the rest of the mixture adds nothing shown.  Before: [a trained translator with a learned memory](../results/krea2-encoder-competition.md) stores its training answers and does not transfer, and no arm gives clear codes. Before: [a linear map fitted on the encoder's own choices](../results/krea2-encoder-decisions.md) does not follow them either. The state holds the choice as a small lead, and a sharp competition is missing. Before: [one fixed map translates a kind that the request names](../results/krea2-encoder-translation.md), also in unseen categories, but it does not follow the encoder's own seeded choice. Before: [a known kind takes effect in the encoder](../results/krea2-encoder-sites.md) only through the rows of its name, or directly before the answer. Before: [seeded changes inside the frozen encoder](../results/krea2-encoder-choice.md) gave other confident valid kinds, and random directions did so equally well. Before: [response directions of added text rows](../results/krea2-response-directions.md) changed the scene and no main kind. Before: [the exact named image rows behind one block](../results/krea2-known-difference.md) mostly set no kind, so the choice was moved to additional text rows. Before: [seeded change inside the image transformer](../results/krea2-transformer-variation.md) changed details and no kind.** **Later image tests put conditioning integration beside selection as a primary research direction: [revised priorities](../results/krea2-attenuation-images.md#research-priorities). A test of the saved selector codes with a weakened category followed: [result](../results/krea2-weakened-codes.md). Earlier recommendation: a seeded choice inside the image transformer, [assessment](../results/krea2-restoration.md#assessment).** The text below is the assessment before that run. Its rank test had a fault, a trace of the prompt in the stored codes, which the [protocol](../experiments/krea2-selector-choice.md) corrected.

Sources: [wide image test](../results/krea2-rebuilt-states-wide.md), [forms of a selector](selector-forms.md), [objectives for rebuilt states](reconstruction-objective.md), [first training on real states](../results/krea2-learned-feedback-training.md), [constructor widths](../results/krea2-constructor-widths.md). Evidence classes: **Project** (measured with the real models), **Simulation** (artificial world), **Hypothesis**.

## Where kinds are lost

| Stage | Evidence | State |
|---|---|---|
| 1. The encoder expects suitable kinds after a generic prompt | **Project:** listed kinds are nearest in 27% (near) and 19% (far) of the answers in new categories, against 2 to 3% with another prompt | Some signal. Its limit is not known |
| 2. The selector commits to one kind | **Project:** median ratio 0.98, so its codes lie between two kinds. In new contexts it predicts little beyond the first of 24 levels | **Fails** |
| 3. The code becomes a state of the kind | **Project:** 6 of 11 images where the exact state works, 5 of 6 below the ratio 0.75. No formal verdict | Works for clear codes of known names. Needs the true token count so far |
| 4. Krea 2 draws the exact state | **Project:** 11 of 20 confirmed, 15 with probable labels | A ceiling that no selector can pass |

Stage 2 fails for almost every answer. Stage 3 fails for about half of the usable names in a sample with many hard names, and for about 30% after weighting. **Work on stage 3 cannot repair stage 2.** The state of stage 1 decides whether stage 2 can be repaired at all.

## What changed

| Earlier assumption | Now |
|---|---|
| The constructor may have failed because the test removed its closing rows or doubled a token | Refuted. 0 of 6 with its closing rows, 4 of 4 for doubled exact rows |
| A second encoder pass repairs an inexact state | Not supported for this constructor. Its states look good in every stored measure and fail in every image |
| A better distance on stored states would have seen this fault | Not for the measures tested. Plain distance, ratio and covariance forms do not separate constructor and rule for clover and robin |
| Selection needs the structured form | Not supported. **Simulation:** two levels are not better than six. A choice among combinations and a reader that sharpens the code count |
| Selection and reconstruction need two systems | They need two losses. **Simulation:** forms with one loss for both end between kinds |
| A row count must be known | A fixed count with a doubled token is harmless for exact states of two plants. Open for rebuilt states |

## A conflict that the next experiment must make visible

**A trained reader gives clear kinds from memory. The closed-form rule gives new kinds, but only from a precise code.** In the simulation no form that writes states produced a clear kind that never trained. The images show the opposite side: the rule draws unseen kinds from their own exact code.

A selector with a trained reader could therefore pass a test in new categories with a vocabulary that is stored in its weights. This is not a list at runtime, but it is also not access to everything that Krea 2 knows. **Every result must separate trained kinds, never-trained kinds and the two ways of reading.**

## Ranking

| Rank | Form of the selector | Reason |
|---|---|---|
| 1 | **A. Few combined choices, then a reader** | Most valid answers in the simulation (60 to 68%). Trains on stored states. The row count can be one more choice |
| 2 | **B. Flow over a compact code** | Finds the right place almost as often and commits less (18%). Can give modes that no level describes |
| 3 | D. Small random bottleneck and decoder | 11%. Weak guarantee for several kinds |
| 4 | C. Flow over complete states | 0.4%. Detail dominates the loss |

The numbers are from an artificial world. They order the arms and forecast nothing for the real encoder.

| Rank | Next step | Assessment |
|---|---|---|
| 1 | **Rank test, then A against B on stored states** | Addresses stages 1 and 2. Can stop the route within minutes |
| 2 | Images from a generic prompt and several seeds, with an exact arm | The real goal. Senseless before a selector gives clear codes |
| 3 | Contrast with common siblings for the direct rule | Cheap, on stored states. Addresses the known fault of the rule. Useful after step 1 |
| 4 | Objective from Krea 2 (velocity or inner responses at equal latents) | Reference for a later learned constructor. First check it on the states that already have images |

## Recommended experiment

**Question: does the frozen encoder's expectation identify the kinds of a category that never trained, and can a small selector turn it into one clear kind?**

One process on stored states. No images, no new text, no encoder pass, no downloads.

| Part | Content | Estimate |
|---|---|---:|
| 0. Check | Exact codes, written and read again, must pass the limit for trained and dev names. Failure ends the run | with loading, 2 min |
| **1. Rank test** | A small network scores expectation and code. For near and far categories: how many listed kinds are among the first *n* of all kinds, *n* = length of the list? | 1 min |
| 2. Forms | A with 2 × 128, A with 6 × 64, B. Same 512 values, contexts and reader. The present selector stands beside them | 3 to 6 min |

**About 8 minutes of GPU time, proposed limit 12.** The estimate rests on the present selector: 6,295 steps in 61 s. The list of kinds is a tool of the evaluation and never a part of the runtime.

**Controls of part 1:** the expectation of another category, a closed-form linear map, and the kinds of the nearest trained contexts. The last one shows whether a result is only a copy of a similar trained category.

**Rules, proposed for the protocol**

| Value | Success |
|---|---|
| Rank test | In near *and* far categories better than the other category's expectation and than the nearest contexts. Paired by category, 95% interval above zero. Never-trained kinds are judged separately |
| Clear and listed answer: nearest kind is in the list, ratio at most 0.75 | In near *and* far at least 25% of the draws and at least twice the control with another category's expectation |
| Several kinds | At least two effective listed kinds in the median category |
| Order | Trained contexts first. An arm that is unclear there has failed by its form or training, and says nothing about transfer |

The limits must first be tried on perfect answers and on mixtures of two kinds, as in the constructor test. The number of steps is chosen on dev categories only.

| Result | Then |
|---|---|
| Rank test fails against the other category's expectation | **The route stops.** This expectation holds no usable choice. Part 2 does not run |
| Rank test is not better than the nearest contexts | Memory of the training text. More categories come before any new form. Part 2 does not run |
| It succeeds for trained kinds only | Part 2 runs. The selector can use known kinds in new categories, no new ones. This limit is reported as a result |
| It succeeds, no form gives clear answers | Writing is the limit. The score would then be tried as a guide of the writer |
| It succeeds, and a form gives clear answers | Next proposal: images from generic prompts with several seeds, and the exact state as ceiling |

**What it cannot show:** whether Krea 2 draws the chosen kinds, how well intent is kept in an image, and stability over training seeds. Lists are incomplete, so valid kinds outside a list count as wrong. Compare with the controls, not with 100%.

**Why not only part 1?** It costs about 3 of the 8 minutes with loading. If it succeeds, the forms still have to run on the same loaded states. The fixed stop after part 1 gives the same protection.

## Requirements for a runtime selector

- Input: the original prompt, an independent semantic seed and an optional strength. Nothing else.
- The number of rows is fixed or chosen by the selector. The true token count may appear only as a marked upper reference.
- No list, no sampling of words, no identifier of a concept, no reference image.
- Strength cannot be the length of a row, because `txt_in` normalizes it.
- States behind the fusion projector have no input in ComfyUI and need a small patch of the model object.
