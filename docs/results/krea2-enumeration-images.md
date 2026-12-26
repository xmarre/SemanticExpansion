# Krea 2 draws kinds that the encoder's single answers never give

**Result. The kinds from the encoder's own list are mostly drawn: 9 of 10 valid choices are recognizable, 8 of 10 for the second rater. At two draws, the mean rises from 0.6 to 1.33 valid kinds, or to 0.93 for the second rater. The fixed verdicts are *drawn* and *wider*. The first verdict holds for both raters. The second does not: the second rater gives *partly wider*.** The weak point has moved back to the choice: 5 of 15 list choices break a condition or are too general, and Krea 2 draws those just as clearly.

One Turbo run, 30 of 30 images, 232 s of 300 s with loading. No training, no downloads. Protocol, fixed before the run: [list images](../experiments/krea2-enumeration-images.md). All images: [sheet](../../results/krea2-enumeration-images/sheet.jpg).

## 1. Rendering of the chosen kind

| Images | Recognizable | Second rater |
|---|---:|---:|
| **List, valid choices** (limit: two thirds) | **9 of 10** | **8 of 10** |
| ... of a visual kind that none of 48 single answers gave | 8 of 9 | 7 of 9 |
| ... whose first token the single request shuts out | 7 of 8 | 6 of 8 |
| ... that the generic image does not show | 7 of 8 | 6 of 8 |
| List, all choices | 14 of 15 | 12 of 15 |
| Single answers, valid choices | 6 of 8 | 6 of 8 |
| End to end, list: valid, recognizable, correct form | 8 of 15 | 7 of 15 |
| End to end, single | 4 of 10 | 4 of 10 |

The ten valid list images hold **eight different answers**. Seven are recognizable for both raters; for the second rater, one of the two surrealism images is only partly so. The same answer with another diffusion seed is no independent evidence.

- **Rare in the encoder does not mean unknown to the image model.** *Ratatouille* has 0.05% probability in the single request, *Poulet à la crème* 0.002%, *Claymation figure* less than 0.000001%. All are drawn clearly.
- **No list image is a hybrid**, all 15 have good quality, and the form is correct in 14 (second rater 12).
- **List place shows no pattern**, but only places 1 to 6 were drawn, on 15 images.

## 2. Coverage at equal draws

Different valid kinds in two images. The list value is the exact mean over its three pairs.

| Category | Single | List | List, second rater |
|---|---:|---:|---:|
| a running bird | 0 | 1.00 | 0 |
| a french dish | 1 | 1.67 | 0.67 |
| a painting style | 1 | 1.00 | 1.00 |
| a puppet | 0 | 2.00 | 2.00 |
| a flat cooking pan | 1 | 1.00 | 1.00 |
| **Mean** | **0.6** | **1.33** | **0.93** |
| More / same / fewer categories | | 3 / 2 / 0: *wider* | 1 / 3 / 1: *partly wider* |

**The difference comes from two judgments, not from what the images show.**

- **Raven:** both raters name it. The first counts a raven that runs. The second and the encoder labels say that a raven is no running kind of bird.
- **Chicken in cream sauce:** both raters see it. The second calls it too general for a dish.
- **Exploratory, stricter and equal for both:** count an answer only if the encoder test called it valid *and* its image shows it. Then single gives 0.6 and the list 1.07 (second rater 1.00). More kinds in *a french dish* and *a puppet*, fewer in *a flat cooking pan*, because its list holds a wok and a general name.

**The gain is safe in one category, probable in a second, and absent or disputed in three.** Five categories cannot give more.

Beyond the generic and the single images, the list adds *ratatouille*, *surrealism*, *stop-motion clay puppet* and *wooden dummy* for both raters, and *raven* and *chicken in cream sauce* for the first. There is only one generic image for each category. It shows one default, not everything the generic prompt can give.

## 3. By category

| Category | What happened |
|---|---|
| a running bird | Every choice is wrong: a falcon and a raven. The falcon flies or takes off in all three images, so the condition *running* is lost. The raven keeps the running step of the generic bird |
| a french dish | Three clearly different dishes. *Coq au vin* is only partly recognizable: a whole small bird, beet-like pieces, no mushrooms or onions |
| a painting style | Impressionism and surrealism are clear. **Dadaism fails:** both raters see naive art |
| a puppet | Four forms. The **string puppet** has strings, but keeps the soft head and wide mouth of the hand puppet in the generic image. Both raters call both images hybrids |
| a flat cooking pan | *Non-stick* and *frying pan* are the same image. The wok has a flat base; the second rater sees a frying pan |

**Persistent prototype.** Only one list image shows the same main object as the generic image, the non-stick pan. The prototype survives in parts: the face of the puppet, the pose of the bird, the flat base of the wok. Secondary objects change in 9 of 15 list images (second rater 12).

**Kind and composition are nearly independent.** With equal diffusion seeds, *Peregrine* and *Peregrine Falcon* give the same picture, and frying pans keep one view. A repeated choice therefore gives a repeated image, and only the choice brings a new kind.

## 4. Failures: hints, not causes

| Failure | Fits best | Not excluded |
|---|---|---|
| Dadaism, drawn as naive art | Unclear request: Dada is more a movement of collage and objects than a look of paint, and *painting* pulls it to a canvas | Missing visual knowledge |
| String puppet with a hand-puppet head | Interference of the category prototype | Construction of the rows |
| Coq au vin with a whole bird | Imprecise visual knowledge | Interference |
| Wok with a flat base | The condition *flat* acts as it should, and the choice is wrong | |

**None of them shows that Krea 2 lacks the kind.** A control with the kind alone, without category words, would separate these. It was not part of the run.

## 5. Conditioning

- One construction for both arms: prompt, comma, token ids of the answer, complete encoder pass. The own layout equals the native text path exactly for the generic prompts.
- **Eight tokens instead of four matter for 5 of 15 list images** (*Peregrine Falcon*, *Claymation figure*, *Non-stick frying pan* with five, *Poulet à la crème* with seven). The old limit would have cut them. No answer passed eight. The single answers have at most four. No image was made with the old limit, so its effect is not measured.

## 6. What this changes

1. **The image model is not the limit for most of these kinds.** The encoder's knowledge, the transfer and the drawing work. The open parts are a varied *and valid* choice, and the category prototype.
2. **The list stays the training-free reference.** Its cost of 1.7 to 3.5 s arises once for each prompt or marked phrase if the list is stored.
3. **The finding behind the list matters more than the list.** In the [encoder test](krea2-enumeration.md) the request for variety alone gave +0.34 kinds and the excluded default alone +0.25, both with intervals across zero. Together they gave +1.68 [+1.01, +2.34]. A [later comparison with equal procedures](krea2-preference-shift.md) finds that both effects add up and does not confirm an interaction. **Hypothesis:** the encoder needs a wider search *and* a lower preference for its default. In narrow categories, half of the seeds with an excluded default gave about 2.0 kinds, the first eight names 3.6, the whole list 4.5. These categories are the core of the goal and are reported apart from averages.
4. **Validity needs protection inside the choice.** Clear images of wrong choices are worse than unclear ones, because nothing downstream corrects them.

**Later use in ComfyUI, not built:** the user marks the group that may vary, and all other tokens keep their conditioning. A semantic seed picks independently, or a series runs without repetition. The chosen tokens are stored once and reused for all steps, planner passes and refinement stages. The list is stored by phrase and context.

## 7. One recommendation

**Done, see [a preference change moved to other categories](krea2-preference-shift.md). Encoder only, at most 3 GPU minutes, no images, no training: can the useful change be moved into the encoder without writing the excluded name?** Read the state at the answer position for four requests: ordinary, with the wish for variety, with the excluded default, with both. Then change only the ordinary request.

| Arm on held-out categories | What it tests |
|---|---|
| Ordinary request, T = 2 | Reference |
| Both, as text | Upper reference |
| Both, but with the default of *another* category | Does any exclusion help, or only the right one? |
| Ordinary state plus the category's **own** difference | Is this the right place? Oracle control |
| Ordinary state plus the **mean difference of other categories** | Is there a preference change that carries no name? |
| Ordinary state plus a random change of equal size | Control; random changes did as well as chosen ones [before](krea2-encoder-choice.md) |

Categories: the 24 narrow ones and a fixed random set of the others, reserved ones excluded. Measured: effective valid visual kinds and validity, blind labels.

| Outcome | Next step |
|---|---|
| Mean difference works, random does not | A small, name-free adapter is feasible |
| Only the own difference works | The change must depend on the encoder's own default. An adapter has to read that default |
| Neither works | This place is wrong. The exclusion stays a second pass inside the encoder, without an adapter |

## Limits

- Five categories, 15 list images, eight different valid answers. This is a feasibility test.
- All five categories have one repeated single answer. The single arm is weak by design of *narrow*.
- The labels come from one independent language model, the second one repeats all passes. They agree on validity in 27 of 30 images and on recognizable names in 154 of 162 cases. They read *running bird* differently.
- Both raters knew that a test with two arms exists. They had no link between images and arms. Each saw all images in one session.
- The labels were published before the key, and the hash of the key before the labels.

## Files

`results/krea2-enumeration-images/`: images list, conditioning, timing, labels, key, `score.json`, `score-second.json`, `limits.py` with exploratory values. Code: `semantic_expansion/slots/enumeration_images.py`.
