# Three routes from a chosen kind to Krea 2

**The recommended test is done: [images from rebuilt states](../results/krea2-rebuilt-states.md).** Exact states 6 of 6, closed-form states from 512 values 4 of 6 (undecided by the fixed rules), trained constructor of route A 0 of 6, equal random error 6 of 6. That page holds the current ranking, and a [wider test](../results/krea2-rebuilt-states-wide.md) supports it: the constructor of route A also fails with its own closing rows. The analysis below was written before the images.

Design analysis. Nothing here was run on a model. It compares three ways to turn an internally chosen kind into an effect on the image, with three papers as evidence. The runtime input is fixed: the generic prompt, a semantic seed and an optional strength. A concept name, description, reference image or fit for each concept at inference does not meet the objective. Names in training are permitted.

Evidence classes: **Literature** (read in the paper), **Derived** (calculated here from published numbers), **Source fact** (read in Krea 2 code), **Project** (measured in this repository), **Hypothesis**.

## Result

1. **The routes differ in the constructor, not in the choice.** All three need the same selector: prompt state and seed in, one kind out. None of the three papers has such a part. Each receives its concept from outside.
2. **Route B is the best next candidate for the constructor, on one condition.** The image model must accept states with the error that a constructor makes. This has never been tested, and it can be tested without training. The same test also calibrates route A.
3. **Route A stays the reference.** Its claimed advantage is that the encoder repairs inexact rows. The matched constructor trainings can confirm or refute that advantage.
4. **Route C is last for the present goal.** Its published form works for styles and settings, weakens prompt fidelity, and has the highest training cost. No paper read here shows that it can add a particular kind of object. A small fit for single plants must come before any hypernetwork.
5. **No route needs exact words.** The image must show the right kind. Agreement with the states of a name is a tool to get there.

## The papers

All three were read completely in text and tables. Figures were not assessed by eye.

| | HyperTransport | Few-shot visual concept extraction | Concept omission (OSI) |
|---|---|---|---|
| Source | [2605.08254v2](https://arxiv.org/abs/2605.08254) | 2611.19440v1 | 2605.14270v1 |
| Mechanism | A network maps a CLIP embedding of a concept to one scale and one shift for each channel after each norm layer | Mean difference of image-token updates between 5 prompts with and 5 without the concept, added in later blocks | Mean difference of text-token keys between omitted and drawn objects, added to the keys of a named token |
| Models | DMD2, Nitro-1-PixArt, FLUX.2 klein (4 steps) | FLUX.1 schnell and dev, FLUX.2 klein as a demonstration | FLUX.1 dev, SD3.5 medium, 30 steps |
| Concepts | 777 styles, palettes, periods, artists, settings. "Localized edits" are outside its scope | 23 concepts: scene, color, material, face. Closest to an added object: glasses, beard | Objects and attributes that the prompt names |
| Who chooses the concept? | The user | The user | The prompt |
| Input at runtime | 32 descriptions, written by a language model from one label. One description or an image also works, less strongly | A vector fitted for each concept. Local edits also need a mask from a first image and a segmentation model | The position of the named token |
| Fits the fixed runtime interface? | **No** as published. The operator could be reused | **No** as published. Useful as a test instrument | **No.** A missing kind has no token in a generic prompt |
| Training | About 64 GPU-hours for 618 concepts | None. 10 to 14 s for each concept on an H100 | Probes on 654 samples |

### What the numbers support

**HyperTransport (Literature)**
- On concepts outside its training it equals a separate fit for each concept (concept score 0.280 against 0.278 on DMD2). The score is a CLIP similarity, which does not measure the coverage of kinds.
- **The gain is not free.** People judged 41.8% of its images faithful to the prompt, against 54.7% for prompting. On FLUX.2 klein, prompting has the same concept score (0.271 against 0.267).
- "One description is enough" needs a correction. The paper reports a drop of 11.5% from 32 descriptions to one. **Derived:** measured from the unsteered value 0.205, only 56% of the effect remains (0.042 of 0.075). The input must therefore hold more than a label.
- Text-only encoders transfer worse than CLIP to new concepts (0.230 to 0.258 against 0.268 to 0.271). A code from Qwen3-VL is not tested there.
- The authors separate two questions: can this operator reach the concept at all, and can a network predict its parameters? This separation applies to every route here.

**Few-shot extraction (Literature)**
- 5 pairs are as good as 20. A mask helps: for faces, drift falls from 0.267 to 0.189 with a slightly higher edit score.
- The best source is an early block at the first step: block 18 of 57, and block 7 for FLUX.2 klein with injection up to block 24. **Derived:** the same relative depth in Krea 2 is about block 8 or 9 of 28. **Project:** names act mostly in blocks 8 and 10 there. This agreement is only a starting point for a search.
- No concept is a subordinate kind of object. A related method with curved paths ([2610.06945](https://arxiv.org/abs/2610.06945), read as a summary) also fits each attribute alone and moves age, season and similar scales.

**Concept omission (Literature)**
- Keys of a named token show whether its object is drawn (up to 91.0% in the best head). Adding the omission direction to the missing object draws it in 70 of 100 failures, against 14 when it is added to another object.
- **Derived:** a random direction already gives about 40% of the mean gain over two to six objects (0.470 without, 0.528 random, 0.614 with the method). A matched random control is therefore necessary in every such test.
- For this project the method is no source of kinds. On the word `plants` it could only ask for more plants, and plants are already drawn. Its limit "over-generation" points the same way.
- **Hypothesis:** it can help *after* a route has added rows for a kind. Added rows are text tokens whose object is missing. The probe could then tell "the state was not understood" from "understood but not drawn", and the key shift could raise a weak effect.

## The common part: choice

| Element | State |
|---|---|
| Source of the kind | The frozen encoder's expectation at a fixed place after the prompt. **Project:** it names 13 valid kinds per list and favors 2 or 3 |
| Selection | Expectation and seed go to a learned selector. **Project:** the category transfers to new categories, single kinds do not. Chosen codes lie between kinds (median ratio 0.98) |
| Vocabulary at runtime | None in any route |
| Specific prompts | No route knows when to do nothing. Each needs a gate, or an expectation that stays at the explicit kind. Open |

A better constructor cannot repair a choice between kinds, and a better selector cannot repair an unreadable state. The two parts must be judged apart in every route.

## Comparison

| Question | A. Rows and a second encoder pass | B. Direct fused states | C. Hypernetwork for activations |
|---|---|---|---|
| **How is the kind chosen?** | Common selector | Common selector | Common selector. The network sees its code in place of a CLIP embedding |
| **What must the code hold?** | Which kind, and enough to write rows that the encoder reads as this kind | Which kind, and the part of the fused state that the image model uses. More detail, because nothing repairs it | Which kind, in a space where neighbors look alike. No word, order or token count |
| **Exact words needed?** | No. But rows must fall where the encoder reads the kind, so it depends most on word-like input | No. The number of rows can be fixed. Whether four rows can stand for each name is open | No, not at all |
| **How do explicit constraints survive?** | The prompt's own states do not change in the encoder (causal). They mix with new rows in the two refiner blocks | The same at the projector. After the refiner, the prompt's own rows stay exact up to block 0 | Weakest. The map changes every token in many blocks. The published method loses prompt fidelity |
| **Outside help at runtime?** | None | None | None if the code comes from the selector. CLIP and written descriptions are not permitted |
| **Strength** | No natural scale. Attention bias on added rows, or a choice of steps | The same. The length of a row is **no** control after the refiner, because `txt_in` normalizes it (**Source fact**) | Natural: 0 is exactly off, 1 is the full map |
| **Inference cost** | One short extra pass over 9 tokens with a cached prompt | Less than A: a small network once per prompt and seed | A small network once. If the map is constant over steps, almost nothing in each step |
| **Training cost** | **Project:** 0.17 s per step, 5.6 min for 2,000 steps, 22 GB | Seconds to minutes from stored states. No encoder and no image model | Highest, see below |

### A. Rows and a second encoder pass

- **For:** For single announced words, the encoder turned inexact vectors into the right state in 79% of cases at a cosine of 0.35 (**Project**). Its output lies near natural states. It gives all 12 taps, so it works through the normal ComfyUI conditioning input.
- **Against:** The same closed-form rows matched the state of a *name* in 2% to 7% of cases, so the repair is not shown for names (**Project**). With a code of 128 values, rows and encoder reach a median ratio of 0.73 (near) and 0.75 (far). A closed-form rule with the same code, and without rows or encoder, reaches 0.81. The learned path adds little at this width. This comparison is not exact: the rule gets the true token count, the module does not, and the module may align its four rows freely.
- **Smallest decisive experiment:** the matched trainings with 512 values and with complete pooled states. Compare each with the closed-form rule for the *same input and token count*. Names of one and two tokens must stand apart: mean and last state already contain their answer.
- **A negative result rules out:** four rows with this training as a path for new names. It does not rule out more rows, other places in the encoder, or the code itself for route B.

### B. Direct fused states

Two places are possible.

| Place | Values per row | Property |
|---|---:|---|
| After the projector | 2,560 | Refiner still adds the prompt as context. Equal to the taps for complete tokens (**Source fact**). Stored teacher states exist here |
| After the refiner, before or after `txt_in` | 2,560 or 6,144 | Prompt rows stay exact. The new rows must bring their own context. No teacher states are stored |

**Start after the projector.** The later place gives up context and gains only exact prompt rows.

- **For:** Name states that were read after `a quiet library` draw the plant in 15 of 16 images (**Project**). The state of a name therefore does not have to be computed in the context of the prompt, and the main reason for a second pass is weaker. Training is so cheap that breadth and form of the network can be varied.
- **Against:** Nothing repairs an error. States drawn around the mean of 160 names gave no listed plant in 16 images, and one average row for each name failed in 16 of 16 (**Project**). So plausible statistics are not enough. The place has no input in ComfyUI and needs a model patch.
- **Not covered by the target:** The closing template tokens keep their generic states. Added name states also worked in that condition.
- **Already available:** The closed-form rule of the constructor check *is* a linear form of route B. For new names (near and far) it reaches ratios of 0.59 and 0.60 from 512 values and 0.14 and 0.13 from complete pooled states.
- **Smallest decisive experiment:** the tolerance test below.
- **A negative result rules out:** states with this size and kind of error at this place. It does not rule out a nonlinear constructor with a smaller error, or a loss that weighs errors by their effect in the image model.

### C. Hypernetwork for activations

**The published operator already has a native place in Krea 2.** Each block computes `(1 + scale) * norm(x) + shift` before attention and before the MLP. The published map `w * norm(x) + b` only changes these two terms: `scale' = (1 + scale) * w - 1` and `shift' = (1 + scale) * b + shift` (**Source fact** for the block, **Derived** for the equality). Route C is then a modulation that depends on the kind, as class-conditional transformers have it.

- This tempers one objection. A map that is equal at all positions *can* carry the identity of an object if the model was trained for it, because class-conditional diffusion transformers do this ([DiT](https://arxiv.org/abs/2212.09748), general knowledge, not read again here). Krea 2 learned its modulation for the time step only. Whether it can carry a kind there is open.
- The block applies one modulation to text and image rows. To steer the image rows alone, the two ranges must be split. The ComfyUI block already has such a branch for reference images.
- Size: 28 blocks, two norms, 6,144 channels, scale and shift give 688,128 values for each kind. A shared low-rank output, as in the paper, is necessary.

| Variant | Assessment |
|---|---|
| Scale and shift in each layer, image rows | Published form. Natural strength. Shown for styles only |
| Added vector on image rows | Simplest. No training for a single fit. The test instrument |
| Change of the prompt's own text rows | Low. Copied changes of these rows gave 0 of 8 at each tested place, and after block 7 also at 4 and 8 times the strength (**Project**) |
| Low-rank weight update for each kind | More capacity than a uniform map. Conflicts most with user LoRAs. Only if the uniform map fails and text states fail |
| Keys of added rows | No separate route. A possible addition to A or B, as described under concept omission |

- **Training cost (Derived, order of magnitude only):** the paper needs 300 × 618 = 185,400 concept steps, 1.24 GPU-seconds each. One Turbo step takes about 0.76 s here at 1024×1024. With about three times this for forward and backward, the same number of steps needs about 120 GPU-hours with *one* image in each step. The loss compares distributions, so it needs more than one. The 10,000 names of the present text are also many more than 618.
- **The loss does not separate kinds.** It compares each neuron alone. If the target set is a category, the result matches the average statistics of all kinds and not one kind. Each training target must therefore be a single kind.
- **Smallest decisive experiment:** single fits, no hypernetwork. For four plants, take the mean difference of image rows between five named and five generic prompts at blocks 8 or 9. Add it from there to the last block. Arms: right plant, vector of another plant, random vector of equal length, two strengths of the first. About 40 captures and 32 images, about 7 min of generation.
- **A negative result rules out:** an equal added vector on image rows from these places. It does not rule out a scale and shift that is fitted through the generator, or a map that differs by position. **A positive result** shows that single kinds are reachable. It does not show that a network can predict them.

## Recommended next experiment: how much error does the image model accept?

*Done, see the top of this page. The plan was:* Every constructor is judged today by its distance to the states of a name, or by the encoder's answer. Neither says what the image model accepts. A ratio of 0.59 may be good enough, or 0.14 may be too coarse. Without this value the limits for A and B have no basis in images. The encoder already showed that the direction of an error matters more than its size: at a cosine of 0.35, the errors of a fitted rule kept 79% of the states and random errors 1% ([reconstruction](../results/krea2-reconstruction.md)). The last arm asks the same question of the image model.

| Arm, rows after the projector | Purpose |
|---|---|
| Exact states of the name | Positive control. Must show the plant in at least 6 of 8 |
| Closed-form states from complete pooled states | Small error |
| Closed-form states from 512 values | Error of a practical code |
| Closed-form states from 512 values of *another* plant | Does the image follow the code? Must show the other plant |
| Exact states plus a random error, equal in size to the third arm for each row | Is the direction of the error or its size the problem? |

- 4 plants, 2 seeds, 5 arms, and the unchanged generic prompt at both seeds: **42 Turbo images, about 4 min of generation** at 6.1 s each, plus loading. No training.
- Plants: clearly drawn by name, absent in generic images, withheld from the fit, and with at least three tokens. With one or two tokens the second arm contains the answer. Where earlier images do not show that a plant is drawn by name and absent otherwise, the exact-state arm and the generic images decide it. A plant that fails either check gives no information about the other arms. Two generic images show only a frequent plant, not a rare one.
- If the matched trainings give a usable constructor for route A, its output for the same plants is a sixth arm (8 images). A and B then meet in the same images.
- Judge the plant, the preserved scene, hybrids and quality separately. Labels blind to the arm.

| Result | Then |
|---|---|
| 512 values draw the plant, and the code controls which one | Route B leads. Keep 512 values as a *constructor* size. This does not decide the size that the selector must predict |
| Only complete pooled states draw it | Width or form of the code is the limit. Use the image result as the new limit, then compare nonlinear B with A |
| Neither draws it, exact states do | Direct states need repair or a loss through the image model. A leads if its own arm works |
| Exact states fail | The injection is wrong. No statement about any route |
| Random error is as good as the 512 arm | Size of the error decides, not its direction. Use the plain distance as measure |

Eight images for each arm separate only large effects. A result between 2 and 5 of 8 is undecided.

**Order:** matched constructor trainings, then this test, then the selector. The single fits of route C follow only if text states fail, or if strength control becomes the bottleneck.

## Published objectives for the selector

The constructor has one known target. The selector has many valid ones. An objective that is right for one can be wrong for the other.

| Objective | Constructor | Selector | Evidence |
|---|---|---|---|
| Distance to one target (MSE, cosine) | Suitable | **Unsuitable.** Average of all valid kinds | [Large Concept Model](https://arxiv.org/abs/2412.08821): the MSE model has the *lowest* distance (0.204 against 0.265 to 0.279) and the *worst* contrastive accuracy (69.1% against 75.0 to 77.2%). The authors explain it by averages |
| Contrast with siblings as negatives | Suitable | **Unsuitable.** It punishes valid answers | Follows from the task. Negatives must come from other categories |
| Several positives, mean *outside* the logarithm | – | Unsuitable alone. Every answer is pulled to all kinds | [SupCon](https://arxiv.org/abs/2004.11362) prefers this form (78.7% against 67.4%), but for classification, where one answer for each class is wanted. **Derived:** the goal here is the opposite |
| Several positives, sum *inside* the logarithm | – | Suitable as a test of validity. One kind is enough. It needs a separate term for coverage | The second form in the same paper. Use here is a **Hypothesis** |
| Correction for unknown valid kinds among the negatives | – | Useful, because lists are incomplete | [Debiased contrastive loss](https://arxiv.org/abs/2007.00224) subtracts an expected share of false negatives |
| Winner takes all, small share for the others | – | Suitable. Gives coverage without an average. Can lose branches | LoRA-MCL, 2507.10419, see the [matrix](../literature/literature-matrix.md) |
| Diffusion or flow on the continuous code, prompt as condition, seed as noise | – | **Leading continuous form.** Every valid kind can be its target, and no kind is an error | [unCLIP](https://arxiv.org/abs/2204.06125): one text, many image embeddings, prior with diffusion. [MAR](https://arxiv.org/abs/2406.11838): small network of 2 to 21 million values for each token. [Large Concept Model](https://arxiv.org/abs/2412.08821): the same for sentences |

The linked papers of this table were read as summaries of their text, not completely.

**What each route needs when several answers are valid**

| Route | Constructor, kind is given | Choice, several kinds are valid |
|---|---|---|
| A | One target: agreement with the states of this name after the second pass, siblings as negatives | Selector objective on the code. No sibling as negative |
| B | One target: the same agreement directly on fused states. No image model or encoder needed | The same selector objective. If one network maps prompt and seed directly to fused states, it needs the flow or diffusion form itself, because a distance gives the average |
| C | One target *distribution*: activations of images of this one kind. Never a mix of kinds, because a loss for each neuron would match their joint average | The same selector objective. Without a separate code, a set or distribution objective on images is necessary, which is the most expensive case |

A separate code therefore helps all three routes: it keeps the one-to-many problem in one small part.

**How much must the selector predict? (Derived)** One kind among 10,067 needs 9.2 nats, one among 20 valid kinds only 3.0. The present code asks for a sum over 24 levels, 99.8 nats for a uniform guess and 75.4 after training. Most of the loss is thus the exact position of a kind and not the choice. Three consequences:

1. **Split choice and detail.** A few coarse units carry the choice and take the seed. A second part fills in the detail from the coarse units and the prompt. The detail has nearly one right answer, so a distance or a contrast with siblings is permitted there.
2. **A code can be wide for the constructor and narrow for the choice.** A gain from 512 values in construction does not support a selector with 512 values.
3. **A continuous model is no cure by itself.** Diffusion and flow avoid the average only with several sampling steps and enough data. With one step, or too little training, their answers also lie between kinds. The present selector already samples discrete units and still lies between kinds. The first check must therefore be on *trained* contexts: do its samples reach clear kinds there, before any test of transfer?

**Smallest check without a GPU:** stored expectations and codes, trained categories only. Compare the present selector, the split form and a small flow model by the share of clear kinds and the number of kinds. The limit for a clear kind must first accept perfect answers. This is a training and needs authorization.
