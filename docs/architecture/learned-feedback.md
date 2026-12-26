# Learned feedback

A design for adding one specific, valid kind to a generic Krea 2 prompt without a name at inference. The frozen text encoder is asked what it expects at a fixed place after the prompt. A small network chooses one kind from this expectation with a seed and writes it back as four input rows. The encoder then reads these rows as if they were words.

**Current ranking: [integrated assessment](selection-assessment.md). Latest result and proposed next step: [the ladder with an open phrase](../results/krea2-phrase-open.md), after [a ladder of exclusions with a closed phrase](../results/krea2-phrase-ladder.md), after [the choice in place of the phrase](../results/krea2-phrase-control.md), after [a marked phrase in longer prompts](../results/krea2-phrase-images.md), after [fixed internal rows against heat](../results/krea2-stored-rows.md), after [a preference change moved to other categories](../results/krea2-preference-shift.md), after [images of the listed kinds](../results/krea2-enumeration-images.md), after [one request for several kinds](../results/krea2-enumeration.md), after [sampling at every token with a self-check](../results/krea2-every-token.md), after [a wider first token](../results/krea2-first-choice.md), after [images from the encoder's own choice](../results/krea2-recurrence-images.md), after [continuous feedback through the encoder's own embeddings](../results/krea2-encoder-recurrence.md), after [a trained translator with a learned memory](../results/krea2-encoder-competition.md), after [a translator fitted on the encoder's own choices](../results/krea2-encoder-decisions.md), after [translation of the encoder's own choice into a code](../results/krea2-encoder-translation.md), after [the place where a known kind takes effect in the encoder](../results/krea2-encoder-sites.md), after [a seeded choice inside the frozen encoder](../results/krea2-encoder-choice.md), after [response directions of added text rows](../results/krea2-response-directions.md), after [the known difference between a named and a generic prompt](../results/krea2-known-difference.md), after [seeded change inside the image transformer](../results/krea2-transformer-variation.md), after [restoration of unclear codes](../results/krea2-restoration.md), after [saved selector codes with a weakened category](../results/krea2-weakened-codes.md), after [weakening the category for image rows only](../results/krea2-attenuation-images.md), after [masking only the category words, with explicit conditions](../results/krea2-constraint-images.md), [masking the category rows](../results/krea2-mask-images.md), the [three paths from a name to an image](../results/krea2-control-images.md), the [images from the clean-code flow](../results/krea2-clean-images.md), the [clean-code prediction](../results/krea2-clean-code.md), the [neutral references](../results/krea2-neutral-references.md), the [residual selector](../results/krea2-residual-selector.md), the [whole-name likelihood](../results/krea2-whole-name.md), the [teacher from first tokens](../results/krea2-teacher-selector.md), the [relation test](../results/krea2-relation-test.md), the [reader control](../results/krea2-reader-control.md), the [images from the flow codes](../results/krea2-flow-images.md), the [comparison of four selectors](../results/krea2-selector-comparison.md) and the [rank test](../results/krea2-selector-choice.md).**

**State: trained once on real states, and nothing is shown by the fixed rules.** The choice follows the category also for new categories, but neither the choice nor the rebuilt states are single kinds. The code of 128 values below is most likely too narrow for new kinds: [result of the first training](../results/krea2-learned-feedback-training.md). With 512 values, the constructor drew none of three unseen plants in 6 images, while states from a closed-form rule drew two of three: [images from rebuilt states](../results/krea2-rebuilt-states.md), confirmed in a [wider test](../results/krea2-rebuilt-states-wide.md). The selector is not tested in images. An earlier training text did not pass its check: [result](../results/krea2-learned-feedback.md). Protocol of the first training: [krea2-learned-feedback.md](../experiments/krea2-learned-feedback.md). Synthetic tests: [learned-feedback-simulation.md](../results/learned-feedback-simulation.md). The [reconstruction test](../results/krea2-reconstruction.md) supplies the main premise.

## Data flow

```text
prompt P ──► "P, specifically a" ──► frozen encoder ──► states of the last position, 7 depths
                                                              │  Relative: minus the usual state, main directions
                                                              ▼
semantic seed (6 uniform numbers) ───────────────► Selector ──► identity code, 128 values
                                                              │
                                                              ▼
                                                        Constructor ──► 4 input rows
                                                                            │
prompt P ──► "P," + 4 rows + closing template ──► frozen encoder ──► 12 taps ──► Krea 2 fusion ──► image model
```

| Step | Code | Input | Output |
|---|---|---|---|
| Expectation | `loop.Place` | prompt text + `, specifically a` | `(B, 7, 2560)`: inputs of layers 8, 17, 26, 29, 32, 35 and the state that the output matrix reads |
| Relative state | `loop.Relative` | `(B, 7, 2560)` | `(B, 768)` |
| Choice | `selection.DiscreteSelector` | `(B, 768)`, seeds `(B, S, 6)` | codes `(B, S, 128)`, unit length |
| Construction | `loop.Constructor` | `(B, 128)` | rows `(B, 4, 2560)`, usual word length |
| Second pass | `loop.SecondPass` | stored prompt, rows and 5 closing tokens `(B, 9, 2560)` | taps `(B, 9, 12, 2560)` |
| Loss space | `SecondPass.fuse` | taps | fused states `(B, 9, 2560)`, standardized |

- **Trainable:** constructor 5.9 million values, selector 8.7 million. **Frozen:** the complete encoder and the fusion. There is no adapter.
- The code directions, the relative scale and the code entries are fitted once in closed form or by k-means on training data. They are constant afterwards.
- The prompt's own states never change, because the encoder is causal and the rows follow the prompt. The closing template tokens after the rows do change, as they do after a written name.
- Without rows, the conditioning is that of the unchanged prompt.

**The place is a computation, not an expansion.** It is one constant text for all prompts, it holds no kind, and its states never reach the image model. Only the four rows do. Rows are not tokens: no step compares them with the vocabulary, and no name is written at any time.

## Difference from the first trained module

Read from the code of `Trainer.slots`, `Trainer.accumulate` and `EncoderSlots`. **In both designs the loss compares standardized fused states after the second pass and the fusion.** The place of the loss is therefore no difference and cannot explain a different result.

| | First module (`encoder-adapter`) | Learned feedback |
|---|---|---|
| Input of the row generator | Seed and number of rows. **Nothing about the prompt** | Identity code, which depends on prompt and seed |
| Expectation of the encoder | Not read | Seven states at a fixed place |
| How the category enters | Only through the attention of the rows to the prompt | Through the expectation, and through the same attention |
| Trainable values | 37.6 million: row generator and adapter | 14.6 million: selector and constructor |
| Frozen | Encoder weights under the adapter, fusion | Encoder and fusion |
| Adapter | Rank 16 on seven matrices of 35 layers, on the rows only | None |
| Seed | 16 normal values into the row generator | 6 uniform values, one for each code level |
| Rows | 1 to 4. The count is drawn from the token counts of the training names | Always 4, all from one code |
| Place of the loss | After the second pass and the fusion | The same for the constructor. The selector is trained on codes, without the encoder |
| Form of the loss | Assignment of seeds to all listed names with one token count | Constructor: agreement with one *known* name, contrast, closing tokens. Selector: likelihood of kinds as sums of code entries |
| Training data | 102 categories, about 1,080 names, 4 wordings, word list by hand | Thousands of categories and up to 38,000 narrower requests, written by the frozen encoder and checked |

**What a success would not show.** Six of these rows change at once. A better result would show that the new design works, and not which change was needed. The ablations below separate the most important ones.

## Why two parts

| Question | Part | What decides it |
|---|---|---|
| A. Can rows carry a kind that is known? | Constructor | Code of a real name in, state of this name out. No choice is involved |
| B. Can a seed choose different valid kinds for one prompt? | Selector | Codes and rows for 32 seeds |
| C. Does the choice work for unseen categories and domains? | Selector | Whole categories and domains that training never saw |
| D. Does the image model draw the kind? | None of them | Images, a later stage |

Each part is trained alone. A failure thus has one address. The selector needs no pass through the encoder in training, so its breadth costs almost nothing. The constructor depends on kinds and not on categories, so the breadth of categories does not thin out its training.

## Identity code

`loop.Codes`. The teacher states of a name with any number of tokens give their mean and their last state. The code keeps the 48 main directions between categories and, apart from these, the 80 main directions between the names of one category. Without the second part, the code would mostly hold the category.

- **Premise, not yet checked on real states:** the code keeps the identity. The run tests it first: the nearest code of a withheld name, read after another wording, must be the same name in at least 80% of the cases. Otherwise the run stops before training.
- A learned code is the next choice if this fails. The fixed one is preferred now, because the selector and the constructor can then be trained and judged apart.

## Rows

| Form | Assessment |
|---|---|
| **Four rows from one code (`joint`, selected)** | All rows share one choice, so they cannot name different kinds. No generated row is an input of the next one, so errors do not add up |
| One row (`single`) | Simplest. The encoder has to unfold a name of several tokens from one position. First ablation |
| Row after row (`recurrent`) | Can correct itself, but reads its own errors. It costs one pass for each row. Second ablation |

Earlier values for names used the *correct* tokens before each predicted token. They are an upper limit for `recurrent`.

**The number of rows is always four.** No part of the runtime knows the spelling or the token count of the choice. `alignment` makes this possible: the loss finds the cheapest monotone assignment between four rows and N name tokens. Two neighboring rows may stand for one token, so a name with one to four tokens can reach a loss of zero. A longer name shares rows and cannot. *Open:* how the image model reads a name whose tokens stand twice. The image stage needs a control with doubled teacher rows. The first image test did not contain it.

## Objectives

**Measured faults of this section** ([constructor widths](../results/krea2-constructor-widths.md)): the selector must predict 144 bits where a kind needs 13, and in new contexts it predicts hardly more than the first of 24 levels. The constructor was trained with a code error of 0.15 on average, and the codebook adds 0.43 to 0.54. The leading change is a structured code: a few levels choose, and the detail is a function of them. It is not implemented.

`h` is the relative expectation, `c` a unit code, `R(c)` the four rows, `F` the standardized fused states after the second pass, `T_n` the teacher states of name `n` after the same prompt.

**Constructor**, for a batch of 8 categories with 8 names, `B = 64`:

- `agree = mean_i A(F(R(c_i)), T_i)`. `A` is the mean of `1 - cos` along the cheapest monotone path. The path is found without gradient.
- `specific = - mean_i log softmax_j( -A(F(R(c_i)), T_j) / 0.1 )[i]`, over all names of the batch. The same kind in another category is left out.
- `closing = mean_i mean_t (1 - cos(E_t, E'_t))` for the five closing tokens. They have the same count for every name, so they need no alignment.
- `L = agree + 0.2 specific + 0.5 closing`. The code gets random noise of up to 0.3 of its length, because a chosen code is never exact.

**Selector.** `c = unit(m + e_1 + … + e_L)`. `m` is the constant centre of all codes, and each `e_l` is one of 64 vectors of its level. `L` is 6, 12 or 24: the smallest number that keeps the training kinds clear.

- `L = - mean over contexts and their kinds of Σ_l log p(e_l | h, e_1 … e_{l-1})`.
- A sample is always one combination, so a mean of several kinds is not a cheap answer. At least 64⁶ combinations exist and no entry stands for a kind. A combination that no training kind used can be written.
- Dropout on the context, and a number of steps chosen on held-out categories. Training for too long keeps the valid share and loses kinds.
- A seed is one uniform number for each level. It gives one kind, repeatably.

**Why the old failure should shrink.** The assignment loss chose the target by the distance to the output. For an unseen category the right target is not known, and the average has the lowest expected distance. Here the constructor always knows its target from its input. The selector does not minimize a distance to targets at all.

**What this does not solve.** The likelihood does not reward a valid kind that is missing in the data. Memorizing a list also gives a low loss. The [simulation](../results/learned-feedback-simulation.md) shows this clearly, and the training data below follow from it.

| Fault | Signal against it | Where it is measured |
|---|---|---|
| Category average, blend | Likelihood of single combinations. Constructor: `specific` | Share of clear kinds, with a margin set on real blends |
| One dominant kind | Kinds of a context are drawn evenly | Number of kinds, share of the largest |
| Random spread | Likelihood of the context | Valid share against random codes |
| Seed without effect, or noise without a new kind | The seed selects the entries | Arm with one fixed seed, number of kinds |
| Prompt without effect | – | Arm with another prompt's expectation, and training without the prompt |
| Category lookup, copy of the lists | Varied requests in place of one list per category | Unseen categories, kinds that training never saw, `lists only` |
| Reader is fooled | The loss never uses a reader | State match and reader are judged apart |
| Prompt is damaged | The prompt states cannot change | Images, later |

## Reading the expectation

- **One place first.** Template differences explained far more of the state than word differences did, and fits on one text worked much better than on three together. The module therefore computes in one constant text.
- **Relative state.** The mean over training prompts is removed and every dimension gets the same scale. Main directions are *kept*. An earlier test found that removing them does not help.
- **Several depths.** The choice becomes readable only from tap 26 on. Whether earlier depths and the last taps add something to the state before the output matrix is open. All seven are stored, so this costs no further run.
- **Robustness** is a property of the prompt and not of the place. Every category has three wordings, and training adds narrower requests. Tests use unseen wordings and unseen categories. Another place would need its own statistics.

## Training data

The text is supervision only. Nothing of it exists at runtime.

**The source must change.** The steps below ran once with the frozen encoder as the writer. 30% of the sampled requests gave their answer away, 27% of the sampled names were no established kinds, and 30% of the listed names were wrong. The encoder's own check cannot find such names. The recommended source is a stronger language model, with these rules:

- Categories need at least eight established kinds. Their number follows from this rule, and not from a number for each domain.
- Requests separate kinds by habitat, use, origin, period or structure. Size, color, material and place describe an object and invite answers that repeat them.
- A request points to members of the list. An answer that repeats a word of its request is not used.
- The encoder's check then answers another question: does the encoder know this name in this category?

This changes nothing in the runtime path, the teacher states or the objectives. Steps of the text that did not pass:

1. **Domains.** 192 domains (`training/feedback-domains.txt`). 12 of them are "far" and never train.
2. **Categories.** Up to 30 general phrases per domain, at most 3,200 in total.
3. **Members.** 24 names for each category.
4. **Narrower requests.** Up to 12 phrases such as "a small dog with long hair", without a kind. 8 drawn answers for each. This gives the choice many contexts with different answers, and not one list for each category.
5. **Check.** A yes-or-no question for every name. Its limit comes from one half of the known pairs in `training/membership-controls.txt`, and the other half tests it. The same question with the narrower request in place of the category removes answers that do not fit the request.

**Audit** (`teacher.audit`, on the CPU, before any training): removes repeated names and categories, names equal to the category, protected concepts of all evaluation hierarchies, names of more than 6 tokens, rejected members, requests that name a kind, and categories with fewer than 8 names. Two categories that share 60% of their members count as one. A training category is dropped if its written and drawn names cover 25% of a test category. Training requests that hold a withheld name, a name of a test category only, or the phrase of a test category are removed. Every name has a level of exposure: seen, related or absent. The report also holds the use of the most frequent names.

*Not found by these rules:* two names for one kind, invented names, wrong members that the encoder also accepts, and kinds that the encoder never writes. A second reader must therefore judge 150 sampled relations of category, request and name by fixed limits before the training can start (`sample.json`, `supervision.CRITERIA`), and the lists of 60 categories (`sample.txt`). Dominant names are limited, because each context uses a set and no counts.

**Splits.** 12 far domains. In the others, a hash of the phrase puts 6% of the categories into "near" and 3% into "dev". 15% of all names are withheld in every category. Categories that an earlier experiment tested cannot be test categories.

## Path to arbitrary prompts

The module takes any prompt text, and no part needs a category label. The first experiment still tests a smaller case:

| Now | Full workflow | Gap |
|---|---|---|
| Category phrases, three wordings, narrower requests | Long prompts with several objects and constraints | Not trained and not tested. The place follows the *whole* prompt, so it is open which noun the choice concerns |
| Rows after the prompt | The same | A long prompt could make the relation to the noun weak. An image question |
| One generic noun | Specific prompts | The module does not know when it should do nothing. Without a gate it could change an explicit request |
| Conditioning tensor | ComfyUI node | Not built |

## Alternatives

| Mechanism | For | Against | Position |
|---|---|---|---|
| **Learned feedback** | The encoder turns inexact rows into consistent taps: 79% state match at a cosine of 0.35 to the right vectors, 1% for random errors at the same cosine | A kind has to pass through rows | **Leading** |
| Direct fused states | No second pass at runtime | 2,560 values per token must be right without the repair. The output fits one fusion only | Take it if construction fails and the selection works. The selector and the codes can stay |
| Residual on the prompt's own states, depending on the context | No new rows | Copied changes of the prompt's tokens gave 0 of 8 images in each test | Low |
| Distributed codes | Combine, and give one clear choice per seed | Need a decoder | **Part of this design** |
| Joint rows | One choice for all rows | Fixed number | **Part of this design** |
| Adapter in the image model | Needs no text state | Expensive training, and it must learn which kinds exist | If images do not follow correct text states |
| Fixed maps from the embedding matrix | No training | Failed in all tested forms | Not pursued |

**Reasons to leave feedback:** the constructor does not rebuild withheld names from their own codes, while the codes keep the identity. **Reasons to combine:** states match and images do not follow (add supervision through the image model), or the selection works only with the encoder's own sampled words (then the open part is the choice, and not the feedback).
