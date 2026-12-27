# Transformer adapters, self-distillation and other routes

Which trained or untrained mechanism could make a generic prompt show more of the concepts that Krea 2 draws by name. This is a design analysis. No route here was run on a model.

Labels follow [`research-contracts.md`](../research-contracts.md). Sources and their reading status are in the [literature matrix](../literature/literature-matrix.md). Project results are cited by file and pull request.

## Conclusions

1. **An adapter that acts only in the first two steps is a poor candidate for more concepts, and a good control.** In Turbo, complete named text in steps 0 to 1 sets the plant in 1 of 8 images, and in steps 2 to 7 in 7 of 8.
2. **Self-distillation with several valid teachers needs no random input, but it needs the right training states.** Drawing a new teacher for each state of the student's own path gives the average of the concepts. Training on states from each teacher's own path does not.
3. **Teacher states and student states conflict.** Published few-step methods train on student states, because other states damage few-step models. Nobody was found who solved this for several valid teachers.
4. **Encoder-side slots and transformer adapters are complementary.** Slots carry the identity. First-step adapters change the scene. The project data treat these as two separate problems.
5. **One cheap test should come before training:** can the frozen model answer a request such as "an uncommon kind", which names no concept?

## Evidence that limits the design

| Fact | Class | Consequence |
|---|---|---|
| Named text at the text input: steps 2 to 7 give 7 of 8, steps 0 to 1 give 1 of 8 and the scene of the named image (`docs/results/krea2-place.md`, #3). 4 plants, 2 seeds; the intervals also differ in length | Empirical | A module that must choose a concept has to act in steps 2 to 7 |
| After scene texts without plants in steps 0 to 1, the generic text still brings the default plant into 14 of 16 images (`docs/results/krea2-early-composition.md`, #4) | Empirical | A new composition alone does not free other concepts |
| Raw for the first step, then Turbo: 7 of 8 images keep the banana-like plant, Raw alone 2 of 8 (`docs/results/krea2-pilot.md`, #2) | Empirical, small | The strong first-step effect of other models was not seen here |
| Raw varies more, but shows no clear gain in listed plants in 8 images (same file) | Empirical, small | Raw may be a weak teacher for concepts. A named prompt is a stronger one |
| Raw is neither distilled nor post-trained (`krea-ai/krea-2` at `db3984f`, `README.md:110`) | Source fact | An adapter that copies Raw undoes parts of post-training as well as of distillation |
| Copied states in the prompt's own tokens fail, added name tokens work in 15 of 16 (`docs/results/krea2-added-tokens.md`, #3) | Empirical | The model reads the concept from added text rows. A transformer adapter would have to create the same effect in the blocks |
| Fused text is equal for all seeds before block 0 | Source fact | A fixed adapter before block 0 cannot vary the concept between seeds. It needs a code, or it must act where the image is visible |

## Which training target keeps several concepts

`python -m semantic_expansion.one_to_many_targets` compares three targets with exact expressions on five point concepts and the 8-step Turbo schedule. It has no learning and no image model.

| Target | Images at a concept | Smallest share of a concept (even: 0.20) |
|---|---|---|
| Random teacher, new for each state of the student's path | 0% | 0 |
| States from the path of the chosen teacher | 84% to 100% | 0.17 to 0.20 |
| Student also reads a code that fixes the teacher | 100% | 0.19 |

- (Literature, derived) With a squared error, the best prediction at a state is the average of all teachers that the state can belong to. States on a teacher's own path contain information on that teacher, so the average narrows from step to step. The noise then selects the concept.
- With an uneven prior of 0.80 and four times 0.05, the second target returns about these shares. The target therefore reproduces the mix of the supervision and does not even it out. **The supervision mix is a design choice**, and an even mix is not automatically correct.
- Real concepts are not points, and a network does not reach the exact average. The table excludes the first target. It does not prove the second.
- The usual recipe with one rewrite per prompt does not meet this problem. Extending it by a random rewrite per step does.

**A code can also come from the image noise.** A fixed orthonormal projection of the initial Gaussian noise is again standard normal. A module with a code can thus take a separate semantic seed, or derive the code from the image seed. Whether extra randomness is needed is then a choice of interface for such a module. For an adapter without a code, it is a question of what the network can learn from the noise.

## Transformer routes

Common cost assumptions (estimate, not measured): 0.76 s for one model pass at 1024×1024, taken from 6.1 s for 8 steps. One training sample costs about 9 passes: 4 for a path, 1 for the teacher, 4 for the student with checkpointing. A teacher that is the same model with the adapter off needs no second copy. 512×512 is taken as 27% of the time.

| Samples | 1024×1024 | 512×512 |
|---|---|---|
| 8,000 (pilot; the size of ReSeed) | 15 h | 4 h |
| 64,000 (the size of PE-OPSD) | 122 h | 33 h |

| Route | Teacher signal | Blocks and steps | Can it add concepts? | Main failure | Smallest test that could refute it |
|---|---|---|---|---|---|
| **T1. First-step adapter** (SDA, ReSeed, first-step LoRA) | Raw's response to two noises, or Raw's average velocity | All blocks, steps 0 to 1 | Unlikely. The step results above speak against it | Better scene spread is reported as coverage | The public SDA weights on fresh seeds. No clear gain in other plants refutes it as a coverage route |
| **T2. Several-teacher LoRA, no code** | Turbo with the generic prompt plus one name, adapter off | LoRA on the text-to-image path, blocks 0 to 11 first, steps 2 to 7 | Possible. The same model draws these images already | Average or hybrid; damage from states that the student does not visit | Two concepts in one category. If both do not appear without hybrids, stop |
| **T3. Several-teacher LoRA with a code** | As T2, the code fixes the teacher | As T2, with the code as a scale on the low-rank part | More likely than T2 on trained categories | The code becomes an index of trained names | Held-out categories. Success only on trained ones refutes generalization |
| **T4. Best-of-several matching** | As T2. The student's output is matched to the nearest teacher, with a limit on how often each teacher wins | As T2 | Possible | Without the limit, the default concept wins always | Win counts on the first 500 samples |
| **T5. Set reward** with reinforcement learning | A judge counts valid kinds in a group of images | All steps | Possible | The judge misses plants in wide scenes. The reward learns its errors. Highest cost | Judge recall on generic scenes. It is too low at present, so do not start |
| **T6. Uniform LoRA over all steps toward Raw** | Raw velocity | All | No sign of it | Quality collapse, as reported for SDA without its step limit | T1 and the Raw arms answer it first |

Points for T2 to T4:

- **Order of the states.** Start from teacher paths to keep the concepts, then add student paths with the teacher fixed per path to keep few-step quality. The mix is the first setting to study.
- **Preservation.** For prompts that already name a kind, or that exclude one, the target is the unchanged model. These prompts need their own share of the data from the start. A generic prompt with attributes ("red", "on the left") uses a teacher with the same attributes.
- **Seeds.** With T2 the image seed also selects the concept. A user cannot keep the scene and change only the kind. T3 allows it.
- **Raw or Turbo.** Krea recommends training LoRAs on Raw and using them on Turbo. For a concept choice this is untested. The teacher in T2 exists on both, but one Raw path costs about 13 times as much.
- **Memorization.** A rank-32 LoRA over all blocks has on the order of 10^8 values. It can store a list. Only held-out categories, wrong-category controls and a curve over the number of training categories can show that it does not.

## Encoder side against transformer side

| Question | Slots or tokens on the encoder side | Adapter in the transformer |
|---|---|---|
| Evidence that the entry point carries identity | Strong: 15 of 16 with real states | None for weights |
| Sees the category's meaning | Yes, through the encoder | Yes, through the fused text |
| Sees the image | No | Yes |
| Changes existing prompts when off or not triggered | No | Weights change for all prompts |
| Training through the image model | Not required for a first stage | Required |
| Works with other LoRAs and quantized models | A conditioning tensor | Adds to the same weights; quantized targets differ |
| Speed | None per step | None after merging |

Recommended order: slots for identity first. If their states are correct but the image model ignores them in some categories, add a small transformer adapter for that failure only. SUBTEXT gives a related result: matching encoder states alone was worse than matching plus velocity supervision through the frozen generator.

A combination test needs no training. Real name states in all steps, with and without the SDA adapter in steps 0 to 1, show whether scene variety and concept identity add up or disturb each other.

## Other routes

### A. Selector tokens that never see the category

*Hypothesis.* A few learned soft tokens go into the frozen text encoder after the prompt. They depend only on a code and not on the category. The encoder turns "category plus selector" into states for all 12 taps.

- **Why it is of interest.** The module has no access to the category, so it cannot store a list per category. If it works on a held-out category, the specific content must come from the encoder and the image model. Three tokens have 7,680 values per code, against 92,160 for three free slots over 12 taps. The states are real encoder outputs, with natural relations between taps.
- **Nearest work.** SUBTEXT changes the encoder weights and has no code. Exploratory Decoding uses soft prompts for text output. No work was found that uses category-independent selectors for image conditioning.
- **Failure modes.** The early taps of a soft token cannot hold a name that the encoder computes only in later layers. The encoder may produce concepts that the image model cannot draw. One token may hold a mix of several names.
- **Boundary.** The knowledge that selects a kind sits partly in the language model. No name is decoded and no text is written. Whether this counts as model-integrated is a decision about the project goal.
- **Smallest refuting test.** After training on some categories, compare its states with the real name states of held-out categories: does each code come nearer to some real kind than to the average name, and do different codes reach different kinds? Then render the best ones.

### B. Phrases that ask for another kind without naming it

This tests the premise of route A without training.

- Arms on equal, registered seeds: the generic prompt, a neutral phrase of equal token count, and three fixed phrases such as `tropical plants, an uncommon kind`. The phrases are fixed before the first image and work for every category.
- 5 arms of 16 seeds are 80 Turbo images, about 8 minutes at 6.1 s per image.
- **If a phrase brings several other listed or valid plants beyond the neutral phrase:** encoder and image model together can turn a request without names into subordinate concepts. Route A then has a working start point, and the phrase is a baseline that every learned module must beat.
- **If one new plant repeats:** the phrase moves the default. This is not coverage.
- **If nothing changes:** these phrases fail. Learned tokens stay possible, but route A loses rank against slots with real name targets.
- Fixed phrases are a diagnostic and a baseline. They are not the proposed mechanism.

### C. Supervision that the model writes itself

The encoder's own language model can list kinds for thousands of categories offline. Krea 2 then draws them, and only kinds that it draws correctly enter the training set. This replaces hand-made lists as the limit on the number of categories, and it keeps the supervision inside existing knowledge. The check of the drawings needs GPU time and a labeler that works on named single-subject images. The language model's own bias toward common kinds remains and must be measured.

### D. Handover with one set of weights

If Turbo minus Raw is available as a LoRA, the early steps can run at a reduced strength without a second transformer in memory. This serves scene variety. It is a cheaper form of the Raw handover and not a route to more concepts.

### Not worth pursuing now

- **Keep the most different of many first-step previews.** It can only find what generic runs contain. 24 images showed one of 18 accessible plants at the confirmed level.
- **Autoencoder features and per-concept directions.** They need training per concept and a selector on top.
- **More tuning of noise on the condition.** One calibrated arm is enough. It tests nonspecific disturbance, which already explains a few recurring plants.

## Ranking

Expected impact means more valid subordinate concepts on categories outside training.

| Rank | Candidate | Evidence for the entry point | Expected impact | Risk of a memorized list | Cost | Next step |
|---|---|---|---|---|---|---|
| 1 | Learned slots with a code, real name states as targets, velocity supervision as second stage | Strong | High | High; needs held-out categories | Low, then medium | Design is ready to be compared; needs a training decision |
| 2 | Selector tokens without the category (A) | Medium: same entry point, content unproven | High if it works | Low by construction | Low | Phrase test (B) |
| 3 | Several-teacher LoRA with a code (T3), then without (T2) | Weak for weights, strong for the teacher | Medium to high | High | Medium: 4 to 15 h for a pilot | Only if slots carry correct states that the image model ignores |
| 4 | First-step adapters (T1) | Negative for identity | Low for concepts, medium for scenes | Low | Very low with public weights | One control arm with a fixed prediction |
| 5 | Set reward (T5) | None here | Unknown | Medium | High | Not before a judge works on generic scenes |

Compatibility is best for ranks 1 and 2: they produce ordinary conditioning, leave the image model unchanged and can be cached per prompt and code. All routes need a separate check on Raw, on FP8 and INT8 weights, and with other LoRAs.

## What would change this ranking

- SDA or a later Raw handover shows clearly more listed plants: first-step routes move up, and the statement on steps 0 to 1 is wrong for changes of weights.
- Generated states that match real ones still do not give the plant: velocity supervision or T3 moves ahead of matching states.
- Slots work on trained categories only: A and C move ahead of a larger list.
- Phrases without names work in several categories: A moves to rank 1.
