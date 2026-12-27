# Learned semantic slots: feasibility

Can a small trained module add a specific, valid kind to a generic Krea 2 prompt, without a name at inference? This report compares the candidate designs and selects one for the first experiment. The experiment is in [`krea2-semantic-slots.md`](../experiments/krea2-semantic-slots.md). **The design was written before any run on Krea 2 or Qwen3-VL. The first run is now complete, and its result comes first.** Evidence classes follow [`research-contracts.md`](../research-contracts.md).

## Result of the first run and revised assessment

`encoder-adapter` was trained once on 102 categories ([result](../results/krea2-semantic-slots.md)). It reaches names of its training categories (31% of draws at the evaluated step, 59% at the end) and almost none of unseen ones (0.8% near, 0% far). Images were not tested.

| Assumption of the design | State after the run |
|---|---|
| Real names can be told apart after the projector | Confirmed, 95% limit of the margin 0.59 |
| Gradients reach the slot inputs through the FP8 encoder, expanded to bfloat16 | Confirmed |
| The assignment loss prevents averaging | Confirmed on training categories only. Unseen categories get states near the category average |
| Copied or sampled differences transfer | Rejected for linear differences, also with the true category centre |
| **The frozen encoder supplies the kinds of an unseen category to a module trained on lists** | **Not supported.** Only the category itself carries over |
| 102 categories are enough | Open. Not separable from a missing general operation |
| The frozen encoder knows the kinds | Confirmed later, see below |

**What changes.** The loss names the answer for each training category. That is enough to store a list, and nothing in it rewards the use of the encoder's own knowledge. More steps or a larger adapter address neither point.

### What the frozen encoder can supply

A [measurement without training](../results/krea2-encoder-knowledge.md) followed:

| Question | Answer |
|---|---|
| Does the encoder know the kinds? | Yes. 13 valid kinds per list in the median category |
| Does it choose among them? | Narrowly. About 2 to 3 effective kinds when asked for one |
| Can Krea 2's template reach them at the place of the slots? | Yes with a text request, depending on the wording. Hardly without one. The system text is not the barrier |
| Is the choice in the taps that Krea 2 reads? | Only in the late ones, from tap 26 on |
| Was the training loss right? | No. When the right target is not known, the category average is the cheapest answer |

**Revised design rules.** (1) Use the encoder's knowledge as a set and not as a distribution. (2) Reward one clear kind, and do not depend on a list for it. (3) Give the image model complete states.

### Which taps the image needs

A [test with 32 images](../results/krea2-tap-transfer.md) gave the named plant in 7 of 8 images with all taps of the name, in 2 of 8 with late taps only and in 0 of 8 with early taps only. Two more images with late taps show cacao pods on a banana-like plant.

- **A design that only changes late taps is not enough**, even with the states of a real name.
- **The leading design is now a second pass:** the encoder's state before a choice gives a continuous vector, the vector becomes a new input row, and the encoder computes all 12 taps from it. In the first module, the input vectors depended on the seed only and never on the category.
- **Premise, tested in part:** the encoder [reads a vector near one token as a kind](../results/krea2-continuous-feedback.md), also if it is not exactly that token. A linear map from the state before the choice did not reach such vectors. It stored the tokens of its fit, and rebuilt 1 to 5% of other tokens even where the word was announced.
- **With broad data, a general rule exists for single words.** It [rebuilt 68% of 200 unseen announced words](../results/krea2-reconstruction.md), judged behind the second pass, but only 2 to 7% of the development names. The vectors were mostly not nearest to the right vocabulary entry. So an exact word vector is no precondition. The loss belongs behind the second pass, where the first trained module already had it. The new part is a generator that reads the encoder's expectation: [learned-feedback.md](learned-feedback.md).
- **Breadth matters.** Unseen outputs became reachable only with many different targets. The next module should learn from thousands of categories, which the frozen encoder can list itself with an instruction. This supplies supervision only.
- **Two parts to solve apart:** a general rule from a prediction to an input vector, and a seeded nonlinear choice. A linear map alone returns a mixture if the state holds several kinds.
- **Place:** rows inside the prompt match the ordinary states of names better than rows after the assistant header.
- **The objective needs two parts:** a comparison of distributions for coverage, and a separate signal that a state is one real kind. No tested distance supplies the second part.

The rest of this report is the design before the run, with its estimates. Measured: 52 min of training for 2,000 steps, against an estimate of 15 to 35.

## Conclusions of the design

1. **The first candidate is a set of seeded slots inside the frozen text encoder**, with a small low-rank adapter that acts only on the slot rows. A separate generator ("SlotGen") is a control arm, not the main design.
2. **The reason is knowledge.** Which kinds belong to an unseen category must come from somewhere. A separate generator knows only its training categories. The encoder is a pretrained language model.
3. **The target can be 12 times smaller without loss.** The image depends on an added token only through the output of the fusion projector: 2,560 values, not 30,720.
4. **A generative loss does not solve transfer.** It prevents averaging. The exact optimum of flow matching on a finite list returns the list.
5. **The stop rule must reward a match and not closeness.** An average of a category is nearer to its members than the members are to each other.
6. **The first stages need no images** and do not depend on Stage 0. The first part, one arm with its encoding, takes an estimated 30 to 60 minutes on the local GPU. The other arms run only if this arm trained.
7. **The most likely failure** is good results on training categories and none on unseen ones. The design makes that result readable.

## Start point

| Finding | Class | Consequence for a module |
|---|---|---|
| All tokens of a name, read after unrelated text, give the plant in 15 of 16 images ([added tokens](../results/krea2-added-tokens.md)) | Empirical | Added tokens are a working entry point |
| One averaged token per name: 0 of 16 | Empirical | A plain mean over tokens is no valid target. One *learned* token is not excluded |
| States drawn from a Gaussian over 160 names: 0 of 16 with a missing listed plant ([name space](../results/krea2-name-space.md)) | Empirical | Points between names are mostly not kinds. A module must hit a kind |
| Names rebuilt from other names: papaya 3 of 4, cacao and lantana 0 of 8 | Empirical | 65% explained variance (median) is not enough. Reconstruction error is no proof of function |
| Changed states in the prompt's own tokens: 0 of 8 in each test | Empirical, copied states only | A module should add tokens and leave the prompt alone |

## Where the knowledge comes from

This question separates the designs more than their network type does.

| Design | Can know the kinds of a training category | Can know the kinds of an unseen category |
|---|---|---|
| Dictionary of stored states | Yes, stored | No |
| Transition operator (move the prompt state by a learned difference) | Partly | Only if differences between kinds repeat across categories |
| Separate generator at `taps` or after the projector | Yes, stored | Only through the same repetition |
| Seeded input vectors, encoder frozen | Only through the encoder | Through the encoder |
| Seeded input vectors with a low-rank adapter | Through both | Through the encoder, if the adapter learns the request and not the list |

Published evidence on repetition across categories is negative or mixed. Differences between a general and a specific word are not one shared direction: [Fu et al. 2014](https://aclanthology.org/P14-1113.pdf) needed separate projections for clusters of relations. Supervised classifiers of such pairs can learn a property of single words in place of the relation ([Levy et al. 2015](https://aclanthology.org/N15-1098/)). [Park et al.](https://arxiv.org/abs/2406.01506) find that differences between child and parent are nearly orthogonal to the parent in the last layer of language models. They do not claim an operation that transfers from one category to another. These are results for word vectors and for one layer, and not for the taps of Krea 2.

## Candidates

| | A1. Separate generator | A2. Seeded slots in the encoder | B. Transition operators |
|---|---|---|---|
| Output | Fused state per token (2,560) | Input vector per token (2,560). The encoder computes 12 taps | Category centre plus a deviation |
| Consistency over taps and tokens | Must be learned, or avoided by the projector target | Given by the pretrained layers | From copied or sampled deviations |
| Choice without averaging | Depends on the loss | Depends on the loss | Copies: yes. Gaussian: no |
| Trainable values | 19.5 million | 5.5 million, and 37.6 million with adapter rank 16 | None, closed form |
| ComfyUI | Needs a patch in the model. A version at `taps` would not | Ordinary conditioning tensor from a custom encoder node | As A1 |
| Other checkpoints and LoRAs on the fusion | The target changes with the fusion weights | Output stays valid text conditioning. The training loss used one fusion | As A1 |
| Main risk | Stores a list | Seed is ignored, or early taps cannot hold a kind | Differences do not transfer |
| Role in the experiment | Control for encoder knowledge | **Main arm**, and the form without adapter as control for stored lists | Baselines without cost |

**Why a transition operator is not a separate family here.** Copied changes of the prompt's own tokens did not work, so the operator has to write added tokens. It then differs from a generator only in its parametrization: an absolute state, or a difference from a predicted centre. The baselines test the useful part of the idea directly: `moved` copies a real difference from a training category to an unseen one. If `moved` passes, no network is needed.

**Closest prior work.** SUBTEXT ([2611.38550](https://arxiv.org/abs/2611.38550)) trains reserved encoder positions to carry the words that a prompt rewrite would add, with the generator frozen. It covers a causal Qwen3-VL encoder. It has one target per prompt and reports no diversity measure. Its state loss alone was clearly weaker than state loss plus supervision through the image model. DreamDistribution ([2312.14216](https://arxiv.org/abs/2312.14216)) learns a Gaussian over prompts for each concept set separately and does not test unseen categories. No work was found that trains a seeded choice among subordinate kinds and tests it on unseen categories.

### Not selected for the first experiment

| Alternative | Reason |
|---|---|
| Diffusion or flow matching over 12 × 2,560 values per token | About 1,080 training names. It adds a sampler and does not add knowledge. It is the next choice if the one-step module trains badly |
| Vector quantization, residual codes | A codebook needs many examples per code. With one list per category it becomes an index of names |
| Variational model | The usual failure is an ignored code. The assignment loss gives direct control of the same point |
| Autoregressive generation of tokens | With vocabulary tokens, it is prompt expansion ([test](frozen-text-encoder.md#when-is-it-prompt-expansion)). The encoder slots keep the useful part: a later slot reads the earlier ones |
| Hypernetwork or stochastic adapter in the image model | Same question about knowledge, at a much higher cost |
| Language model that samples a name inside the encoder | Baseline and possible source of training words, not a mechanism |

## Target and compression

- **Exact reduction.** Up to the projector, the fusion treats every token alone. Two tokens with equal projector output give equal images. The loss therefore compares projector outputs. It ignores exactly those errors in the taps that cannot reach the image. *Checked* for the computation graph (`tests/test_slots.py`).
- **The module still returns taps.** They come from the encoder, so the output is an ordinary conditioning tensor.
- **No further compression.** A linear code has a known failure here: rebuilt names lost their identity. The rank of the projector outputs is not known. The encoding step stores them, so the spectrum can be computed without another run.
- **Scale.** Each dimension is standardized with statistics of the training names. The slot rows pass the real layers, so their length is not normalized at the output.
- **The loss is specific to one fusion.** Raw and Turbo have the same architecture. Whether their fusion weights are equal is not checked. The target for another checkpoint or a LoRA on the fusion must be computed again.

## Number of slots

Token counts of the 1,796 names in the training list, with the Qwen tokenizer. It reproduces the 298 fitted tokens that the name-space run recorded.

| Tokens per name | 1 | 2 | 3 | 4 | 5 or more |
|---|---|---|---|---|---|
| Names | 197 | 932 | 495 | 144 | 28 |
| Cumulative share | 11% | 63% | 90% | 98% | 100% |

- Three slots, as the review proposes, hold 90% of bare names. The phrases of the test with 15 of 16 images (`a cacao tree`) use 4 or 5 tokens without the comma.
- Bare names worked for three of four plants in 2 images each. `moth orchid` failed, because the bare words give another orchid.
- The module has **4 slots and uses 1 to 4**. The count is part of the random choice and follows the training names. Unused slots are not sent. ComfyUI reads every row that is present, so padding is not possible.
- One group of slots stands for one kind in the image. Several groups are a later question.

## Training objective

For one prompt there are many valid targets. A squared or cosine error on random pairs of seed and target has their average as its optimum.

The selected loss draws several seeds for one category and assigns them to **all** its names of one token count, so that every name gets the same number of seeds and the total distance is lowest. Each seed is pulled only to its own name.

| Property | Assignment | Random pairs | Flow matching |
|---|---|---|---|
| Averages over valid kinds | No | Yes | No |
| Can leave out a kind | No, on training names | – | Not at the optimum |
| Passes per sample | 1 | 1 | Many |
| Exact optimum on a finite list | The list | The mean | The list ([2506.03719](https://arxiv.org/abs/2506.03719)) |

The last row is the central limit. **Success on training names shows optimization and not a general operation, whatever the loss is.** Only unseen categories and withheld names carry evidence.

An even share for each name is a choice of the training mix. It is not a claim about the correct distribution.

### Synthetic check

`python -m semantic_expansion.slots.simulation` trains small networks on artificial hierarchies with 40 training and 24 unseen categories. In the world `shared`, differences between kinds repeat across categories. In `private` they do not, so no method can succeed. Two seeds each. This checks the loss and the stop rule. It is not evidence about Krea 2.

| Arm | `shared`: hits, seen | unseen | Verdict | `private`: hits, seen | unseen | Verdict |
|---|---|---|---|---|---|---|
| Assignment loss | 61% and 60% | 53% and 50% | pass | 1% | 0% | fail |
| Random pairs | 0% | 0% | fail | 0% | 0% | fail |
| Flow matching | 0% | 0% | fail | 0% | 0% | fail |
| Copied difference | 79% | 79% and 81% | pass | 3% | 0% | fail |
| Gaussian | 7% and 6% | 5% and 6% | fail | 0% | 0% | fail |
| Dictionary | 100% | 0% | fail | 100% | 0% | fail |

Data: `results/semantic-slots-simulation/`.

- The rule passes only where transfer is possible.
- Random pairs land in the right category in every sample and match no name. A rule that asks only for the nearest category would accept them.
- The flow model matched almost no training name with this small network and budget. This does not rank flow matching.
- In `private` with 40 training categories, the assignment arm hardly matches its own training names. A real run with this pattern counts as not trained and says nothing about transfer.
- With only 8 training categories, the same network and step count store part of the list: 43% hits on training categories and 0% on unseen ones (one seed). This is the pattern of a stored list.
- Here, a repeated difference was learned with fewer visits to each category than an arbitrary list. The real run has about 150 visits per category. A short run therefore favors a shared operation, but it can also end untrained.

## Semantic seed

- The seed gives 16 normal values. A small network turns them into the slot vectors. The draw is independent of the image noise.
- The result is one tensor per prompt and seed. The same tensor can serve all steps, planner passes and resolutions, which keeps the kind fixed across stages.
- A user who wants one seed can derive the 16 values from the image seed. Whether a separate seed is useful is a question of interface and not of principle.
- The same seed under another wording need not give the same kind. The experiment reports it and does not require it.

## Data

- **Source.** `training/slot-inventory.txt`: 138 categories in 21 domains, 1,796 names, after an [audit](../experiments/slot-inventory-audit.md). A language model wrote it for this project. No dataset was downloaded. No person has checked it, and some names fit more than one category.
- **Protection.** No name contains a listed concept of any evaluation hierarchy, development included, or names a relative of a listed plant. The loader removes such names, and tests also apply `contract.protected_names` and `contract.names_listed`. No training category equals an evaluation category.
- **Split of whole categories.** 102 training, 12 development, 12 near (same domains as training), 12 far (music, sport and maritime, without any training category). Categories with common members always train. 20% of the names in each training category are withheld.
- **The unit of evidence is the category.** The review's 3 unseen categories cannot separate transfer from luck. States of 24 unseen categories cost almost nothing.
- **Size.** About 1,080 names for training against 37.6 million trainable values. Storing the list is easy, so the unseen categories decide. An arm with half of the training categories shows whether more categories help.
- **More data, if needed.** The frozen language model can list kinds offline for more categories. This is a second step.

## Cost

Values from the real layer shapes, without weights. Times are estimates for one RTX PRO 6000 and were not measured.

| Item | Value | Basis |
|---|---|---|
| Encoding | About 9,000 short prompts, 5 to 10 min. With hashes, tap statistics and baselines 8 to 14 min | One prompt per pass, about 40 tokens |
| Stored states | Below 1 GB | 2,560 values per token |
| Work per step | 21 × 10¹² operations | 8 categories × 32 seeds, forward and backward, computed on the real configuration |
| Time per run | 15 to 35 min for 2,000 steps | Same work at a third of the nominal speed, and overhead |
| Memory | Below 25 GB | 8 GB encoder in bfloat16, below 0.5 GB fusion, 8.5 GB activations for one category (upper estimate), optimizer |
| Primary arm, with its evaluations | 22 to 45 min | Loading and 6 evaluations of about 1 min |
| Other three arms | 45 to 100 min | Two encoder arms and the separate generator |
| Images, only after a pass | 192, about 20 min | 6.1 s per image, measured on Turbo |
| Inference | One encoder pass over at most 4 rows, once per prompt and seed | Then 1 to 4 more text tokens in the image model |

SUBTEXT needed 1.3 H100 hours for its state loss alone and 42 hours for the full loss on its smallest model, with 65,612 prompts. The time in the review (10 to 30 minutes for training) is plausible for a small head. It is no evidence that such a head transfers.

## Assessment of the review's proposal

| Claim | Status | Reason |
|---|---|---|
| A learned module is not blocked by the failed search for natural plant signals | Accepted | A module can add the choice itself |
| The three conditions before training are already met | Two of three | Gap and sufficiency are shown. Kept context was not tested. It is an exit condition of a feasibility test and does not block it ([gates](../research-contracts.md#gates-for-learned-modules)) |
| Three slots of 12 × 2,560 values | Changed | 1 to 4 slots, 2,560 values each in the loss |
| Flow matching or discrete codes avoid the average | Accepted | They do not give knowledge of unseen kinds |
| Training needs no image model | Open | State loss alone was weaker in SUBTEXT |
| 3 unseen categories, pass at 2 of 3 | Rejected | Too few units. Also, `landforms` is a development hierarchy and was used before |
| Failure on unseen categories confirms a stored list | Rejected, also withdrawn by the reviewer | See the reading table in the protocol |
| Stage 0 must come first | Rejected for training | No choice in the training stages depends on it |

## Dependence on Stage 0

| Part | Needs Stage 0? |
|---|---|
| Encoding, training, stop rule on states | No |
| Image test of the slots against an unchanged Turbo | No |
| Comparison with the strongest other method | Yes. If an arm of Stage 0 shows more kinds, it becomes a baseline here |
| Combination with a method for scene variety | Yes |

## What would change this selection

- `moved` or the separate generator passes on far categories: use the simpler form.
- The arm without adapter passes: drop the adapter.
- States pass and images fail: add supervision through the image model, with one fixed target per seed.
- No arm passes on unseen categories, and training names work: more categories if the half-size arm is clearly worse, otherwise a transformer route.
