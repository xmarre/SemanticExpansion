# Diversity interventions: do they expose unused semantic knowledge?

Scope: inference-time and small-adapter methods that raise the diversity of
text-to-image transformers, judged against one question. Does the method make a
generic prompt express subordinate concepts that the model can already render
when they are named, or does it raise sample diversity in general?

Evidence classes follow [`research-contracts.md`](../research-contracts.md):

- **Literature**: reported by the paper or model card.
- **Literature, derived**: calculated or deduced here from published equations or tables.
- **Source fact**: read in released code at the given commit.
- **Hypothesis**: not tested.

No result in this document was reproduced on a model.

## Summary

| Method | Acts on | Per-sample randomness added | What it is shown to change | Subordinate-concept evidence |
|---|---|---|---|---|
| Contextual repulsion | Text tokens between transformer blocks, early steps | No; samples in a batch repel each other | Feature diversity, composition, style | Qualitative only |
| DAVE | Spatial mean of image tokens, early steps | No; fixed scaling | Layout, colour, scale, texture | None |
| Krea 2 Turbo SDA LoRA | Turbo weights, first 2 of 8 steps | No; fixed weights | Feature and pixel distance between seeds | None |

**Conclusion.** None of the three measures subordinate-concept coverage. The
available evidence supports "raises general diversity". It neither supports nor
excludes "exposes unused semantic knowledge". Contextual repulsion is the most
informative probe, because it acts on the text stream after that stream has mixed
with the image.

All three keep the added operation deterministic given the initial noise (and,
for repulsion, given the batch). They still report more variation between seeds.
Per-sample semantic randomness is therefore not a precondition for higher
diversity. Whether it is needed for subordinate-concept coverage is open.

## 1. Contextual repulsion

Dahary, Koren, Garibi, Cohen-Or. *On-the-fly Repulsion in the Contextual Space
for Rich Diversity in Diffusion Transformers.* arXiv:2603.28762v2, 3 June 2026.
Text read in full; figures not inspected.

### Formulation (Literature)

For sample *i* in a batch of *B*, flatten the text tokens after block *l* into
one vector `c_i`. Then:

```
K_ij  = cos(c_i, c_j)
L_div = - sum_k  lambda_k log lambda_k        lambda = eigenvalues of K / B
c_i  <- c_i + (eta / M) * dL_div / dc_i       repeated M times per block
```

- The text encoding is reset to the same prompt encoding at every timestep.
- No backpropagation through the model is needed.
- `M` is 50 for FLUX.1-dev and 100 for SD3.5.
- Active steps: first 1 of 20 (FLUX.1-dev), first 4 of 28 (SD3.5-Large), first 1 of 4 (SD3.5-Turbo).
- `eta` spans 5e2 to 8e9 and is tuned per model.
- FLUX dual-stream blocks: text tokens only. FLUX single-stream blocks: **all** tokens.
- SD3.5-Large: applied to both guidance branches.

### Evidence (Literature)

- FLUX.1-dev, 1,000 COCO prompts, groups of 4: Vendi 1.780 to 1.898 at the
  largest tabulated `eta`; ImageReward 1.075 to 1.070; VQAScore 0.883 to 0.880.
- Runtime increases by 24% to 32% (derived from Table 1).
- User study, diversity question: preferred over the base model (71.6% to
  12.9%). SPARKE was judged more diverse than this method (53.1% to 34.4%), with
  much lower quality.
- Interpolating block-level text tokens between two seeds of "a person with
  their pet" moves the pet from dog-like to cat-like. Two prompts, qualitative.

### Assessment (Literature, derived)

- The method changes the joint distribution of a batch. It has no effect at batch
  size 1. Images in one batch are not independent samples, so the batch is the
  statistical unit.
- The text calls `L_div` the *negative* entropy, but Equation 4 is the positive
  entropy and Equation 2 ascends it. An implementation that follows the wording
  and descends Equation 4 reduces diversity.
- The gradient is zero when all samples have identical text tokens. This holds
  before the first block that mixes text and image.
- Table 8 is not internally consistent for SD3.5-Turbo. Repulsion in all blocks
  gives Vendi 1.764, below each third of the blocks alone (1.878, 1.947, 1.765).
- The objective is unsupervised. The authors state that it gives no direct
  control over which attributes vary.

### Transfer to Krea 2

- (Source fact) Krea 2 has 28 single-stream blocks and no dual-stream blocks. Text tokens
  are the first `txtlen` positions of the combined sequence. `Comfy-Org/ComfyUI`
  at `0044fea85e`, `comfy/ldm/krea2/model.py:239,354,365`.
- (Literature, derived) Text-only repulsion inside single-stream blocks is not tested by the paper.
  Text-only and all-token variants must be separate arms.

### Implementations (Source fact)

- The paper gives a project page. No official code release was found.
- `Hyun-Puer/ComfyUI-ContextualRepulsion` (commit `b1202d3`) is **not** an
  implementation of the published method:
  - `nodes.py:135` modifies `c_crossattn` before the transformer runs. The paper classifies
    interventions at that point as upstream and argues against them.
  - `repulsion.py:50` computes `-(lambda * log(lambda)).sum()`, which is the positive
    entropy. `nodes.py:125` then subtracts the gradient. That update lowers the entropy. A numerical check
    of this update rule on synthetic vectors confirmed the direction.
  - From identical embeddings, large steps can still separate samples, because
    added noise breaks the symmetry and the step overshoots. Any visible effect is
    then closer to noise injection than to repulsion.

## 2. DAVE

Kwon, Lee, Choi. *Breaking the Lock-in: Diversifying Text-to-Image Generation via
Representation Modulation.* arXiv:2606.06813v1, 5 June 2026, ICML 2026. Text read
in full; figures not inspected.

### Formulation (Literature)

For image tokens `h` after block *l*, with spatial mean `mu`:

```
h' = alpha * mu + (h - mu)        for t < tau and l in L
```

- Defaults: `alpha` 0.5 (SD3, SD3.5) or 0.2 (FLUX.1-dev, SANA1.5); `tau` 0.15 or 0.2.
- `L` is the set of blocks whose spatial mean has cross-seed cosine similarity of
  at least 0.99, without the final blocks.
- Fixed blocks used: 5 (SD3, SD3.5), 30 (FLUX.1-dev), 13 (SANA1.5).

### Evidence (Literature)

- In SD3 block 5, the spatial mean holds 51.2% of the energy and is nearly
  identical across seeds. Cross-seed similarity falls from 0.975 in early steps to
  0.756 in late steps.
- SD3.5, ImageNet labels: recall 0.259 to 0.649, Vendi 1.71 to 2.33, precision
  0.860 to 0.809.
- Block-dependent changes are described as colour, size and texture.
- The paper defines diversity as variation in under-specified visual factors such
  as layout and style, with prompt semantics preserved.

### Assessment (Literature, derived)

- **Low guidance recovers 34% to 99% of the recall gain.** Table 1 includes
  guidance 2 as a baseline:

  | Model, data | Recall: default / guidance 2 / DAVE | Share of gain | Vendi: default / guidance 2 / DAVE |
  |---|---|---|---|
  | SD3.5, ImageNet | 0.259 / 0.511 / 0.649 | 65% | 1.71 / 2.05 / 2.33 |
  | FLUX.1-dev, ImageNet | 0.315 / 0.406 / 0.510 | 47% | 1.88 / 2.09 / 2.26 |
  | SANA1.5, ImageNet | 0.162 / 0.285 / 0.525 | 34% | 1.59 / 1.80 / 2.20 |
  | SD3.5, COCO | 0.255 / 0.428 / 0.492 | 73% | 2.29 / 1.83 / 2.55 |
  | FLUX.1-dev, COCO | 0.221 / 0.293 / 0.294 | 99% | 1.68 / 1.73 / 1.87 |
  | SANA1.5, COCO | 0.204 / 0.315 / 0.455 | 44% | 1.60 / 1.81 / 2.08 |

  Values are for the fixed-block setting. DAVE still exceeds low guidance in
  every row. A guidance sweep is a required reference for any claim of improved
  coverage.
- **Vendi is not a stable coverage proxy.** In Table 6 the unmodified SD3 rises
  from 2.54 to 4.19 as guidance rises from 3 to 10, while recall stays between
  0.015 and 0.052. In Table 1, guidance 2 lowers Vendi on COCO with SD3.5 and
  raises it in the other five rows.
- **No norm-matched control is reported.** The experiments do not separate the
  effect of the spatial mean from the effect of any early perturbation of equal
  size.
- **The theory gives an upper bound, not a cause.** Theorem E.7 also assumes that
  the velocity difference in the mean subspace depends only on the state
  difference in that subspace (Equation 15). This excludes influence from spatial
  detail on the mean. The Lipschitz argument in the footnote does not justify that
  stronger condition.
- **The mechanism is ambiguous for this project.** The paper argues that the mean
  carries the global semantics tied to the prompt. Attenuating it can release
  alternative subordinate modes, or it can weaken the prompt. The in-category rate
  separates the two readings.

### Transfer to Krea 2 (Literature, derived)

- The FLUX candidate blocks 19 to 40 fall in the single-stream part if blocks are
  numbered across both stages. The method is then already shown to act in
  single-stream blocks.
- Only image tokens may be averaged. In Krea 2 they follow the text tokens in the
  combined sequence.
- For the 8-step Turbo schedule, 15% to 20% of the steps is 1 to 2 steps. Blocks
  must be calibrated again for Raw and Turbo.

### Implementation (Source fact)

`daheekwon/DAVE` (commit `a8e4c88`, MIT) is the official code. It covers SD3 only.
The operation matches Equation 5 and is applied to the whole batch, so both
guidance branches change (`diffusers-dave/transformer_sd3.py:254-268,357-359`). The demo notebook uses block 1, which is neither the
paper's fixed block nor a member of its SD3 candidate set.

## 3. Krea 2 Turbo SDA LoRA

`F16/krea2-turbo-sda` on Hugging Face. Source: the model card, read through a
page-reading tool and not as raw text. No paper, training script or training
configuration was found in the repository listing.

### Method (Literature)

- Student: Krea 2 Turbo with a rank-32 LoRA. Teacher: Krea 2 Raw.
- One training image is noised with two noises `z1`, `z2` at sigma 0.9567.
- `L_div = 1 - cos(dS, dT)`, where `dS` and `dT` are the student and teacher
  changes in predicted clean image between the two noises, compared in CLIP
  ViT-H/14 features.
- An additional self-anchor term uses a Huber loss. Five candidates are scored
  and only the best-aligned one is trained.
- 109 images, 200 steps, learning rate 2.5e-4.
- The LoRA must be switched off after step 2 of 8. Active for all steps, it
  degrades quality.

Not stated by the card, as far as could be determined: loss weights, feature
pooling, captions, image content, and the full list of evaluation prompts.

### Evidence (Literature)

10 prompts with 16 seeds each: pairwise CLIP distance 0.0296 to 0.0548, pairwise
L2 distance 0.2281 to 0.3167, HPSv2.1 0.2990 to 0.2987. These are the author's own
measurements.

### Assessment (Literature, derived)

- The objective aligns the student's response to noise with the teacher's. It
  restores behaviour of Raw. Nothing in the objective rewards concepts that Raw
  does not already produce from the same noise, so Raw is the expected ceiling.
- `L_div` compares directions only. It does not fix the size of the change.
- It is a test of the distillation explanation, not a solution to a gap that Raw
  shares.
- (Literature) The author states that the LoRA was trained on Turbo and probably does not
  suit Raw combined with a Turbo LoRA.

## 4. Closer prior work

These sources were read as extracted web summaries, not in full. Verify any detail
against the paper before relying on it.

| Work | Relevance | Limit for this project |
|---|---|---|
| DIMCIM, arXiv:2506.05108 | Scores default behaviour and on-request ability separately. Reports attributes that are rare by default but rendered on request. | Attributes of 30 COCO objects, not subtypes |
| ELROND, arXiv:2602.10216 | Finds directions for a concept token from the model's own samples, by gradients to the text embedding. Reports a norm-matched random control. | Subtype evidence is qualitative; about 10,000 gradients per concept |
| SliderSpace, arXiv:2502.01639 | Finds directions within one concept by PCA on CLIP features and trains one LoRA per direction. Activates about 3 at random. | Per-concept training; coverage of named subtypes not counted |
| Concept Reachability, arXiv:2505.19313 | Learned steering vectors reach some concept combinations that prompting does not. | Mostly synthetic data; needs reference images |
| Distilling Diversity and Control, arXiv:2503.10637 | Teacher for the first step, student afterwards, restores feature diversity in SDXL-DMD. | Feature diversity only |
| ReSeed, arXiv:2610.37110 | Fixed per-channel biases in the first student step raise diversity in SD3, SD3.5 and FLUX students. | Authors state that semantic modes are not measured |
| SHIFT, arXiv:2604.09213 | Steers text tokens in FLUX dual-stream blocks. Early steps matter most. | Single-stream blocks avoided as less stable |

ReSeed is direct evidence that a deterministic intervention, identical for every
sample, can raise variation between seeds.

ELROND and SliderSpace are the closest existing methods to the project goal.
(Hypothesis) Both learn from images that the generic prompt already produces, so they may
miss a subordinate concept that this prompt almost never samples.

## 5. Implications for experiments

### Criterion for "exposes unused knowledge" (Literature, derived)

An intervention meets the criterion only if all of these hold:

1. Named prompts show that the model renders the subordinate concept.
2. The generic prompt produces it rarely or never at the native settings.
3. Under the intervention, the generic prompt produces it more often.
4. The in-category rate, the remaining prompt content and the rendering fidelity hold.
5. Hybrid or unidentifiable outputs do not explain the gain.
6. The gain exceeds that of lower guidance at matched prompt adherence.

Higher Vendi, CLIP distance, LPIPS or recall alone meets none of these conditions.

### Discriminating predictions (Hypothesis)

| Observation | General diversity | Exposed knowledge |
|---|---|---|
| Layout and style vary, subordinate mix unchanged | Expected | Not expected |
| Rare but renderable concepts gain share | Not expected | Expected |
| In-category rate falls as coverage rises | Prompt weakening | Not expected |
| Norm-matched random perturbation gives equal coverage | Expected | Not expected |
| Turbo gains only up to the level of Raw | Distillation loss restored | No new exposure beyond Raw |

### Same-prompt donor (Hypothesis)

Text states after the first transformer block differ between seeds, although the
input conditioning does not. Two tests follow:

- **Natural flow:** predict the subordinate concept of unmodified generic runs
  from the text states at a block. Compare with prediction from image states at the
  same block and step.
- **Sufficiency with natural states:** move text states from a generic run that
  shows concept X into a generic run that shows concept Y. Tokens, mask, positions
  and template match, and no named concept enters.

If the text states neither predict nor transfer the concept, the text stream after
the first block is not where the concept is selected, and text-side repulsion is a
weak candidate. A transfer also moves layout information, so layout must be scored
separately.

### Required controls (Literature, derived)

- Guidance sweep on Raw.
- Norm-matched random perturbation at the same site and steps.
- Batch-level resampling for batch-coupled methods.
- Deterministic and stochastic interventions as separate arms.
- Separate calibration for Raw and Turbo.

## 6. What would change this assessment

- A subordinate-concept count under any of the three methods.
- An official contextual repulsion release that differs from the published text.
- The training code of the SDA LoRA.
