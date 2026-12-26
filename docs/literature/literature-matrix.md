# Literature matrix

Reading status: **full** = full text read, figures not inspected; **main** = main
methods and results read, appendices in part or not at all; **summary** = read
only through extracted web summaries. Check a value from a **summary** row in the
paper before a design depends on it.

Consequences for adapter design are in
[`../architecture/adapter-routes.md`](../architecture/adapter-routes.md).

## Diversity, steering and evaluation

| Work | Status | Model | Intervention site | Method | Training | Causal evidence | Evaluation | Main limits | Code | Use here |
|---|---|---|---|---|---|---|---|---|---|---|
| Baryshnikov, Ryabinin, *Hypernymy Understanding Evaluation of Text-to-Image Models via WordNet Hierarchy*, arXiv:2310.09247v1 | main | GLIDE, LDM, SD 1.4, SD 2.0, unCLIP | None | In-Subtree Probability, Subtree Coverage Score | None | None; correlations only | ImageNet classifier on WordNet subtrees; user study | Limited to ImageNet-1k classes; coverage score rises with sample count and noisy images | `yandex-research/text-to-img-hypernymy`; not run | Metric design |
| Toker et al., *Diffusion Lens*, ACL 2024 | main | SD 2.1, DeepFloyd IF | Text encoder layers | Render images from intermediate layers through the final layer norm | None | Layer substitution | Human and GPT-4V questions | Named concepts only; T5 and CLIP differ | Not checked | Layer-wise reading of the encoder |
| Park, Choe, Veitch, *The Linear Representation Hypothesis and the Geometry of LLMs*, arXiv:2311.03658v2 | main | LLaMA-2 7B, Gemma | Final context representation | Counterfactual directions, causal inner product | None | Steering changes the target logit and leaves separable concepts | 27 mostly binary concepts | thing-to-part has no linear direction; no hierarchy or images | `KihoPark/linear_rep_geometry`; not run | Warning on Euclidean similarity |
| Shabalin et al., *Interpreting Large Text-to-Image Diffusion Models with Dictionary Learning*, PDF without version | main | FLUX.1 Schnell | Residual stream, image tokens | TopK sparse autoencoder, ITDA | Autoencoder, 30k steps | Activation addition | Automated interpretability, qualitative steering | Steering works only when the prompt relates to the feature; whitening needed | `neverix/fae`, `kisate/flux-saes-gpu`; not run | Feature dictionaries in a transformer |
| Tinaz, Fabian, Soltanolkotabi, *Emergence and Evolution of Interpretable Concepts in Diffusion Models*, arXiv:2504.15473v2 | main | SD 1.4 | Cross-attention block updates | Timestep-specific sparse autoencoders | Autoencoder, 200k prompts | Spatial and global feature edits | Segmentation overlap, qualitative edits | Skip connections bypass edits; category identity not tested | `berktinaz/stable-concepts`; not run | Timing of interventions |
| He et al., *CASL: Concept-Aligned Sparse Latents*, arXiv:2601.15441v1 | main | DDPM++, DDPM, iDDPM U-Nets | U-Net bottleneck | Supervised map from sparse latents to concepts | Autoencoder and a map per concept | Single-latent edits | Editing Precision Ratio, LPIPS, ArcFace | Narrow image domains; per-concept training | Not checked | Target against non-target change metric |
| Dahary et al., *On-the-fly Repulsion in the Contextual Space*, arXiv:2603.28762v2 | full | FLUX.1-dev, SD3.5-Large, SD3.5-Turbo | Text tokens between blocks | Entropy ascent across the batch | None | Site, block and step ablations | Vendi, ImageReward, VQAScore, KID, user study | Batch-coupled; no subtype measure | No official code found | Probe of the text stream |
| Kwon, Lee, Choi, *Breaking the Lock-in* (DAVE), arXiv:2606.06813v1 | full | SD3, SD3.5, FLUX.1-dev, SANA1.5 | Spatial mean of image tokens | Early attenuation | None | Strength, block and step ablations; no norm-matched control | FID, precision, recall, Vendi, CLIP | Low guidance recovers much of the gain | `daheekwon/DAVE`, SD3 only; read, not run | Probe of the image stream |
| `F16/krea2-turbo-sda` model card | summary | Krea 2 Turbo | LoRA, first 2 of 8 steps | Align seed response with Raw | 200 steps, 109 images | None reported | CLIP and pixel distance, HPSv2.1 | Author-reported; no training code found | Weights only | Test of the distillation explanation |
| Teotia et al., *DIMCIM*, arXiv:2506.05108 | summary | LDM 2.1, LDM 3.5L, FLUX.1-dev, Flow-Int | None | Default against on-request attribute scores | None | None | VQAScore | Attributes, not subtypes | `facebookresearch/DIMCIM`; not checked | Closest evaluation design |
| Skierś et al., *ELROND*, arXiv:2602.10216 | summary | SDXL, SDXL-DMD, FLUX.1 Schnell | Concept-token embedding | PCA or sparse autoencoder on conditioning gradients | Per concept | Norm-matched random control | DreamSim, FID, VLM, user study | Costly gradients; leakage between subjects | None found | Closest discovery method |
| Gandikota et al., *SliderSpace*, arXiv:2502.01639 | summary | SDXL-DMD and others | LoRA in cross-attention | PCA on CLIP features | One LoRA per direction | Slider activation | DreamSim, FID, user study | Bias of the feature encoder | Not checked | Per-concept baseline |
| Aparicio Rodriguez et al., *Concept Reachability in Diffusion Models*, arXiv:2505.19313 | summary | Small U-Net, SD 1.5 | Prompt space, U-Net bottleneck | Learned steering vector | Per concept, reference images | Steering against prompting | Classifier accuracy | Mostly synthetic | Not checked | Steering reaches what prompting misses |
| Gandikota, Bau, *Distilling Diversity and Control in Diffusion Models*, arXiv:2503.10637 | summary | SDXL and distilled variants | First sampling step | Teacher first step, student after | None | Step replacement | FID, DreamSim | Feature diversity only | Not checked | Diagnostic for Turbo |
| Tang et al., *A First-Step Bias Restores Lost Diversity* (ReSeed), arXiv:2610.37110 | summary | SD3, SD3.5, FLUX, Wan 2.1 students | Block outputs, first step | Fixed per-channel bias | Small regression on teacher trajectories | Step replacement | DINOv3 distance, FID | Semantic modes not measured | Not checked | Deterministic intervention precedent |
| Konovalova, Kuznetsov, Alanov, *SHIFT*, arXiv:2604.09213 | summary | FLUX.1 dev and Schnell | Text tokens, dual-stream blocks | Contrastive steering vectors | None | Block and step ablations; no random control seen | Concept removal, FID | Single-stream blocks avoided | Not checked | Transformer text steering |

## Learned expansion of a short prompt

No work in this table measures how many subordinate concepts a generic prompt
shows, and each learned method uses one rewrite per prompt.

| Work | Status | Model | Where it learns | Teacher signal | Training | Generalization evidence | Main limits | Code | Use here |
|---|---|---|---|---|---|---|---|---|---|
| Abdulrahman, Poupart, Kothawade, *Rewriting Without a Rewriter* (SUBTEXT), arXiv:2611.38550 | summary | SD3.5-M; FLUX.2-klein; Qwen-Image-2.1 | Rank-64 LoRA on the text encoder. 96 padding positions after the prompt become slots | Velocity of the frozen generator conditioned on the rewrite, at states of the student. Plus a set loss: Hungarian matching of slots to base-encoder states of the added words | 65,612 prompts, 1,300 steps of 64; 42 H100-hours on SD3.5-M. Set loss alone: 1.3 | Held-out test cells; the adapter transfers to SD3.5-L and FLUX.1-schnell. Slots of another prompt lower the reasoning score | Deterministic. Set loss alone is worse than the full loss (-3.5 elaboration, -2.8 reasoning) | No repository found | **Closest prior art to semantic slots** |
| Lin et al., *PE-OPSD: Internalizing Prompt Enhancement into Flow-matching Models*, arXiv:2609.36638 | summary | SD3.5-M, Z-Image, Z-Image-Turbo, FLUX.2-klein, Qwen-Image | Rank-64 LoRA on the generator | Velocity of an averaged copy that reads the enhanced prompt, at states of the student | 1,000 steps of 64 at 512 px; 4.0 h on 8 to 32 A100 for Z-Image-Turbo | GenEval families | Deterministic, no diversity measure | `sleepy1231/PE-OPSD` at `b3d0cad`: README only | **Closest prior art to transformer self-distillation** |
| *D-OPSD*, arXiv:2605.05204 | summary | Z-Image-Turbo | Full generator | The same network with the target image as extra input, at states of the student | About twice the time per iteration of plain fine-tuning | Not relevant | No diversity measure | Not checked | Plain fine-tuning on noised images disturbs few-step models |
| Ruan et al., *PromptMoG*, arXiv:2511.20251 | summary | SD3.5-L, FLUX.1-Krea-dev, CogView4, Qwen-Image | Nothing. Samples a Gaussian mixture around the prompt embedding, once per image | None | None | Four generators | No few-step model, no subtype measure; Inception-based Vendi almost unchanged | `basiclab/PromptMoG` at `80e7c78`; not run | Name-free control for a learned generator |
| *Exploratory Decoding*, arXiv:2612.03587 | summary | Qwen3-8B, Llama-3-8B (text only) | Soft prompts of a frozen language model | Text that the model writes itself for seed concepts | Soft prompts only | Held-out tasks of the same domain | Domain-specific prompts; text output | `KaihuaTang/ExploratoryDecoding`; not checked | Soft tokens can select different answers of a frozen language model |
| *LoRA-MCL*, arXiv:2507.10419 | summary | Qwen2-Audio (text output) | Several LoRAs, the best one per example learns | Ground truth | Small share of the gradient for the losers against collapse | Captioning, translation | Heads can collapse | Not checked | Avoids the mean of several valid targets |
| *T-DIG*, arXiv:2610.29003 | summary | Qwen3.5 rewriters for four generators | LoRA on a separate language model | Set reward: diversity on a requested axis, with limits on alignment and quality | Reinforcement learning | Held-out metrics | Writes prompts at runtime; the user names the axis | `neulab/t-dig` weights; not run | Reference with explicit prompts; reward design |

## First-step and score-distillation work

| Work | Status | Finding | Limit for this project |
|---|---|---|---|
| Sadat et al., *CADS*, arXiv:2310.17347v4 | summary | Noise on the condition, reduced over the steps. Stable Diffusion: recall 0.25 to 0.37. On SD3.5-Large-Turbo, measured in arXiv:2606.06813v1, Table 5: recall 0.384 to 0.423, Vendi 1.383 to 1.565 (DAVE: 0.431, 1.643) | Own experiments mostly with 100 sampling steps. No subtype measure |
| Bartkowiak et al., *Fast and Useful*, arXiv:2610.32512 | summary | Rank-32 first-step adapter that moves the student to a state of the **unguided** base. A classifier trained on the images reaches 43.8% against 17.1% (FLUX.2-klein, ImageNet-100). On Z-Image-Turbo 35.1%, against 25.1% with that model's SDA adapter | The class name is always in the prompt. Shows useful variation inside a named class |
| Wu et al., *DP-DMD*, arXiv:2602.03139v2 | summary (abstract) | Teacher prediction loss on the first step, distribution matching on the others | A distillation recipe, not a repair of a finished model |
| *Analyzing and Stabilizing Classifier Score Distillation*, arXiv:2612.35009 | summary (abstract and a machine-written overview) | The identifier resolves. In a 2D example with 16 modes, finer conditions recover more modes | See the corrections below |
| *Don't Settle at the Mode*, arXiv:2606.27371 | summary (abstract) | Spreads features over a batch, then projects them back | Coupled to the batch. No subtype result seen |

## Work on Krea 2 itself

| Source | Status | Finding | Limit |
|---|---|---|---|
| `krea-ai/krea-2` at `db3984f`, `README.md:110`; Raw model card; technical report | source, summary, summary | Raw is undistilled **and not post-trained**. Turbo is post-trained and distilled. The report lists supervised fine-tuning, preference optimization and reinforcement learning before distillation with TDM, which was chosen over DMD-type methods | No public checkpoint with post-training and without distillation was found |
| `harukimix/KreaSeedVarianceEnhancer` at `1515d23` | source | Uniform noise on 50% of the encoder values, amplitude one global standard deviation, first 25% of the steps | No measurement |
| `Nrgte/sd_forge_krea2turbo_variance` at `616ee44` | source | Gaussian noise of 1.2 standard deviations in the first step only | No measurement |
| `fblissjr/krea-explorations` at `5c96257`, `docs/two_sampler_split.md`, `docs/findings.md` | source of the text, results by eye | With 2 or 3 of 8 steps from Raw, the composition differs between seeds. States of encoder layers 23 to 32 render alone, layers 2 to 11 do not | One author, few prompts, FP8, no species measure |

## Corrections to claims about this literature

"Holds" means that the source says it. It does not mean that the finding transfers to Krea 2.

| Claim | Check | Result |
|---|---|---|
| arXiv:2612.35009 explains why generic categories collapse in distilled models such as Turbo | The accessible text studies SD3.5 and FLUX.2-klein, reports preference scores and distance to the teacher, and no diversity over seeds. Its overview says that the result does not prove that more specific prompts improve distillation. Krea reports TDM | **Not supported.** An analogy that motivates a test |
| Raw against Turbo isolates distillation | Raw is also not post-trained | **Wrong.** Differences belong to post-training, distillation, or both |
| Step 0 is pure noise and cannot be trained; the ReSeed bias and the SDA adapter act on the same step | ReSeed adapts the first student step, which starts from pure noise. SDA trains at sigma 0.9567, the second step | **Wrong** |
| ReSeed restores about 90% of the lost diversity | 89.8% for FLUX.1-dev, 56.2% for Wan 2.1 video. On SD3-M and SD3.5-M the student ends above the teacher | **Holds for one model.** The measure is DINO distance, not subtypes |
| The CADS baseline in arXiv:2603.28762v2 is broken, because a noise scale of 1e-20 still destroys the prompt | With full rescaling (`psi = 1`) and `gamma = 0`, the CADS formula gives pure noise with the statistics of the prompt, and the scale cancels. Checked numerically. This explains why the FLUX rows for 1e-20 and 1e-18 are equal | **Not shown.** The tested range is not a useful one, but the numbers follow from the published formula |
| The SDA adapter for Krea 2 Turbo is trained only at sigma 0.9567, runs in steps 0 to 1 and does not change prompt semantics | Model card: one node at 0.9567, active for the first 2 of 8 steps, diversity "is per-prompt across seeds; it does not change prompt semantics". Measured with CLIP and pixel distance on 10 prompts with 16 seeds | **Holds.** The statement on semantics is the author's description, not a test of subordinate concepts |
| Equation 4 of arXiv:2603.28762v2 is called negative entropy but is the positive entropy; Table 8 repeats a row of Table 7 that does not fit | Read in the text. For SD3.5-Turbo, "All blocks" equals the last quarter of the schedule, 1.764 and 0.829 | **Holds** |
| Low guidance recovers 34% to 99% of the recall gain of DAVE; the random-block variant has a higher recall than the fixed block on FLUX.1-dev | Tables 1 and 5 | **Holds** |
| Autoencoders on FLUX.1 Schnell have more than 99% dead features without whitening | Read in the text; less than 30% with whitening | **Holds** for FLUX.1. It does not measure Krea 2 |
| Border activations in arXiv:2504.15473v2 match a border effect in Krea 2 | The paper describes features of sparse autoencoders on SD 1.4 and suspects an artifact of their training | **Analogy only** |
| Diffusion Lens explains why a generic term stops early in specificity | The paper follows named concepts through layers. It has no test with a generic term that should yield a specific kind | **Not in the paper** |
| CASL needs 1,000 real images per concept and about 6 h of training | Read in the text | **Holds** |
| DIMCIM: correlation of 0.85 with the diversity of the training images, and less default diversity in larger models | Abstract | **Holds**, for attributes and not for subtypes |

## Unavailable

*DiffuSteer: Conditional generative steering of large language models in activation
space* has a ScienceDirect record (PII S0925231226019636). The page could not be
opened and no open copy was found. No statement about its method is made here.
