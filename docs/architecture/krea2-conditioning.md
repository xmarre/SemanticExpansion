# Krea 2 conditioning path

How text reaches the image in Krea 2, and where an intervention can act. Evidence classes follow [`research-contracts.md`](../research-contracts.md). Shapes, positions, scale and precision for a module that adds conditioning are in [`injected-conditioning.md`](injected-conditioning.md).

Sources, all **source facts** unless marked otherwise:

| Short name | Source |
|---|---|
| Krea | [krea-ai/krea-2](https://github.com/krea-ai/krea-2) `db3984f`: `encoder.py`, `mmdit.py`, `sampling.py` |
| ComfyUI | [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) `0044fea`: `comfy/ldm/krea2/model.py`, `comfy/text_encoders/krea2.py`, `comfy/text_encoders/llama.py` |
| diffusers | release 0.43.0: `transformer_krea2.py`, `pipeline_krea2.py` |

Statements marked *checked* also hold numerically on tiny models with random weights (`tests/test_interventions.py`, `tests/test_krea2_backend.py`, `tests/test_comfyui_parity.py`). That confirms the computation graph. It says nothing about what the trained weights do.

## Consequences for the research

1. **The conditioning is a sequence of 12-layer stacks. There is no pooled vector.** Text reaches the image only through joint attention. The modulation depends on the timestep alone.
2. **Text fusion is part of the image transformer and has no timestep input.** For one prompt the fused text is the same at every step and for every seed, up to the input of block 0. "After the encoder" is therefore several different sites. *Checked.*
3. **The encoder is causal.** In `tropical plants, a Heliconia plant` the tokens of `tropical plants` have the same states as in the generic prompt. Only the name tokens and the 5 template tokens after the prompt can carry the name. A swap of the category tokens at this point changes nothing. *Checked.*
4. **After the encoder, text tokens have no order.** The refiner blocks use no positions, and all text tokens share the position (0, 0, 0) in the image transformer. A permutation of text tokens with their mask gives the same output. Token count still matters. *Checked.*
5. **Several sites are equivalent for whole-token swaps.** The layerwise blocks, the projector and `text_in` treat each token separately. *Checked.*
6. **From the output of block 0 on, text rows have read the noisy image.** They can differ between seeds and steps, and they can carry layout information as well as meaning. *Checked.*

Points 3 to 5 remove many arms that would repeat one another.

## Tensor contract

`B` batch, `S` text tokens, `I` image tokens (4096 at 1024×1024). The image transformer has 28 blocks, width 6144, 48 query heads, 12 key/value heads and head size 128.

| Stage | Output shape | Mixes tokens | Mixes taps | Depends on seed or step |
|---|---|---|---|---|
| Qwen3-VL-4B `hidden_states[2, 5, ..., 35]` | `(B, S, 12, 2560)` | earlier tokens only | – | no |
| 2 layerwise fusion blocks | `(B*S, 12, 2560)` | no | yes, full attention | no |
| Projector `Linear(12, 1)` | `(B, S, 2560)` | no | collapses them | no |
| 2 refiner blocks | `(B, S, 2560)` | all text tokens, no positions | – | no |
| RMSNorm and 2-layer MLP (`txt_in`) | `(B, S, 6144)` | no | – | no |
| 28 blocks on `[text, image]` | `(B, S+I, 6144)` | all text and image tokens | – | yes |
| Final layer | image rows only | no | – | yes |

- Tap `k` is the input of decoder layer `k`, counted from 0, without the final norm. The last decoder layer and the final norm do not affect the image.
- Valid text tokens are the prompt and the 5 suffix tokens `<|im_end|> \n <|im_start|> assistant \n`. The 34 tokens of the system prompt and the user header are removed, although later tokens have read them.
- The text rows are discarded after the last block. A change of `block.27.text` therefore has no effect.
- The projector weights the 12 taps with one learned vector for all tokens. The layerwise blocks before it can still weight taps per token.

## Differences between implementations

| Topic | Krea, diffusers | ComfyUI | Effect |
|---|---|---|---|
| Padding | 512 tokens, suffix after the padding, boolean mask | no padding, no mask | Equal output. *Checked* |
| Mask argument | used | not used. `Krea2.extra_conds` does not pass it to the model (`comfy/model_base.py`), and `_forward` ignores it (lines 351 and 391) | Padded conditioning in ComfyUI would let padding act as text. *Checked* |
| Form of the mask | Krea closes padding as query and key. diffusers closes it as key only | – | None on valid rows, because nothing reads a padding row |
| Added conditioning tokens | need an open mask. Written rows with a closed mask have no effect | read as soon as they are present. `ConditioningConcat` appends them after the suffix | Equal output for equal tokens. *Checked* |
| Positions of added tokens | (0, 0, 0) | (0, 0, 0) | Equal. The place in the sequence has no effect |
| Encoder positions | count valid tokens only | no padding exists | Equal |
| Prompt length | truncated to 507 tokens | not truncated | Differs only for very long prompts |
| Stack layout | `(B, S, 12, 2560)` | flattened to `(B, S, 30720)` between nodes | Same data |
| Guidance | `cond + g * (cond - uncond)` | `uncond + s * (cond - uncond)` | `s = 1 + g`: Raw 4.5, Turbo 1 |
| Raw time shift at 1024×1024 | `mu = 0.906`, from resolution | fixed 1.15 unless a node changes it | Different default schedule for Raw |
| Timestep input | rounded to the model dtype, bfloat16 | float32 | The embedding input differs by up to about 2 on a scale of 1000. Turbo: 1.7 in steps 2, 4 and 5 (counted from 0), at most 1.1 in the others |
| Prompt weights `(word:1.2)` | – | disabled for this encoder | No effect in ComfyUI |

ComfyUI batches the conditional and unconditional passes only when both prompts have the same token count (`CONDRegular`). An intervention there must read `cond_or_uncond` and must not assume a fixed batch layout.

## Intervention sites

These names are used in the `site.name` field of intervention records.

| Site | Tensor | Notes |
|---|---|---|
| `taps` | `(B, S, 12, 2560)` | Encoder output. Swaps of single taps are possible here |
| `fusion.layerwise.0`, `.1` | `(B, S, 12, 2560)` | For whole-token swaps equal to `taps` |
| `fusion.projector` | `(B, S, 2560)` | For whole-token swaps equal to `taps` |
| `fusion.refiner.0` | `(B, S, 2560)` | First site where category tokens can carry the name |
| `fusion.refiner.1`, `text_in` | `(B, S, 2560)`, `(B, S, 6144)` | Equal to each other for whole-token swaps |
| `block.NN.text` | `(B, S, 6144)` | Text rows after block `NN`, 00 to 27. Step-specific |
| `block.NN.image` | `(B, I, 6144)` | Image rows after block `NN`. Step-specific |
| `block.attention` | attention mask | Removes chosen query–key edges |

The equivalences hold for copying a complete token state. They do not hold for partial strength, added vectors, single taps or random changes, because the stages between the sites are nonlinear.

States inside the encoder, before its later layers, are not implemented. A change there would also reach later tokens and later taps. It becomes useful if swaps at `taps` work and the open question is why the encoder does not produce such states itself.

## What a swap can and cannot separate

These are **hypotheses**. More than one can hold.

| Hypothesis | Prediction | Evidence against it |
|---|---|---|
| **H1** The encoder does not expose subordinate concepts for a generic prompt | A small change of generic states at `taps` toward one concept produces it. Unrelated and random changes of equal length do not | Random changes work as well, or generic states already allow many concepts and the choice is made later |
| **H2** Fusion suppresses information that the taps contain | A swap at `text_in` works at lower strength than the same swap at `taps` | Equal effect at both sites |
| **H3** The image transformer prefers dominant modes | The concept is chosen from the noise while the generic text stays constant. The mix of concepts does not change when text rows cannot read the image | Text rows after block 0 predict and transfer the concept better than image rows |

- A successful named-concept swap shows only that the site can control the concept. It does not show that the generic representation lacks the concept, because one generic state can be compatible with many concepts.
- A linear probe on generic encoder states cannot explain differences between seeds, because those states do not vary.
- H3 is compatible with a text-side remedy. A constant change of the text can move probability between modes of the image transformer.

## Integration into ComfyUI

| Site | Stable extension point |
|---|---|
| `taps` | Edit the conditioning tensor in a node, or wrap `WrappersMP.DIFFUSION_MODEL` for step-dependent changes |
| `text_in` | `post_input` model patch, which receives text, image and their position ids |
| Attention in blocks | `attn1_patch`, which can replace query, key, value, positions and mask |
| Attention output in blocks | `attn1_output_patch` |
| Encoder input | `embedding:name` in the prompt inserts fixed vectors of width 2560 before the first encoder layer ([frozen encoder](frozen-text-encoder.md)) |
| Fusion stages and complete block states | No patch exists. They need `add_object_patch` or an upstream change |

- Text fusion runs again at every step with the same input. An adapter at or before `text_in` could cache its result per prompt.
- Any registered model patch turns off ComfyUI's compiled block graphs for this model (`enable_graph`, line 386). The measured cost of an intervention must include that.
- LoRA key maps cover the fusion blocks, the projector and `txt_in`. A LoRA can change the fused states, so states captured without it are not valid with it.
- States captured in one precision or quantization are not assumed to be valid in another.
