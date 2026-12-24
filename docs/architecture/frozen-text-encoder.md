# What the frozen Qwen3-VL-4B can add to Krea 2

Krea 2 uses the states of a complete language model, but only to read the prompt. This report says which further computation the installed files allow, how its result can reach the image model, and which variants are only prompt expansion. Source revisions are those of [`krea2-conditioning.md`](krea2-conditioning.md). Shapes and scale are in [`injected-conditioning.md`](injected-conditioning.md).

**Conclusions**

1. **The language model is complete.** All 36 layers, the final norm and the output matrix are available in the FP8 file and in ComfyUI. No download is needed.
2. **Sampling tokens inside the encoder is prompt expansion, even if no word is shown.** The states of sampled tokens are equal to the states of the same words in a prompt. *Checked.*
3. **The strongest variant is a small set of learned input vectors with a random part**, placed after the prompt and read at the 12 taps. The pretrained layers compute the states, so a module does not have to generate 30,720 consistent values per token. It is not tested on Krea 2.
4. **One risk can be tested without training:** whether late taps alone can carry a kind. The input vector is the same for every category, so the early taps of a selector cannot hold a name.

## Available parts

| Part | Finding | Evidence |
|---|---|---|
| Decoder | 36 layers, width 2560, 32 heads, 8 key/value heads, head size 128 | **Source fact**, and the strict load of the file in every run |
| Local file | 398 language tensors and 315 vision tensors. All expected language tensors are present, none has a wrong shape | **Recorded header check** of `qwen3vl_4b_fp8_scaled` (`semantic_expansion/vision_header.py`), not repeated here |
| Output matrix | No separate tensor. The published configuration ties it to the input embedding (`tie_word_embeddings = true`). ComfyUI also declares it as tied (`Qwen3VL_4BConfig`, `lm_head = False`) and multiplies by the embedding (`BaseQwen3.logits`) | Header check and **source fact** |
| Final norm | Present and applied before the output matrix. **Not** applied to the taps | **Source fact** |
| Taps | Input of decoder layers 2, 5, ..., 35. Layer 35 and the final norm run, but their result does not reach the image | **Source fact** |
| Causal mask | Always applied. Later tokens never change earlier states | **Source fact**, *checked* on real weights: category rows differ by exactly 0 |
| Positions | Rotary, theta 5,000,000, three equal axes for text. They count valid tokens only | **Source fact** |
| Prompt trim | The first 34 tokens are removed after encoding. The rest is kept, including tokens added after the prompt | **Source fact** |
| FP8 | Weights are rounded. ComfyUI and this project compute in higher precision. The effect on next-token probabilities is **not measured** | |

In ComfyUI, the loader type `krea2` gives a complete text generator: `Krea2Qwen3VLClipModel` inherits `generate`, and the text generation node can use it. Two things are missing there:

- `generate` returns token ids and no states. The forward function can return all taps together with a key/value cache, so a custom node can collect them.
- Text generation uses the default chat template and not the Krea 2 template. A continuation for conditioning must build its own input.

ComfyUI also accepts vectors in place of tokens. `embedding:name` in a Krea 2 prompt inserts rows of width 2560 before the first layer. So a **fixed** set of learned vectors needs no new code. Vectors that depend on a semantic seed need a node.

## Where added input can stand

| Position | Reads | Changes in existing rows |
|---|---|---|
| Before the prompt | The template | All prompt and suffix states |
| After the prompt, before the suffix | Template and complete prompt | Only the 5 suffix states |
| After the suffix | Template, prompt and `assistant` header | None |

- After the prompt is the place of the names in all successful tests. It is the first choice.
- **Keep the suffix states of the plain prompt.** Added names worked with an unchanged suffix in 15 of 16 images, and suffix states alone gave 0 of 8. Then the module only adds rows, and removing the rows gives exactly the original output.
- After the suffix is the position where the language model would normally answer. Krea 2 does not see such states in its documented prompt path, so this place is further from known conditioning. In Krea 2 itself the order has no effect.
- In diffusers, the mask must be open for the new rows. ComfyUI reads every row that is present. The 34-token trim does not affect them.

## When is it prompt expansion?

Test: **is there a sequence of vocabulary tokens whose ordinary encoding gives the same conditioning, and does the module choose it at inference?** If so, it is prompt expansion, whatever the interface shows. Showing or not showing the words makes no difference.

| Variant | Mechanism | Verdict |
|---|---|---|
| Sample words, encode the longer prompt | Text rewriting | Prompt expansion |
| Sample token ids in the encoder and keep their states | Equal states, saved by the cache. *Checked* on a small model with random weights | **Prompt expansion in disguise.** Useful as a baseline and as offline supervision |
| Feed the probability-weighted mean of token vectors | A mixture of vocabulary vectors | Borderline. For pretrained language models the mixture is reported to be nearly one token, and mixed inputs collapse to one prediction in the last layers ([2604.06374](https://arxiv.org/abs/2604.06374), other models and tasks). Then it acts like the row above |
| Feed the last state back as the next input | Recurrent latent computation | Internal. The model was not trained for such inputs, and the state has another scale than an input vector. It needs training |
| Learned input vectors, equal for all categories, with a random part | Pretrained layers read the prompt from these positions | **Internal.** No vocabulary token, no name and no category list in the module |
| Low-rank adapter in the encoder | Changes how these positions are computed | Internal, if the prompt rows keep their original states |
| Noise on existing states | No choice is computed | Internal, but random directions gave no reliable kinds so far |

The boundary has a limit: a learned vector can end up close to one word. A check is therefore part of the evaluation. Compare the vectors with the vocabulary, and read the next-token distribution after them as a diagnostic.

## Preferred variant: stochastic selector rows

```
prompt tokens ── frozen encoder ──► prompt and suffix states (unchanged)
semantic seed ─► small network ─► m input vectors (m × 2560)
                                      │ after the prompt
                                      ▼
                  frozen encoder, reading the cached prompt
                                      ▼
                  12 taps at m rows (m × 12 × 2560) ─► added to the conditioning
```

| Question | Answer |
|---|---|
| Is a mask or position against it? | No. The rows follow the prompt with the next positions |
| Does it change prompt states? | No, by causality |
| What must pass gradients? | Encoder layers 0 to 34 for the `m` rows only. The prompt before them is constant, because no selector row can change it. Its keys and values can be cached without activations |
| Trainable size | `m × 2560` for fixed vectors: 20,480 at `m = 8`. The network for the random part comes on top |
| Memory | About 8 GB for 4.0 billion frozen language-model values in bfloat16 (computed from the configuration), plus activations of `m` rows in 35 layers. Not measured |
| Cost at inference | One pass over `m` rows with a cached prompt, once per semantic seed. Small against 8 passes of the image model. Not measured |
| What it can share between categories | Everything category-specific must come from the frozen model, because the module never sees the category. This is the main reason to expect transfer. It is a **hypothesis** |

**Precedent.** SUBTEXT ([2611.38550](https://arxiv.org/abs/2611.38550)) lets reserved encoder positions carry the content of a prompt rewrite. It covers causal encoders of the same family, and for Qwen-Image-2.1 (Qwen3-VL-8B) it appends 96 rows and opens their mask, as Krea 2 would need. It trains an adapter of 116 to 175 million values with 65,600 prompts and 42 to 237 H100 hours. It is deterministic in the encoder and reports no diversity measure. So it supports *transmission* through such rows, and says nothing about varied choices. It also warns about the size: a few vectors may be too little, and velocity matching alone kept only about half of the gain that velocity plus state matching kept.

## Risks and the evidence that separates them

| Risk | Evidence so far | Separating test |
|---|---|---|
| The early taps of a selector row hold no name | Suffix rows of a named prompt are a natural case: later layers read the name, the first layers hold template tokens. They alone gave Alocasia in 0 of 8 images. That is one plant, and the suffix may summarize instead of naming | **Name states with early or late taps replaced** by those of a neutral word in the same position. The swap tool can select taps |
| The language model prefers a few kinds itself | Not measured. Then a random part must move the choice and not only its wording | Next-token distribution after `tropical plants, a`, without images |
| The language model names kinds that Krea 2 cannot draw | 3 of 21 listed plants failed by name | Compare choices with the drawn-by-name list |
| The random part is ignored | Common failure of conditional generators. Not tested here | Same prompt, many seeds: spread of the states and of the kinds |
| FP8 rounding changes choices | Not measured | The same states with a full-precision file, which is not available locally |

**Order of tests.** (1) Early against late taps, about 16 images: if late taps suffice, selector rows are possible without an adapter in the early layers. If only complete stacks work, a module must also produce the early taps, for example by adding a second set of vectors at `taps`. (2) A phrase without a concept, such as `tropical plants, an uncommon kind`, against a neutral phrase of equal length: a working phrase shows that encoder and image model can already turn a category-independent request into a kind. A failure rejects that phrase only. (3) A learned selector. No run of this list has been approved.

## Relation to a separate generator at `taps`

| | Selector rows in the encoder | Generator at `taps` |
|---|---|---|
| Output per token | 2,560 values, one vector | 30,720 values, 12 dependent vectors |
| Structure over taps and tokens | Comes from the pretrained layers | Must be learned |
| Knowledge of unseen categories | From the pretrained layers, if they answer such a vector | From training categories only |
| Range of reachable states | Only what the encoder can compute from an input | Any |
| Training | Backward pass through the encoder | Without the encoder, on stored states |
| Failure most likely | The rows do not select, or the choice does not reach the early taps | Averages between modes, and no transfer |

Both write to the same interface and can share evaluation, controls and the first acceptance check. The encoder route has the better argument for transfer. The generator at `taps` has the cheaper first experiment.
