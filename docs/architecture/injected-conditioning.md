# Interface for injected conditioning in Krea 2

What a module must produce so that Krea 2 can read its output as text conditioning. The complete text path is in [`krea2-conditioning.md`](krea2-conditioning.md). Source revisions are the same as there. **Measured** values come from Turbo at 1024×1024, `tropical plants`, scaled FP8 text encoder, bfloat16 compute.

## Two interfaces with positive evidence

| | `taps` | `block.07.text` |
|---|---|---|
| Position in the model | Input of the text fusion | Text rows between blocks 7 and 8 |
| Shape in diffusers and Krea | `(B, N, 12, 2560)` | `(B, N, 6144)` |
| Shape in ComfyUI | `(B, N, 30720)`, tap index varies slowest | the same rows, no extension point |
| Values per token | 30,720 | 6,144 |
| Depends on noise and step | No. One tensor per prompt | Yes. A new state for each step |
| Best result with states of names | 15 of 16 images, all steps, states read after `a quiet library` ([added tokens](../results/krea2-added-tokens.md)) | 5 of 8, steps 2 to 7, added name rows ([token test](../results/krea2-place-tokens.md)) |
| Rows used | all tokens of `, a cacao tree` and similar, with the comma: 5 or 6 | the same 5 or 6 rows |
| Same architecture in Raw | Yes. Transfer of a trained module is not tested | Yes, not tested |

**Recommendation: `taps`.** It has the stronger evidence, needs no noise input, can be computed once per prompt, and is an ordinary conditioning tensor in ComfyUI. `block.07.text` is smaller per token, but a generator there must match states that depend on the image and the step.

Between them are two smaller sites without a test of their own:

- `fusion.projector`, `(B, N, 2560)`, is equal to `taps` for complete tokens, because the stages before it treat each token alone. A generator there has 12 times fewer outputs, and it cannot be fed through the ComfyUI conditioning input. **Source fact** for the equality. That generated states work there is a **hypothesis**.
- `text_in`, `(B, N, 6144)`, comes after the refiner. Tokens added there do not change the prompt's own tokens in the refiner, so it is a different intervention.

## Valid positions

| Property | Rule |
|---|---|
| Order | None from `taps` on. Added tokens can come before or after the prompt and suffix tokens |
| Position ids | (0, 0, 0) for every text token, in all three implementations |
| diffusers and Krea | 512 text rows. Write added tokens into padding rows and set the mask to true there, from the site to the last block |
| ComfyUI | Append along the token axis. Every row that is present is read. Do not append padding: the mask is neither passed to the model nor used |
| Prompt and suffix tokens | Leave unchanged. Name states written over the suffix rows gave 4 of 8 plants with reduced quality ([strength test](../results/krea2-place-strength.md)) |
| Guidance | Add tokens to the conditional branch only for Raw, or state another choice. Turbo has one branch |
| Order inside the encoder | States from the encoder contain their order and context, because the encoder is causal and has positions. A generator must supply such content itself |

Added tokens are not isolated. At `taps`, the refiner lets every text token read every other one, so the states of the prompt's own tokens change as well.

## Steps

| Interval (0-based, 8 steps) | Measured with complete named text at `taps` |
|---|---|
| 0 to 7 | 8 of 8 (named prompt), 15 of 16 (added tokens) |
| 2 to 7 | 7 of 8, mostly with the scene of the generic prompt |
| 0 to 1 | 1 of 8, with the scene of the named prompt |

Start with all steps, and use 2 to 7 where the scene must stay. A change of steps at `taps` needs two conditionings: one before and one after the boundary.

## Normalization and scale

**Source facts**

- The taps are raw residual states: tap `k` is the input of decoder layer `k`, without the final norm. No implementation normalizes them.
- Each fusion block computes `x + attention(RMSNorm(x))` and `x + mlp(RMSNorm(x))`. The norm hides the length of a tap from attention and MLP, but the residual path keeps it. The length therefore decides how much the original state weighs against the added terms, and how much each tap contributes to the projector.
- `txt_in` starts with an RMSNorm per token. The length of a fused token is removed there, and its direction remains.
- The 28 blocks normalize their inputs in the same way. The length of a row after block 7 sets how strongly later blocks can still turn it.

Consequences for a generator:

- Do not standardize or normalize the output at inference. Predict standardized values per tap and undo the standardization, with statistics of real states from the same encoder file.
- Keep the length per tap and token. Do not match only the length of the flattened 30,720 vector, because long taps would dominate it.
- A small error over the flattened vector is not evidence of function. One averaged token per name gave 0 of 16, and states sampled around the mean of 160 names with real lengths gave a missing listed plant in 0 of 16 ([name space](../results/krea2-name-space.md)).

**Measured: length of text rows after block 7**, 24 images (4 plants, 2 seeds, 3 arms; the images of the arms depart from each other after step 2):

| Rows | Mean over images, step 2 → 7 | Range over images and steps |
|---|---|---|
| Category token 1, 2, 3 | 1689 → 1346, 2762 → 2599, 2392 → 2238 | 1305–1701, 2569–2840, 2203–2451 |
| Suffix token 1 to 5 | 1338 → 1078, 1715 → 1363, 1685 → 1464, 3947 → 5133, 3245 → 4763 | 1044–1356, 1325–1727, 1389–1717, 3940–5184, 3227–4805 |
| Name tokens without the comma (4 plants, 4 or 5 rows, 8 further images) | no common trend | 1219–3232 |

The length depends on the role of the token more than on seed or step. One global length for all rows is wrong by up to a factor of 4. Name rows were measured where they replaced suffix rows.

**Not measured: statistics at `taps`.** The published records hold no length, mean or covariance per tap. They exist only as relative values. The first run that loads the encoder must store, per tap and token role: mean vector, standard deviation per dimension, length, and the covariance spectrum. Until then, a generator design must not assume equal scale over taps.

## Precision

| Part | Stored | Computed | Known effect |
|---|---|---|---|
| Text encoder in all runs | FP8 (`e4m3`) with one scale per matrix, norms and other tensors in bfloat16 | bfloat16 | FP8 keeps 3 fraction bits: up to 6.25% rounding error per normal-range weight |
| Text encoder, full precision | bfloat16 | bfloat16 | Not run here |
| Image transformer | bfloat16 with some float32 tensors | bfloat16 | up to 0.4% rounding error per value |

- **The difference between FP8 and bfloat16 states at `taps` is not measured.** Weight error does not give the state error. All positive results hold for FP8 states.
- Compute training targets and prompt states with the same encoder file and compute dtype as the later inference. A generator that is trained on states of one file is not assumed valid for the other.
- Store targets in bfloat16, compute statistics and losses in float32, and cast to bfloat16 at the site.
- The timestep is cast to bfloat16 before its embedding in diffusers and Krea. Turbo steps 2, 4 and 5 use 0.90625, 0.75781 and 0.65625 instead of 0.90453, 0.75951 and 0.65457, up to 1.7 on the scale of 1000. ComfyUI keeps float32. This matters for a generator with a step input, and for `block.07.text`.

## Minimum acceptance checks for a module

1. Zero added tokens, or the module switched off, gives exactly the unchanged output.
2. Real name states that pass through the module's storage format, cast and standardization still give the plant. This is the positive reference, and it must pass before any generated state is judged.
3. The mask is open for exactly the added rows in diffusers, and the token count grows by exactly `N` in ComfyUI.
4. Lengths per tap and token role lie inside the range of real states.
5. Controls: random states with matched lengths per tap and token, states of another category, and the same number of tokens from an unrelated text.
