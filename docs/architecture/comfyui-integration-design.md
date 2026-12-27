# ComfyUI Integration Design: Marked-Phrase Semantic Expansion for Krea 2 Turbo

> **State:** the node exists in the ComfyUI repository. This page is the paper design. The [review](../reviews/phrase-tests-review.md) adds two proposals: one answer for each random seed behind kept exclusion lists, and an own entry number for each marked phrase.

**Status: reference package implemented and CPU-tested in `semantic_expansion/comfyui_ref/` (`tests/test_comfyui_ref.py`); production ComfyUI (`~/ComfyUI`) remains unmodified.** Production target is **Krea 2 Turbo exclusively** (Raw compatibility is not a prerequisite or requirement). Empirical gate [krea2-phrase-isolation.md](../results/krea2-phrase-isolation.md) passed (`pool` vs `plain`: `works` `+8/+8`; `pool` vs `neutral`: `+6` A / `+5` B `all4`, `+8/+7` `any`; `91.3%` combined novel valid transmission across two fresh runs; `6/6` repeatability). This document keeps the **practical training-free token-selection reference** strictly separate from the **original vocabulary-independent semantic-selection research objective**: autoregressive candidate selection inside Qwen3-VL-4B is discrete vocabulary-dependent selection, not vocabulary-independent latent selection.

## 1. Verified Host Source Constraints

Read directly from local ComfyUI (`62cb1ea15`) and `scale-locked-residual-diffusion`:

| Component | Source fact | Architectural constraint |
|---|---|---|
| Krea 2 TE wrapper | `comfy/text_encoders/krea2.py:35-68` | Strips system+user opening prefix, flattens 12 taps `[2,5,8,11,14,17,20,23,26,29,32,35]` to `(B, seq, 12*2560)`, drops `attention_mask` when all entries equal 1. |
| Krea 2 DiT fusion | `comfy/ldm/krea2/model.py:447` | Calls `self.txtfusion(context, mask=None, ...)`. **No attention mask is passed to `txtfusion`**; injected conditioning must stay unpadded. |
| Qwen3-VL-4B logits / cache | `comfy/text_encoders/qwen3vl.py:51,134`; `comfy/text_encoders/llama.py:583,1424-1505,1580-1595` | `lm_head: bool = False` (tied `embed_tokens`). `BaseQwen3.logits` respects `comfy_cast_weights` (FP8/offloaded). **`BaseGenerate.generate()` uses `torch.Generator(device=device)`** (device-dependent RNG) and `execution_dtype = generate_dtype(device)`. |
| `CLIP.tokenize` & multimodal | `comfy/sd.py:344-350`; `comfy/text_encoders/qwen3vl.py:169-203` | `CLIP.tokenize` merges `self.tokenizer_options` (which can override `system_prompt` or `llama_template`). `Qwen3VLTokenizer` can inject `<|image_pad|>` multimodal tokens. |
| `CLIP.clone()` shared state | `comfy/sd.py:323-333` | **`n.cond_stage_model = self.cond_stage_model` is shared across clones**, while `n.patcher` is cloned. Keying a prefix KV cache by `cond_stage_model` alone causes stale cross-branch state when LoRAs differ. |
| `ModelPatcher.patches_uuid` | `comfy/model_patcher.py:364,452,629,747,751,882,1135` | Regenerated on every patch edit and stamped onto `model.current_weight_patches_uuid`, but it is a **per-session random `uuid4`**, unsuitable as a disk-cache key across restarts. |
| Scheduled CLIP hooks | `comfy/sd.py:357-390` | `forced_hooks` + `use_clip_schedule` produce **time-varying encoder states** across diffusion keyframes; no single static encoder state exists when hooks are active. |
| `wildcard_route` whitelist | `custom_nodes/scale-locked-residual-diffusion/semantic_nodes.py:199-306` | Walks `(prompt, unique_id)` and **rejects any foreign node class** between a wildcard producer and `Krea2SemanticTextEncode` (`ValueError: unsupported or foreign node ...`). |
| `inline_weights` protection | `custom_nodes/scale-locked-residual-diffusion/krea2_semantic.py:933-962`; `semantic_nodes.py:342-375` | `wildcard_mapping` protects `provenance.expansions` `(start, end)` spans as literal data before `parse_inline` runs, preventing `(`, `)`, `:` inside expansions from being parsed as weight syntax. |
| Conditioning fingerprints & stages | `krea2_semantic.py:1209-1236`; `scale-locked-residual-diffusion/nodes.py:299,393` | `encode_semantic` stamps SHA-256 `fingerprints` onto `CONDITIONING`. `Krea2TokenGuidance` validates those fingerprints, and Scale-Locked passes that `CONDITIONING` across `pass%d-%s` (`planner`/`refiner`/`upscale`) without re-encoding. |
| ComfyUI execution cache | `comfy_execution/caching.py:393-435,977` | `CacheKeySetInputSignature` excludes `node_id`, hashes input links + `IS_CHANGED`; `RAMPressureCache` may evict outputs under VRAM pressure. |

## 2. Separate Resolver Node vs Integration Inside `Krea2SemanticTextEncode`

| Criterion | A. Separate `Krea2SemanticExpand` node upstream | B. Integrated inside `encode_semantic` (`Krea2SemanticTextEncode`) |
|---|---|---|
| `wildcard_route` compatibility | **Breaks** unless `semantic_nodes.py` is modified to whitelist it and chain provenance. | **Native.** Original `wildcard_provenance` terminates directly at `Krea2SemanticTextEncode`. |
| `inline_weights` safety | **Breaks** if an expanded candidate contains `(`, `)`, or `:` (unless custom provenance is passed and trusted). | **Native.** Expands after `parse_inline` and protects inserted spans as literal data. |
| `SEMANTIC_SELECTION_V1` / `targets` | Requires forwarding span remapping and extra provenance schema. | **Native.** Single `mapping` tracks `phrase` and `candidate` token rows for `Krea2TokenGuidance` and counterfactuals. |
| `CLIPTextEncode` / non-Scale-Locked reuse | Better (outputs `STRING` directly to any node). | Requires optional thin companion string node or passing through `encode_semantic`. |
| Prompt text inspection & `dynamicPrompts` | Explicit UI string output; avoids `dynamicPrompts` interaction if set `False`. | Needs `ui` report output (already returned via `{"ui": {"semantic_report": ...}}` at `semantic_nodes.py:182`). |
| Cache isolation | Diffusion-seed changes skip re-encoding cleanly. | Also skips re-encoding on diffusion-seed changes; however, editing unrelated `Krea2TokenGuidance` settings still avoids re-encoding if `targets` stay unchanged. |
| `counterfactual` generation | Safe (upstream runs once). | Safe (runs once before `counterfactual_text` edits `text`). |

**Recommendation:** **Integrate the core resolver directly inside `encode_semantic` (`Krea2SemanticTextEncode`)** as the primary path (Option B). It eliminates provenance-whitelist breakage, `inline_weights` syntax injection, and target-span drift with a single call site right before `clip.tokenize(text)`. Keep the resolver logic in a pure shared helper so an optional thin `Krea2SemanticExpand` string node can be added later only if workflows outside `Krea2SemanticTextEncode` require it.

## 3. Critical Edge-Case Design

### Tokenizer boundaries, `inline_weights`, and multiple expandable spans
- **Syntax:** Opt-in `[[phrase]]` with escapes `\[[` / `\]]`. Empty, nested, or unbalanced brackets raise a warning and pass through unmodified (or raise when `on_malformed="error"`).
- **Precedence:** (1) resolve `dynamicPrompts` and upstream `wildcard_provenance`, (2) run `parse_inline` (with upstream wildcard spans protected), (3) parse `[[...]]` markers against the clean text, mapping `(phrase_start, phrase_end)` into `inline` spans, (4) expand left-to-right sequentially with `batch_size = 1`, inserting `, <candidate>` (omitting trailing duplicate comma before `,.;:!?`) and protecting the inserted candidate span from all subsequent syntax parsing.
- **Span remapping:** When `([[phrase]]:1.3)` surrounds a marker, `mapping` cleanly maps whether the weight applies to `phrase, candidate` (default) or `phrase` only. When `targets` references `phrase`, record separate `phrase_rows` and `candidate_rows` metadata so `Krea2TokenGuidance` can adjust them independently.
- **Subword boundary note:** Inserting `, <candidate>` shifts token positions downstream and can alter BPE merges across the boundary if trailing/leading whitespace is malformed; always insert using the exact verified `phrase_images.expanded` boundary helper and assert round-trip decoding of unmarked text.
- **Multimodal & scheduled-hook guards:** If `tokens` contains image dicts (`<|image_pad|>`) or `clip.patcher.forced_hooks` is active with `use_clip_schedule`, disable expansion with an explicit warning (or require static unhooked encoding) rather than mixing static choices across time-varying encoder states.

### Deterministic seeds & progressive range pools (arbitrary 64-bit seeds!)
- **Crucial failure mode of naive `block = semantic_seed // 8`:** ComfyUI's UI `"randomize"` generates arbitrary 64-bit integers (e.g., `483920174651029`). A cumulative chain where block `b` excludes blocks `0..b-1` has **`O(seed)` latency** — completely unusable on random seeds.
- **Two valid designs (compare explicitly):**
  1. **Anchor + monotonic offset `(pool_base_seed, pool_index)` — zero cross-block repeat:** User fixes `pool_base_seed` and increments `pool_index` (`0, 1, 2, ...`). Block `b = pool_index // 8` excludes prior blocks `0..b-1`. Cost is `O(pool_index)` (bounded by `max_blocks`, e.g. `4` blocks = 32 entries max); not suited for arbitrary random `pool_index`.
  2. **Independent blocks keyed by `block_id = semantic_seed // 8` — `O(1)` for any 64-bit seed:** Derive `block_draw_seed = hash64(base_draw_seed, block_id)` and compute only the `<= (semantic_seed % 8) + 1` entries of that single block (`<= 1.3 s` worst-case for any 64-bit seed). Eliminates the permanent mod-8 cap while keeping latency constant; trade-off is possible overlap of high-probability kinds across random blocks.
- **Default recommendation:** `pool_mode = "fixed_8"` (exact parity with `krea2-phrase-fresh`), switching to **Option 2** for arbitrary-seed UI workflows once validated, or **Option 1** for sequential seed sweeps.
- **RNG & batch determinism:** Always generate Gumbel noise on CPU (`float64 → float32`, matching `first_choice.noise`), never via `BaseGenerate.generate()`'s `torch.Generator(device=device)`. Always evaluate each candidate with `batch_size = 1` in a fixed request layout.

### Cache invalidation and resource lifetime
- **In-memory prefix KV cache (`wish` prefix, ~51 tokens):** Key by `(id(cond_stage_model), clip.patcher.patches_uuid, execution_dtype, hash(tokenizer_options), hash(wish))` — **never** by `cond_stage_model` alone (prevents the `CLIP.clone()` stale-LoRA bug!). Clear via `weakref` on model teardown and on `soft_empty_cache()`.
- **Pool cache (bounded LRU in memory + optional JSON on disk):** Key by SHA-256 of:
  1. Algorithm version (`greedy_k0`, `min_token_lp` flag, `pool_mode`, `request`/`wish`/`exclusion` strings, `temperature`, `gate`, `draw_seed`, `answer_tokens`, `pool_size`).
  2. Resolved prompt prefix + marked span `(start, end)` (or expanded text so far for multi-phrase sequential order).
  3. **Deterministic disk-safe model identity:** TE weight file/header digest, TE precision/quantization mode, `execution_dtype`, **`clip.tokenizer_metadata`**, **`clip.tokenizer_options`** (incl. `system_prompt` and `llama_template`), and **content hash of active TE LoRA/patch stack** (source names, tensors/keys, strengths — NOT session `patches_uuid`).
- **Execution cache:** Do **not** return `IS_CHANGED = float("nan")`. Deterministic outputs let `LRUCache` / `RAMPressureCache` reuse encodings across diffusion-seed sweeps and survive evictions cleanly without changing outputs.
- **VRAM & cleanup:** Call `load_models_gpu([clip.patcher])` once; allocate per-candidate KV caches transiently and drop references immediately on return. Zero duplicate TE loads. Release all references before DiT sampling begins.

### Disabled mode, ordering, and error handling
- `enabled=False` or no `[[...]]` marker bypasses the resolver completely (byte-exact equivalence with current `Krea2SemanticTextEncode`).
- `<unfinished>` / empty token list skips exclusion of that slot, falls back to unmarked `phrase`, logs `falls_back: true`, and never poisons the pool cache.
- Multiple marked phrases expand left-to-right; cap `max_marked_phrases` (default `4`) to bound first-use latency (`~4 × 1.3 s ≈ 5.2 s`).

## 4. Separation of Research Tracks

- **Practical reference (this design):** Frozen Qwen3-VL-4B autoregressive token selection behind a cached instruction prefix, bounded pool, iterative exclusion, open marked phrase.
- **Long-term research objective (separate track):** Genuinely vocabulary-independent semantic selection without discrete word sampling. Learned slots, continuous selectors, flows, restoration nets, and translators remain closed unless a changed premise enables unseen clear identities (for example, image-model-supervised discrete latent bottlenecks).

## 5. Required Validation Before Merging Any Integration

1. **CPU tests:** disabled-mode byte equivalence; `CLIP.clone()` with two distinct LoRA patchers never shares stale prefix KV; `inline_weights` treats `(` / `)` / `:` inside candidates as data; `wildcard_provenance` survives intact; `batch_size = 1` invariance; `O(1)` latency on `semantic_seed = 2**60 + 3` under independent-block mode; disk-cache invalidation on `tokenizer_options`/`system_prompt`/LoRA change; multimodal & scheduled-hook fallback; `<unfinished>` fallback without cache poisoning; Scale-Locked zero-reselection across `planner → refiner → upscale`.
2. **Reference package implemented (CPU-only, isolated):** `semantic_expansion/comfyui_ref/` (`marker_syntax.py`, `cache.py`, `resolver.py`, tested in `tests/test_comfyui_ref.py`). Note two empirical additions from `krea2-phrase-isolation`:
   - Soft-exclusion repeats hit `4/48` (`Bulk carrier` ×3, `Coin-operated laundry chute` ×2) and `1/48` `<unfinished>` (`'Baby badger (but you said not to'`). `ExpandConfig.reject_duplicates` (default `False` for exact reference parity, opt-in `True` with `max_retries=2`) handles deterministic alternate-slot retries without perturbing earlier entries.
   - WSL2 `CLOCK_MONOTONIC` ticks `2.87%` slower than hardware GPU and Windows wall clocks; any latency guard or budget timer in WSL2 must use `CLOCK_REALTIME` (`time.time()`) or host `Stopwatch`.
3. **Concrete `scale-locked-residual-diffusion/semantic_nodes.py` integration patch plan (not applied to production):**
   - Add optional inputs to `Krea2SemanticTextEncode`: `semantic_expand` (`BOOLEAN`, default `False`), `semantic_seed` (`INT`, 64-bit, `control_after_generate="randomize"`), `expand_pool_mode` (`["fixed_8", "independent_blocks", "progressive_anchored"]`, default `"fixed_8"`), `expand_reject_duplicates` (`BOOLEAN`, default `False`), `expand_max_phrases` (`INT`, default `4`, min `1`, max `8`).
   - Inside `encode_semantic` (right after `semantic.wildcard_mapping` and before `clip.tokenize(text)` at `semantic_nodes.py:348-351`): call `expand_for_semantic_encode(...)`, mapping `inline` and `wildcard` spans through `boundary_map` and `insertions`, recording `phrase_rows` and `candidate_rows` on `SemanticMetadata`, guarding multimodal inputs (`<|image_pad|>`) and scheduled hooks (`clip.patcher.forced_hooks` + `use_clip_schedule`), and emitting `report.to_ui_dict()` into `ui["semantic_report"]`.
   - Do **not** set `IS_CHANGED = float("nan")`; deterministic outputs reuse ComfyUI's execution cache across diffusion-seed changes and Scale-Locked `planner → refiner → upscale` stages with zero reselection.
   - Remaining GPU validation (requires new approval on a reviewable custom-node branch): end-to-end Turbo parity test inside ComfyUI (`disabled` byte-exact, `enabled` parity with `krea2-phrase-isolation`, `reject_duplicates=True`, `independent_blocks`, `Krea2TokenGuidance` row targeting, Scale-Locked multi-stage reuse, LoRA-cloned `CLIP`).
