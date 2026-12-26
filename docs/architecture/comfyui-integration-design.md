# CPU-Only ComfyUI Integration Design: Marked-Phrase Semantic Expansion for Krea 2

**Status: paper architecture only.** No production ComfyUI file or custom node has been modified. This design follows the end-to-end *works* verdict of [krea2-phrase-fresh.md](../results/krea2-phrase-fresh.md) while embedding explicit safeguards for the caveats observed there (50–52% pool validity, `k=0` tail-probability leaks, prompt-word bleed, and the `place` perturbation confound).

## 1. Verified Host Source Facts

Read directly from the local ComfyUI checkout (`62cb1ea15`) without modification:

| Component | Source | Verified behavior |
|---|---|---|
| Krea 2 TE wrapper | `comfy/text_encoders/krea2.py:35-68` | `Krea2TEModel.encode_token_weights` strips `<|im_start|>system ... <|im_start|>user\n`, flattens 12 taps `[2,5,8,11,14,17,20,23,26,29,32,35]` to `(B, seq, 12*2560)`, and removes `attention_mask` when all entries equal 1. |
| Krea 2 DiT text fusion | `comfy/ldm/krea2/model.py:447` | `_forward_native` executes `self.txtfusion(context, mask=None, transformer_options=transformer_options)`. ComfyUI passes **no attention mask** to `txtfusion`, so injected conditioning must not append padding. |
| Qwen3-VL-4B generation | `comfy/text_encoders/qwen3vl.py:51,134`; `comfy/text_encoders/llama.py:583,1580-1595` | `Qwen3VL` inherits `BaseLlama`, `BaseQwen3`, and `BaseGenerate` with `FixedKV` KV-cache support. `lm_head: bool = False` (4B ties `embed_tokens`). `BaseQwen3.logits` already handles `comfy_cast_weights` (FP8/offloaded weights) via `comfy.ops.cast_bias_weight`. |
| Semantic encode node | `custom_nodes/scale-locked-residual-diffusion/semantic_nodes.py:131-187,309-396` | `Krea2SemanticTextEncode` calls `encode_semantic`, runs `clip.tokenize(text)` on the final prompt, accepts `wildcard_provenance` (`WILDCARD_PROVENANCE_TYPE`) and `semantic_selection` (`SEMANTIC_SELECTION_V1`), parses `inline_weights`, and emits `(conditioning, counterfactual, targets_json)` with `source_fingerprints`. |
| Guidance & multi-stage | `semantic_nodes.py:550,673`; `nodes.py:299,393` | `Krea2TokenGuidance` consumes `semantic_conditioning` metadata. Scale-Locked passes that conditioning across `pass%d-%s` (`planner`/`refiner`/`upscale`) stages without re-running the text encoder. |

**Key consequence:** Because Krea 2's open-phrase appended form (`... phrase, candidate, ...`) is plain unpadded text, zero DiT patches, zero custom attention masks, and zero weight downloads are required.

## 2. Insertion Point and Pipeline Dataflow

```mermaid
flowchart LR
    P["Prompt with optional [[phrase]]"] --> E["Krea2SemanticExpand (pure pre-encode)"]
    C["CLIP (Krea 2 Qwen3-VL-4B)"] --> E
    S["semantic_seed (INT)"] --> E
    E -->|"expanded_text"| STE["Krea2SemanticTextEncode"]
    E -->|"wildcard_provenance"| STE
    E -->|"expansion_report (JSON)"| UI["Metadata / Debug UI"]
    C --> STE
    STE -->|"CONDITIONING + targets_json"| TG["Krea2TokenGuidance"]
    STE -->|"CONDITIONING"| SL["Scale-Locked Planner -> Refiner -> Upscale"]
```

- **Exact insertion point:** Strictly **upstream** of `Krea2SemanticTextEncode` (or as a minimal optional internal wrapper immediately before `encode_semantic` executes `clip.tokenize(text)`).
- **Disabled-mode equivalence:** When `enabled=False` or no valid marker exists, `Krea2SemanticExpand` returns the input `text` byte-for-byte, `wildcard_provenance=None`, and never touches `clip`, CUDA, or the cache.
- **No accidental reselection:** Expansion runs once at prompt-encode time. Every downstream stage (Raw/Turbo sampling, `Krea2TokenGuidance`, Scale-Locked planner/refiner/upscale, latent upscale) receives the already-encoded `CONDITIONING` tensor and never re-invokes `Krea2SemanticExpand`.

## 3. User Syntax and Protected Spans

- **Explicit opt-in markup:** `[[phrase]]` marks an expandable concept inside a prompt. Escapes `\[[` and `\]]` decode to literal brackets after span extraction.
- **No silent expansion:** Unmarked text is never modified. If `[[...]]` is empty, unbalanced, nested, or whitespace-only, emit a structured validation warning and either strip the empty markers or fail loudly (configurable `on_malformed: "passthrough" | "error"`, default `"passthrough"` with UI warning).
- **Preservation of `inline_weights` and `Krea2TokenGuidance`:**
  - Parse `[[phrase]]` *before* `Krea2SemanticTextEncode`'s `inline_weights` parser, emitting a `wildcard_provenance` mapping original span -> `phrase, candidate` span (plus an optional `expanded_only` sub-span so `Krea2TokenGuidance` can target either the full `phrase, candidate` or only the appended `candidate` or only the generic `phrase` for adaptive attenuation later).
  - Never alter punctuation/spacing outside the inserted `, <candidate>` (skip trailing duplicate comma if the next character is in `,.;:!?`).
  - Set `dynamicPrompts: False` on the node's own `text` widget or guarantee `dynamicPrompts` resolves upstream *before* pool lookup so the cache key always hashes the concrete resolved prompt string.

## 4. Determinism, Pool Lifetime, and Caching

### Independent seeds
- `semantic_seed` (`INT`, 64-bit) is completely separate from `KSampler` diffusion `seed`.
- Pool construction uses a fixed CPU-generated Gumbel noise tensor keyed by `(draw_seed, slot_index)` (matching `first_choice.noise` with `torch.Generator().manual_seed(...)` on CPU `float64` -> `float32`). Output is therefore invariant to CUDA device RNG state, execution order, and batch size.

### Batch-1 rule and progressive pool construction
- **Every candidate is computed with `batch_size = 1`** in a fixed request layout. Earlier runs measured 2/15 batch-dependent divergences in FP8 Qwen3-VL; `batch_size = 1` eliminates cross-prompt batch coupling.
- **Progressive deterministic construction:** Entry `k` depends only on `(resolved_prompt, phrase, entries[0..k-1])`. Computing entries lazily up to `k` produces identical token IDs to eager full-pool construction.
- **Avoiding permanent mod-8 repetition (next-step option, off by default until tested):** Index entries by `(block_id = semantic_seed // pool_size, k = semantic_seed % pool_size)`, where block 0 matches the current pool of 8 and higher blocks can optionally exclude prior blocks' canonical strings (progressive range pools). Keep `pool_mode = "fixed_8"` as default until block > 0 quality is empirically validated.

### Cache key and invalidation
Key the in-memory bounded LRU pool cache (and optional JSON disk cache in ComfyUI's user cache dir) by the SHA-256 digest of:
1. `schema_version` / expansion algorithm version (including `k=0` greedy flag and optional `lp` floor).
2. Resolved prompt text (post-dynamicPrompts, with markers replaced deterministically) and exact marked span index `(char_start, char_end)`.
3. Model identity: TE weight fingerprint (`safetensors` header/file digest or ComfyUI `model_patcher` content hash), TE precision/quantization mode (`fp8_scaled` vs `bf16` vs `int8`), and **active CLIP LoRA / model-patch stack digest** (`clip.patcher` patches + strengths).
4. Tokenizer hash and `KREA2_TEMPLATE` string hash.
5. Selection hyperparameters: cached `wish` sentence, `request` template, `exclusion` template, `draw_seed`, `temperature`, `gate`, `answer_tokens`, `max_pool_size`, `candidate_cap`.

Note: Never include diffusion `seed`, workflow node coordinates, or `execution_order`. Cache hits return stored token IDs directly (`0 ms`). **Use ComfyUI's native deterministic caching** (do NOT set `IS_CHANGED = float("nan")`), so diffusion-seed sweeps and refinement reruns hit cache cleanly.

### Multiple marked phrases
- **Policy:** Left-to-right sequential expansion (`phrase_0`, then `phrase_1`, ...). Each subsequent phrase sees the concrete already-expanded text of preceding phrases so selections stay mutually coherent (e.g., `[[a coat]]` and `[[a hat]]`), while keeping the causal dependency explicit in the cache key (`(resolved_text_so_far, span_index)`).
- **Per-phrase seed:** Derive `seed_j = hash64(semantic_seed, j)` (fixed deterministic mixer, independent of prompt edits after phrase `j` unless full-prompt context is requested). Trade-off: full-prompt context improves scene fit (shown in `krea2-phrase-images.md`) at the cost of coupling pool invalidation across phrases.
- **Safety cap:** Configurable `max_marked_phrases` (default `4`) to bound worst-case first-use latency (`~4 × 1.3 s ≈ 5.2 s`).

## 5. Device Placement, Memory Retention, and Patch Compatibility

- **Reuse loaded `clip` only:** Read `clip.cond_stage_model.qwen3vl_4b.transformer` directly through ComfyUI's `load_models_gpu([clip.patcher])` and `BaseQwen3.logits` (preserving `comfy_cast_weights` and LoRA hooks applied by `ModelPatcher`). Do **not** load a second copy of Qwen3-VL-4B.
- **Prefix KV cache:** Cache the 51-token `wish` prefix (`FixedKV` or `(k, v)` tensors, ~tens of MB on GPU in bf16) keyed by `(te_fingerprint, lora_stack_hash, wish_hash)`. Drop it automatically on TE unload/weakref eviction (`model_management.soft_empty_cache` hook or `weakref.WeakKeyDictionary` on `clip.patcher.model`).
- **Peak memory:** `krea2-phrase-fresh` peaked at `41.25 GB` total (dominated by Krea 2 bf16 DiT + TE + VAE on a 96 GB card). During pre-encode, TE runs alone (`~5.2 GB` FP8 weights + KV cache for `batch=1` short sequences, `< 0.5 GB` overhead); release decode KV caches immediately after each candidate returns.
- **Raw and Turbo compatibility:** Both share Qwen3-VL-4B conditioning and `KREA2_TEMPLATE`. Turbo vs Raw differences sit in the DiT weights and sampling schedule (`steps`, `guidance`), not in the encoder interface; however, **Raw image quality and transmission have not yet been empirically tested** with this mechanism and must be gated before claiming Raw support.
- **LoRAs / model patches:** TE LoRAs apply inside `clip.patcher` before both candidate generation and final `encode_token_weights`, so the cache key must hash active TE patches. DiT-only LoRAs do not affect selection.

## 6. Guardrails and Failure Handling

| Condition | Safe behavior |
|---|---|
| `answer == "<unfinished>"` or empty `ids` | Skip exclusion of that entry, fall back to unmarked `phrase` (`"falls_back": true` in `expansion_report`), do not poison cache. |
| Duplicate normalized candidate | Continue exclusion loop (bounded retry budget, e.g., `max_retries = 2` per slot); accept repeat if exhausted. |
| Low probability / leaked tail (e.g., `Bewhiskered Overcoat`, `lp = -14.16`) | Feature flag `greedy_first_entry` (`heat=0` at `k=0`, default `False` until tested) and optional `min_log_prob` / `min_mean_log_prob` threshold (do not enable unvalidated cutoffs by default). |
| Contradictory or overly specific marked span (e.g., `[[red Honda Civic]]`) | Warn or leave untouched; `krea2-stored-rows.md` showed widening fixed identities drops validity from 78% to 66% (47% with exclusion). |
| Candidate contains literal prompt bleed / unwanted writing | Recorded as an open limitation; optional future `max_answer_words` (e.g., `4`) flag for A/B testing (`Golden Spoon of the Kitchen Witch` = 6 words). |
| External services / inventories | **None.** Zero external LLMs, zero external word lists, zero network calls. |

## 7. Architectural Reassessment and Ranked Alternatives

Evidence from `krea2-phrase-fresh` updates the ranking in [selection-assessment.md](selection-assessment.md):

| Rank | Opportunity | Impact | Evidence | Feasibility / Effort | Latency / Risk |
|---:|---|---|---|---|---|
| 1 | **Greedy `k=0` + tail `log chance` / length guard** | High (cuts `Bewhiskered Overcoat`, `Golden Spoon`, `Coconut King Parrot`) | Strong exploratory signal (`lp` AUROC `0.616`/`0.688`, bottom 3 entries all `U`) | Very high (few lines in `Pool.entry`) | ~0 ms / Low (risk: slightly narrows tail; test `Hawaii Amakihi` `lp=-9.04`) |
| 2 | **Perturbation control + `place` disentanglement** | High (scientific clarity) | Confound directly observed (`p0.pool3` `Tuner`, `p5.pool1/2` `U` still flipped `place`) | Very high (dummy-insertion arm) | Test only / None |
| 3 | **Progressive range pools (`block = seed // 8`)** | Medium (removes permanent mod-8 cap) | Grounded design extrapolation from `krea2-phrase-ladder` | High | Bounded per block / Low-Med (risk: late-block drift) |
| 4 | **Semantic duplicate detection (embedding / lexical stem)** | Medium (`Nightstand` / `Bedside table` collided) | 1/48 exact synonym pair observed; stem overlap cheap | Medium (lexical stem) / Low (TE cosine uncalibrated) | `< 1 ms` / Low (risk: false merges) |
| 5 | **Short discriminative visual cues for failing names** | Medium (helps rare/failing species or `Tuner`-type misses) | Untested hypothesis; motivated by `Tuner`, goblin shark, eelpout | Medium (second short encoder prompt) | +0.2–0.4 s / Med (prompt bleed, writing) |
| 6 | **Adaptive phrase attenuation via `Krea2TokenGuidance`** | Low–Med (helped mortar in `phrase-open`, hurt 4 weak names when closed) | Weak/mixed; open phrase beat closed | Medium (already wired via `targets_json`) | ~0 ms / High if miscalibrated (lost subjects) |
| 7 | **Visual realizability ranking without external model** | Medium (long-term) | Open problem; no validated internal predictor yet (`Goblin shark` fails alone) | Low (requires empirical proxy) | Unknown / High |

**Closed routes (do not revive without a changed premise):**
- **Learned semantic slots, continuous selectors, flows, restoration nets, and learned translators** remain closed: all failed to produce clear unseen identities beyond training memorization, whereas discrete autoregressive token feedback already achieves 80–91% visual transmission of novel valid choices. Only a genuinely vocabulary-independent selection breakthrough (e.g., latent discrete bottleneck trained directly with image-model supervision) would change that premise.

## 8. Regression Tests and Validation Plan (Before Enabling by Default)

1. **CPU unit tests (mocked encoder):** disabled-mode byte equivalence; escaped brackets `\[[`; malformed markers; single/multiple marked phrases; `wildcard_provenance` + `inline_weights` span alignment; `batch_size=1` enforcement; cache invalidation on TE hash / LoRA patch / template / prompt change; `<unfinished>` fallback without cache poisoning; deterministic `semantic_seed` across execution order and restart.
2. **ComfyUI graph tests (tiny CPU/mock CLIP):** cache hit across diffusion-seed changes; zero reselection across Scale-Locked `planner -> refiner -> upscale`; `Krea2TokenGuidance` span resolution on expanded tokens.
3. **One prioritized GPU validation experiment (not run; requires approval):** Fresh open prompts comparing: (a) `plain`, (b) length-matched neutral-insertion control (isolating `place` rescue), (c) current `heat=2.0` pool, and (d) `greedy-k=0` + tail-guarded pool, verifying full `repeat.json` (all prompts) and Raw vs Turbo parity before releasing the node.
