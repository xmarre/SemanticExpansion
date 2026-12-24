# SemanticExpansion — Independent Scientific, Architectural, and Engineering Review

**Reviewer role:** Independent Principal Research Scientist & Technical Reviewer  
**Review branch:** `review/gemini-independent-audit` (based on PR 4 head `995da36444f6499778af58a763e6ef8cbe65137f`)  
**Repository:** `https://github.com/xmarre/SemanticExpansion`  
**Review date:** December 24, 2026  
**Execution mode:** Read-only audit, CPU-only pure-Python 3.12 statistical verification, upstream code audit, literature review (no GPU runs, no checkpoint downloads, no modifications to `main` or PRs 1–4)

---

## I. Executive Verdict

### Overall Scientific Assessment
The research team built an unusually disciplined experimental harness: preregistered decision rules, matched-seed paired designs, exact tensor-application checks, replay-hash verification, explicit reporting of negative results, and refusal to salvage a failed calibration (`krea2-latent-kinds`) post-hoc. **That scientific rigor is genuinely strong and should be preserved.**

However, **the project has drifted into solving an unnecessary and poorly posed mechanistic prerequisite instead of the actual research objective.** Specifically:
1. The core premise — that Krea 2 Turbo exhibits a large subordinate semantic coverage gap on `tropical plants` (and a wording-sensitive near-zero gap on `landforms`) — **holds up**, even under substantial uniform evaluator false-negative rates (`recall = 0.37` still yields `P(distinct <= 2) = 0.003` and `P(max_single >= 14) < 0.0001` under uniform sampling of 18 accessible plants).
2. The team's own contract (`docs/research-contracts.md:105`) specified three gates before starting adapter training: (i) a measured gap, (ii) controlled sufficiency at a named site, and (iii) context/quality checks. **All three were already satisfied** before `krea2-latent-kinds` began.
3. Nevertheless, subsequent work (`krea2-amplify`, `krea2-early-composition`, `krea2-latent-kinds`) imposed an unstated extra requirement: *detecting a pre-existing, seed-specific, linearly decodable subordinate plant identity inside an unmodified generic run*. There is no mathematical reason a mode-collapsed distilled flow-matching model must carry such an identity during ordinary generic inference, and failing to detect it does **not** block a learned stochastic conditioning module or distillation-aware adapter.
4. Worse, our forensic CPU audit of `krea2-latent-kinds` shows that its probe was **structurally incapable of cleanly separating concept presence from global scene/conditioning shifts**: across all 7 supposedly distinct concept directions, `PC1` explains **67.2%** of generic-image projection variance in the primary cell (`block 10, step 2`, `median |r| = 0.698`, `max |r| = 0.983`) and up to **94.6%** at `block 8, step 3` (`max |r| = 0.999`); `monstera` correlates **`r = -0.848` (`rho = -0.863`)** with `bicycle` due to extreme residual-stream anisotropy and imbalanced `contrast()` centering; and uncentered `top 5%` concentrates **25.6%** of `monstera` patches on the 1-pixel image border (**4.2×** the 6.2% random rate).
5. Crucially, the team missed a **major distillation confound** visible in their own schedule and literature: `raw-then-turbo` handed control back to Turbo at `sigma = 0.957`, *immediately before Turbo step 1 (`sigma = 0.95672`)* — the exact single active training node of the community `F16/krea2-turbo-sda` diversity LoRA (and consistent with `ReSeed`, ICLR 2027, which restores ~90% of teacher diversity via a step-1 bias). Meanwhile, `raw.generic` had `2/8` banana-like plants, `raw-g0.generic` had `2/8`, `raw-then-turbo.generic` jumped back to **`7/8`**, and `turbo.generic` had **`40/40`**.

### Overall Engineering Assessment
**Core Krea 2 / ComfyUI / diffusers intervention mechanics are accurate and well-tested.** Independent verification against `krea-ai/krea-2` (`db3984f`), `Comfy-Org/ComfyUI` (`0044fea`), and `huggingface/diffusers` (`v0.43.0`) confirms `txtfusion`, 12-layer Qwen3-VL taps, 3-axis RoPE, GQA, sigmoid-gated linear attention decomposition, `session.py` ordering/masking, and BF16 timestep casting match upstream code.

However, we identified **multiple consequential engineering, evaluation, and topology defects**:
- **High:** Cross-branch crisscross merges leave **no single branch with the complete research state** (`PR 1` has 25 commits absent from `PR 4`; `PR 2` has 29 commits absent from `PR 4`; `docs/visual-labeling.md` drifted; `components.py` lives on `PR 3` while its outputs and `latent_kinds.py` live on `PR 4`).
- **High:** `early_composition.py:31,77-80,109-113` failed to filter donor pineapple (`Ananas`, a bromeliad) out of `confirmed` listed concepts in `plants.s26`, miscounting **donor leakage as 1 of 2 "new" plants** (correcting `plants` from `2/16 undecided` to `1/16 fails`).
- **High (methodological/metric):** `components.py:209-212` computes `top 5%` on **uncentered** spatial projections (unlike `latent_kinds.py:186`), exposing it to static border-sink tokens (`25.6%` border fraction on `monstera`, `22.2%` on `cacao`).
- **High (methodological/metric):** `components.py:179-182` applies contrast centering over `K=7` imbalanced prompts (3 canopy/tropical trees vs 4 small/non-tropical/object prompts), coupling controls negatively (`monstera` vs `bicycle` `cos = -0.37`, generic projection `rho = -0.863`), and `components.py:197` mixes contrasted unit vectors with uncontrasted `changes`.
- **Medium:** `early_composition.py:130` short-circuits `control = "weak"` when `ratio < 0.5`, masking `damaged_images = 7 >= 4` (`"too_strong"`) in structured JSON output (`results/krea2-early-composition/analysis.json:675-679`).
- **Medium:** Single-VLM labeling (`claude-opus-5-6`) with documented unblinded passes (`blind: false` in `blind_labels_v2.jsonl`), repeated-image recognition (`2/64` in `krea2-blind-64`, carry-over images across `place-*`), a failed second labeler (Qwen3-VL-4B, which shares weights with Krea 2's text encoder!), and a non-random 30-image human check (`0/3` absent allows up to **63.2%** FN rate).
- **Low / latent:** `setting_check.py:17` hardcodes `coconut-palm` in `NOT_MISSING` regardless of `lenient` mode (zero impact on `scene-settings` where counts were 0); `probe.py:54-55` standardizes outside CV (never executed).

### Strongest Established Findings
1. **Subordinate coverage gap on Krea 2 Turbo for `tropical plants`:** 18/18 (v2 primary) or 19/21 (v1) named concepts render clearly, while 24 generic images confirm only `monstera` (14/24) among drawn-by-name concepts (`ti-plant`, withheld, shifts from 8/24 clear in v1 to 0/24 confirmed + 7/24 probable + 2/24 ambiguous in v2), with `banana_like_plant` in 40/40 Turbo generic images.
2. **Portable multi-token name states work outside their source prompt (`taps`):** `15/16` confirmed (Wilson 95% CI `[0.717, 0.989]`) when copied from `"a quiet library, <name>"` and appended to `"tropical plants"`; averaging into 1 token largely destroys identity.
3. **Late-step / mid-block sufficiency:** Appending full named text conditioning in steps 2–7 transfers identity (`7/8`, CI `[0.529, 0.978]`); `block.07.text` steps 2–7 transfers `5/8` (CI `[0.306, 0.863]`), whereas `block.14.text` transfers `0/8` (CI `[0.000, 0.324]`). Rewriting only the generic prompt's 3 category tokens (even amplified 4×–8×) fails to transfer named identity.
4. **Unimodal Gaussian sampling in raw encoder space fails:** `krea2-name-space` (160 plant names fit independently per tap as a Gaussian) fails to recover missing listed plants.
5. **The preregistered stop on `krea2-latent-kinds` was correct:** Primary `b10.s2` mean AUC = `0.349` (vs `bicycle = 0.698`), and exploratory `b12.s3` top-5% AUC = `0.770` (`p1 = 0.0164`) fails Holm (`0.2947` one-sided / `0.5894` two-sided), BH-FDR (`0.2947` / `0.5894`), and Westfall-Young max-stat permutation across the 18 correlated Monstera tests (`p1 = 0.1626`, `p2 = 0.2862`).

### Most Consequential Weaknesses
1. Unnecessary interpretability gate blocking learned experiments.
2. Unresolved **distillation / step-1 (`sigma = 0.9567`) confound** between Raw and Turbo (including missing `CADS`, `SDA LoRA`, and `sigma = 0.9045` Raw→Turbo handover baselines).
3. Evaluation fragility (single VLM, unblinded v2 labels, repeated-image carry-over, no open-naming human audit).
4. Probe-geometry flaws in `krea2-latent-kinds` and imbalanced contrast design.

### Strategic Decision
**Stop further probing of naturally occurring single-concept directions inside unmodified generic Turbo runs. Do NOT reverse the `krea2-latent-kinds` stop.**  
**Pivot immediately to a crisp 2-stage, decision-gated plan:**
1. **Stage 0 (~65–90 min GPU):** Cleanly separate **step-1 distillation collapse vs intrinsic base-model hypernym bias** using `turbo-native`, `F16/krea2-turbo-sda (gate=2)`, **`raw-then-turbo` handed over at `sigma = 0.9045` (covering Turbo step 1!)**, `cads-turbo`, and `raw-g0` / `raw-native` on 16 fresh seeds — evaluated with a fixed blind protocol.
2. **Stage 1 (conditional on Stage 0):**
   - If the gap persists after step 1 and in Raw → run a **minimal, reversible self-distilled stochastic multi-token slot generator** trained on cached Qwen3-VL `12 × 2560` multi-tap targets (zero 12.8B diffusion backprop!) with strict **held-out category** testing.
   - If Raw / step-1 handover recovers a large fraction of missing species → train a **fine-condition-aware step-1 diversity-recovery LoRA** (`sigma = 0.9567`, inspired by `SDA`, `ReSeed`, and `arXiv:2612.35009`).

---

## II. Evidence Ledger

| Claim | Source Experiment / PR | Supporting Evidence | Independent Verification Performed | Alternative Explanations | Revised Confidence | Classification |
| --- | --- | --- | --- | --- | --- | --- |
| Krea 2 Turbo draws most tested tropical plants by name (18–19/21) but confirms only `monstera` (14/24) in generic `"tropical plants"` | `krea2-gap-check` (PR 2/4) | `analysis.json`, `analysis_v2.primary.json`, `blind_labels*.jsonl` | Recomputed counts, v1/v2 `ti-plant` mapping, Wilson/CP CIs, and FN sensitivity grid (`audit_other_experiments.py`) | Concept-specific recognizability bias (small/occluded non-Monstera plants); wording choice (`plants of the tropics` cuts Monstera 14→3); scaled FP8 encoder | High (within stated prompt & Turbo limits) | **Supported within stated limits** |
| `"ti plant"` counts conflict (8/24 vs 0/24) | `krea2-gap-check` v1 vs v2 docs | `blind_labels.jsonl` vs `blind_labels_v2.jsonl` | Verified exact shift: v1 `clear=8, possible=1`; v2 `confirmed=0, probable=7, ambiguous=2` (same 9 images shifted down one tier; withheld so excluded from `drawn_by_name`) | Stricter diagnostic rubric + `blind: false` on v2 pass | High (discrepancy resolved) | **Independently reproduced** |
| Generic `"tropical plants"` repeats a tall banana-like plant in 100% of Turbo runs vs 25% of Raw runs | `krea2-scene-repetition` (PR 4) | `analysis.json` (`turbo 40/40`, `raw 2/8`, `raw-g0 2/8`, `raw-then-turbo 7/8`) | Recomputed spreads directly from `distances.npz` (`turbo 17.55`, `raw 19.39`, `raw-g0 23.43`, `raw-then-turbo 17.62`) | Raw sample is tiny (`n=8`); Raw mixes weights, steps (52 vs 8), CFG (3.5 vs 0), and `mu` | High for Turbo; low/medium for Raw difference | **Supported within stated limits** |
| `raw-then-turbo` proves first Turbo step does *not* cause collapse | `krea2-pilot` / `krea2-scene-repetition` (PR 2/4) | Handover at `sigma = 0.957` yields `7/8` banana-like, spread `17.62` | Verified exact `shifted_sigmas(8, 1.15)` = `[1.0, 0.95672, 0.90453, ...]`. Handover stops *before* Turbo step 1 (`sigma = 0.95672`, the sole active node of `F16/krea2-turbo-sda`)! | Step 0 (`sigma=1.0`) is pure noise/untrainable; step 1 carries the distillation collapse | Contradicted as causal test of "first active step" | **Overstated** |
| `landforms` (`a natural landform`) exhibits the same subordinate coverage gap | `krea2-second-gap-check` (PR 4) | `13/16` drawn by name; `0/24` confirmed (`1/24` lenient) | Recomputed counts & checked `turbo.landforms-generic` spread (`22.74` vs `17.55` for plants — *less* visually repetitive!) | Wording ambiguity ("streams/pools" vs relief forms); non-list landforms (ordinary mountains/hills) fill generic images | Medium — wording- and taxonomy-sensitive | **Supported within stated limits** |
| `plants of the tropics` confirms the gap is category-level, not wording-specific | `krea2-second-gap-check` (PR 4) | `monstera: 3, ti-plant: 4, banana: 2` primary (`ti-plant: 14` lenient) | Recomputed JSONs (`audit_other_experiments.py`) | Default *identity* shifted sharply (`monstera` 14→3, `banana` 0→2, `ti-plant` lenient 7→14); wording strongly reshapes the default mix | Medium (still concentrated, but wording shifts mode) | **Supported within stated limits** |
| Appended named plant states from an unrelated context transfer identity (`15/16`) | `krea2-added-tokens` (PR 3) | 4 plants × 4 seeds at `taps` from `"a quiet library, <name>"` | Verified Wilson 95% CI `[0.717, 0.989]`; verified `krea2-swaps` code/masking against upstream | Explicit names used; only 4 plants tested; single VLM labeler | High (strongest causal finding in repo) | **Supported within stated limits** |
| Averaging multiple name tokens into 1 token destroys plant identity | `krea2-added-tokens` / `krea2-name-space` (PR 3) | Docs report `compact`/averaged states fail to recover target plants | Verified design logic & `encoder.turbo.json` (`median_captured` plants `0.651` vs other `0.519`) | Optimal *learned* 1-token bottleneck (textual inversion) was not tested; naive mean collapses distinct vectors | Medium (true for naive averaging, not proven for all 1-token codes) | **Supported within stated limits** |
| Gaussian sampling from 160 plant names fails to recover missing listed plants | `krea2-name-space` (PR 3) | Raw encoder fit; `encoder.turbo.json` checked | Verified `left_out_plants` (`0.651` vs `0.519`) and design (independent per-tap Gaussian on 2-token names) | Unimodal Gaussian destroys multi-modal clusters, cross-tap coherence, and cross-token syntax; does not rule out learned generative conditioning | High for *Gaussian* construction; zero evidence against nonlinear/multimodal generators | **Supported within stated limits** |
| Full named text conditioning transfers identity much more strongly in steps 2–7 (`7/8`) than steps 0–1 (`1/8`) | `krea2-place` / `krea2-place-late` (PR 3) | 4 plants × 2 seeds; `taps` s2–7 `7/8`, s0–1 `1/8`, s2–3 `2/8` | Exact McNemar (max pairing): s2–7 vs s0–1 `p1=0.0156, p2=0.0312`; s2–3 vs s0–1 `p1=0.500, p2=1.000`; Wilson CIs `[0.529, 0.978]` vs `[0.022, 0.471]` | Duration confound (6 steps vs 2 steps!); pseudoreplication (4 plants × 2 seeds ≠ 8 independent units); carry-over labeler exposure | Low-medium for *timing* (position vs duration); medium for *late sufficiency* | **Overstated** |
| `block.07.text` steps 2–7 transmits named identity (`5/8`), `block.14.text` does not (`0/8`), attention peaks at blocks 8–11 | `krea2-place-late` / `place-tokens` / `place-strength` (PR 3) | `block.07` `5/8`, `block.14` `0/8`; `attention.place-strength.turbo.json` | Verified exact linear decomposition validity vs `krea2_mmdit.py` (no `to_out` bias, sigmoid gate); McNemar max-pair `p1=0.0312, p2=0.0625`; CIs overlap slightly (`[0.306, 0.863]` vs `[0.000, 0.324]`) | Only 4 plants × 2 seeds; donor/recipient trajectory mismatch grows with block depth and step count; `0/8` cannot exclude weaker signal or smaller perturbation | Medium | **Supported within stated limits** |
| Rewriting existing category tokens (even 4×–8× amplified) cannot transmit identity | `krea2-category-screen` / `place-tokens` / `place-strength` (PR 3) | Zero/low transfer in tested linear-copied donor states | Checked PR 3 code & docs (raw images unavailable) | Only tested copied donor states / linear amplification along `name - generic`; does not exclude trained/nonlinear soft rewriting | Medium (for linear copies only) | **Supported within stated limits** |
| Amplifying natural seed variation at `block.07`/`14` steps 0–1 does not beat random perturbations | `krea2-amplify` (PR 3) | `spread.turbo.json` (`dev/len = 0.026–0.100`, `mean_cos = 0.989–0.999`) | Verified `spread.turbo.json`; noted pseudoreplication (4 arms × 8 seeds = 32 pairs, not 32 independent seeds) | Natural deviations are tiny (`cos > 0.989`); isotropic amplification of steps 0–1 misses step-2–7 subspace or pushes off-manifold without projection | Medium (for steps 0–1, blocks 7/14, gains 3/8) | **Supported within stated limits** |
| Early scene conditioning (`steps 0–1`) cannot diversify subordinate plants | `krea2-early-composition` (PR 4) | `analysis.json`: `scenes=0/16`, `random=5/16` (`1/16` unseen), `plants=2/16` (`1/16` after leak fix!) | Verified exact McNemar values (`scenes` vs `random`: `p2=0.0625` confirmed, `0.0156` w/ probable); **caught `plants.s26` pineapple/bromeliad leak and `control="weak"` masking `damaged=7`!** | `scenes` *removed* `"tropical plants"` (`category_kept=2/16`); `random` *perturbed* `"tropical plants"` and got `5/16` (`4/5` already in `seen`, `7/16` w/ probable `ti-plant=5`) while losing quality (`good_quality 14→9`) | Low for "early steps cannot diversify"; High that *replacing the prompt with an unrelated scene* fails | **Invalidated by implementation or methodological defects** (for `plants` arm `2/16` and `control="weak"` JSON) / **Inconclusive** (for early-step perturbation generally) |
| Visible scene/setting context has limited effect on subordinate coverage | `krea2-scene-settings` (PR 4) | `verdict="undecided"`, `3` missing plants confirmed in settings, `anchor=31/32` | Verified `coconut-palm` bug (`setting_check.py:17`) had `0` empirical impact; checked counts | Only 4 contexts × 8 seeds = 32 images; `undecided` by own rule | Low–medium | **Inconclusive** |
| `monstera` is not detectable in generic `b10.s2` via named-run direction (`AUC = 0.349`, stop) | `krea2-latent-kinds` (PR 4) | `analysis.json`, `components.turbo.json`, `positions.block10-step2.npz`, `regions.jsonl` | Full exact recomputation: `AUC=0.349`, `exact diff 0.00e+00` vs `.npz`, `PC1=67.2%`, `monstera–bicycle r=-0.848`, border `25.6%` | Does **not** prove Monstera is absent from internal representations — only that *this unwhitened, contrast-centered, spatially averaged causal diff* fails to detect it | High that the preregistered stop is valid; **zero** validity for claiming Monstera is absent internally | **Independently reproduced** (stop decision) / **Invalidated by implementation or methodological defects** (as proof of internal absence) |
| Exploratory `b12.s3` top-5% `AUC = 0.770 (p = 0.016)` indicates localized late Monstera trace | `krea2-latent-kinds` (PR 4) | `components.turbo.json` (`positions.block12-step3.npz` NOT stored) | Recomputed `p1=0.0164`, Holm1=`0.2947`, BH1=`0.2947`, Westfall-Young 20k perms `p1=0.1626, p2=0.2862`; `forest=0.889 (9+/6-)`, `wall=0.333 (2+/3-)` | Fails multiple-testing correction; cannot inspect spatial border fraction without `.npz`; fails in `wall` subset | Very low (noise-compatible) | **Inconclusive** |
| Human label check validates the blind VLM labeler | `human-label-check` (PR 2) | 30 hand-picked images, 0/15 FP, 0/3 FN | Exact CP 95% upper bounds: FP ≤ **18.1%**, FN ≤ **63.2%**; Wilson `[0, 0.204]` and `[0, 0.561]` | Non-random selection, single human, hinted yes/no (no open naming), 0/3 gives almost no FN power | Low for FN bounds | **Overstated** |
| Second labeler (Qwen3-VL-4B) provides independent check | `second-labeler` (PR 2) | Failed predeclared criteria (κ `0.32–0.58`, 7–15% FP, 15% flip) | Documented in PR 2 (absent from PR 4!) | Shares weights with Krea 2's text encoder (`Qwen3-VL-4B`) — not even independent of the generator! | Contradicted / unusable as independent judge | **Contradicted** |
| Krea 2 Turbo architecture matches `session.py` / `attention.py` / `krea2.py` | Upstream audit | `krea-2@db3984f`, `ComfyUI@0044fea`, `diffusers@v0.43.0` | Line-by-line comparison of all 7 upstream files + pure-Python `shifted_sigmas` & BF16 checks | Quantized GGUF/FP8 runtime differences on user's WSL2 setup not audited on GPU | High (for BF16 weights) | **Independently reproduced** |

---

## III. Engineering Findings

### Passed Upstream Parity Checks (Preserved)
Direct comparison against `krea-ai/krea-2` (`db3984f`), `Comfy-Org/ComfyUI` (`0044fea`), and `huggingface/diffusers` (`v0.43.0`) confirms:
- Single-stream 28-block MMDiT, hidden width 6144, 48 Q / 12 KV heads (GQA), `head_dim = 128`, 3-axis RoPE `(32, 48, 48)` with text at `(0, 0, 0)`.
- `txtfusion`: 2 unmasked layerwise blocks across 12 Qwen3-VL taps `[2, 5, 8, ..., 35]`, `Linear(12, 1, bias=False)` projector, 2 masked refiner blocks (no RoPE), `txt_in` RMSNorm + 2-layer MLP, no timestep input.
- `attention.py` linear contribution decomposition is mathematically exact up to BF16 rounding because `to_out[0]` has `bias=False` and sigmoid gating applies before `to_out[0]`.
- `session.py:265,284` (`position = 3 if order >= 100 else 1` and mask concat) matches `diffusers_transformer.py:220,506-508,524`.
- `krea2_sampling.py:72,119` (`maxres=1280` → `x2=6400`) matches `diffusers_pipeline.py:621` (`max_image_seq_len=6400`), yielding `mu = 0.90625` at 1024×1024 (`seq_len = 4096`).

### Defects and Risks Identified

#### ENG-1 (High) — Donor concept leak in `early_composition.py` (`pineapple` counted as new `bromeliad`)
- **Files / Lines:** `experiments/early-composition.json` (`early_texts.plants[10]`, seed 26 = `"tropical plants, pineapple"`); `semantic_expansion/early_composition.py:31,77-80,109-113`.
- **Trigger:** `early_texts.plants` supplies `"pineapple"` (*Ananas comosus*, family Bromeliaceae) on seed 26.
- **Root cause:** `EARLY_GENERA` maps `"pineapple": {"Ananas"}` and is subtracted **only** from `outside_list` genera (lines 109–113), never from the listed `confirmed` concept `tropical-plants.bromeliad` (lines 77–80).
- **Affected experiments:** `krea2-early-composition` (`plants` arm).
- **Consequence:** In `results/krea2-early-composition/blind_labels.jsonl`, `plants.s26` is confirmed `tropical-plants.bromeliad` with labeler note: *"pineapple with a very large fruit on a short toothed rosette"*. That donor leak represents 1 of the 2 confirmed "new" plants in `plants`; removing it leaves only **`1/16`** (`tropical-plants.croton`, seed 28), changing `plants` from `"undecided"` to **`"fails"`** under its own rule (`<= 1`).
- **Recommended correction:** Exclude donor-matching listed hierarchy concepts (via taxonomy/family mapping before generation) or exclude `pineapple` from `early_texts.plants` and filter donor-equivalent concepts in lines 77–80.
- **Reassessment required:** **Yes** — update `krea2-early-composition` report to note `plants` effective new count is `1/16` (`fails`).

#### ENG-2 (High) — Uncentered `top 5%` spatial aggregation exposes `top` metric to static border sinks
- **Files / Lines:** PR 3 `semantic_expansion/interventions/components.py:209-212` (vs PR 4 `semantic_expansion/latent_kinds.py:186`, which centers per position).
- **Trigger:** Calling `components.summary(values, 0.05)` on raw projection maps `[kinds, seeds, 4096]`.
- **Root cause:** `topk(count, dim=-1)` is applied without subtracting the per-position mean across seeds (or normalizing per-position variance), unlike `latent_kinds.contrast()`.
- **Affected experiments:** All `top5` / `highest` AUCs across all 9 cells of `krea2-latent-kinds`, including the exploratory `b12.s3.top5` (`AUC = 0.770`).
- **Consequence:** In `positions.block10-step2.npz`, **25.6%** of `monstera`'s `top 5%` patches and **22.2%** of `cacao`'s sit on the 1-pixel outer image border (expected random rate on 64×64 = **6.15%** — a **4.2×** enrichment!), while `tulip` (`0.5%`), `lantana` (`1.0%`), and `bicycle` (`1.1%`) systematically *avoid* the border (matching Tinaz et al., NeurIPS 2025, Appendix G context-free border activations). Overlap with seed 16's top-5% patch set is `0.127` (`monstera`) vs `0.05` null.
- **Reproduction:** `review/scripts/audit_latent_kinds.py` (Section 5) and `review/tests/test_counterexamples.py::test_uncentered_topk_spatial_sink_bias` (PASS).
- **Recommended correction:** Always compute both per-position centered (and optionally z-scored) spatial statistics and explicitly exclude/audit border tokens; store `positions.*.npz` for **all** cells referenced in secondary results (missing for `b12.s3`).
- **Reassessment required:** **Yes** — do not cite `b12.s3.top5` as localized Monstera signal until border-sink/centering artifacts are excluded on new data (if ever replicated).

#### ENG-3 (High) — Imbalanced `contrast()` coupling and contrasted/uncontrasted mismatch in `components.py`
- **Files / Lines:** PR 3 `semantic_expansion/interventions/components.py:179-182` and `197`.
- **Trigger:** Computing concept directions over `K=7` semantically imbalanced prompts (`monstera`, `cacao`, `papaya`, `lantana`, `tulip`, `pine`, `bicycle`).
- **Root cause:** Line 182 computes `mean - (sum - mean)/(K - 1)`, which algebraically equals `(K / (K - 1)) * (mean - global_mean)`. Because 3 prompts are large tropical/canopy plants and 4 are small/temperate/object nouns (with mixed templates `"a X plant"` / `"a X tree"` / `"a bicycle"`), subtracting the global mean injects a massive negated tropical-canopy vector into `lantana`, `tulip`, `pine`, and `bicycle`. Separately, line 197 dots **uncontrasted** `changes` against **contrasted** unit directions (`second`, `first`), making `mean_change_along_other_half` incomparable to `length`.
- **Affected experiments:** `krea2-latent-kinds` (all 9 cells and controls).
- **Consequence:** At `b10.s2`: `papaya` has `other_half = 210.6 > length = 180.8`, whereas `tulip` (`89.0` vs `30.7`; at `b12.s3` `78.0` vs `9.8`), `lantana` (`78.6` vs `22.0`), and `bicycle` (`89.5` vs `32.7`; at `b12.s3` `80.9` vs `9.6`) are mostly the **negated shared canopy direction**. That drives `monstera`–`bicycle` cosine `-0.37` and generic-image correlation **`rho = -0.863` (`r = -0.848`)**, turning `monstera`'s `0.349` directly into `bicycle`'s mirror **`0.698`**.
- **Reproduction:** `review/scripts/audit_latent_kinds.py` (Sections 2 & 7) and `review/tests/test_counterexamples.py::test_contrast_centering_algebraic_identity_and_mirror_control` (PASS).
- **Recommended correction:** Keep raw (`mean_k - generic`) and contrasted directions separate; match noun templates and control-category balance; report `mean_change_along_other_half` using the *same* contrast transform as `length`.
- **Reassessment required:** **Yes** — `bicycle = 0.698` is *not* evidence that a bicycle detector fires on gardens; it is a mathematical mirror of the shared scene/canopy axis.

#### ENG-4 (High) — Crisscross-merged PR stack with drifted contracts and split code/results
- **Files / Branches:** `PR 1` (`7971190`), `PR 2` (`022938d`), `PR 3` (`494afba`), `PR 4` (`995da36`), notably `docs/visual-labeling.md`.
- **Trigger:** Parallel branches `PR 3` and `PR 4` diverged from `PR 2`, while `PR 1` and `PR 2` continued receiving commits (`8` commits in PR 1 absent from PR 2/3, **`25` absent from PR 4**; **`12` in PR 2 absent from PR 3**, **`29` absent from PR 4**).
- **Consequence:** No single checkout holds the full research record. `docs/visual-labeling.md` on PR 1 ranks `confirmed` and `confirmed+probable` equally and defines `morphology`/`target_prominence`, while PR 4 still treats `confirmed` as primary. `semantic_expansion/interventions/components.py` sits on PR 3 while `semantic_expansion/latent_kinds.py` and `results/krea2-latent-kinds/` sit on PR 4.
- **Recommended correction:** Consolidate shared contracts/results into a single linear base branch before running Stage 0, and add a CI check verifying doc/plan schema sync.
- **Reassessment required:** **No** to numerical artifacts, **Yes** to cross-branch citations and labeling definitions.

#### ENG-5 (Medium) — `early_composition.py:130` short-circuit masks `"too_strong"` quality damage
- **Files / Lines:** `semantic_expansion/early_composition.py:130`; `results/krea2-early-composition/analysis.json:675-679`.
- **Trigger:** `distance_ratio = 0.43` (`< 0.5`) **and** `damaged_images = 7` (`>= 4`).
- **Root cause:** Ternary order checks `ratio < 0.5` before `damaged >= 4`: `"weak" if ratio < 0.5 else "too_strong" if ratio > 2 or damaged >= 4 else "fair"`.
- **Consequence:** Structured JSON reports `"reading": "weak"` even though 7 of 16 random-control images failed quality/category checks (`good_quality` fell from `14/16` to `9/16`).
- **Reproduction:** `review/tests/test_counterexamples.py::test_early_composition_control_short_circuit` (PASS).
- **Recommended correction:** Return independent flags (e.g., `{"distance": "weak", "damage": "excessive", "valid": False}`) rather than collapsing orthogonal failure modes into one string.
- **Reassessment required:** **Yes** (minor; markdown prose already noted both, but downstream scripts reading JSON would misclassify).

#### ENG-6 (Medium) — `raw-then-turbo` handover timing misses Turbo step 1 (`sigma = 0.95672`)
- **Files / Lines:** `docs/experiments/krea2-baseline.md:55`; `krea2_sampling.py:40-53`.
- **Trigger:** `raw-then-turbo` hands off from Raw to Turbo at `sigma = 0.957`.
- **Root cause:** Step 0 starts at `sigma = 1.0` (pure Gaussian noise, untrainable in `F16/krea2-turbo-sda`); Turbo **step 1** starts at **`sigma = 0.95672`** (confirmed via `shifted_sigmas(8, 1.15)`). Handing over at `0.957` runs Turbo step 1 through step 7.
- **Consequence:** The pilot failed to isolate Turbo's most diversity-critical distilled step (`sigma = 0.95672`). See `raw-then-turbo` `banana_like_plant = 7/8` (vs Raw `2/8`).
- **Recommended correction:** Set handover to `sigma = 0.90453` (after Turbo step 1, ~11 Raw steps at `mu = 0.90625`).
- **Reassessment required:** **Yes** — Stage 0 explicitly tests `sigma = 0.90453`.

#### ENG-7 (Low) — BF16 timestep rounding shifts Turbo `sigma * 1000` by up to `1.72` (ComfyUI mismatch)
- **Files / Lines:** `semantic_expansion/backends/krea2.py:189`, `krea2_sampling.py:125`, `diffusers_pipeline.py:644` vs ComfyUI FP32 timestep embedding.
- **Impact:** Reproduces Krea's reference script & diffusers (`step 2: +1.719`, `step 4: -1.698`, `step 5: +1.683` out of 1000). Verified by `review/tests/test_counterexamples.py::test_bfloat16_timestep_shift_on_turbo_schedule` (PASS). Worth documenting when transferring LoRAs/adapters to ComfyUI (which also defaults to `mu = 1.15` for Raw unless overridden!).
- **Reassessment required:** **No** (matches Krea's reference inference).

#### ENG-8 (Low / Latent) — `setting_check.py:17` hardcoded `NOT_MISSING` and `probe.py:54-55` CV leakage
- **`setting_check.py:17`:** Hardcodes `"coconut-palm"` in `NOT_MISSING` even when running `lenient` sensitivity (where `coconut-palm` was drawn by name). Verified `0` confirmed and `0` probable `coconut-palm` in `results/krea2-scene-settings/blind_labels.jsonl`, so **zero empirical impact** on that run; still should be computed dynamically per reading.
- **`probe.py:54-55`:** Standardizes `x` across all samples *before* leave-one-group-out CV (unsupervised leakage; minor in ridge, bad practice). `probe.py` was never executed.
- **Also noted:** `tests/test_latent_kinds.py:67-73` tests per-position centering inside `lk.contrast`, giving false comfort while `components.py:209-212` (`summary`) remained uncentered; no test checks collinearity across `kinds` or imbalanced `contrast()` coupling.
- **Also noted:** ComfyUI (`comfy_model.py:351,391`) passes `mask=None` and ignores `attention_mask`, unlike `krea2_mmdit.py` and `diffusers_transformer.py` (which respect text padding masks). Verify parity before porting appended soft-token adapters to ComfyUI!

---

## IV. Scientific and Statistical Findings

### 1. Deep Forensic Audit of `krea2-latent-kinds` (Monstera Readout)

All calculations reproduced directly from `results/krea2-latent-kinds/components.turbo.json`, `positions.block10-step2.npz`, `regions.jsonl`, `monstera_labels.json`, and `results/krea2-scene-repetition/index.jsonl` via `review/scripts/audit_latent_kinds.py` (exact `0.00e+00` numerical agreement between `.npz` and `.json`).

#### A. Extreme Global Collinearity Across All 7 "Concept" Directions
| Cell | Metric | `PC1` Var % | `PC2` Var % | Median `\|r\|` | Max `\|r\|` | Monstera AUC | Bicycle AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `b8, s1` | `mean` | **83.1%** | 16.5% | 0.933 | 0.997 | 0.476 | 0.516 |
| `b8, s2` | `mean` | **89.0%** | 10.7% | 0.967 | 0.996 | 0.500 | 0.492 |
| `b8, s3` | `mean` | **94.6%** | 5.2% | **0.973** | **0.999** | 0.516 | 0.492 |
| `b10, s1` | `mean` | 67.0% | 24.2% | 0.664 | 0.992 | 0.389 | 0.540 |
| **`b10, s2` (primary)** | **`mean`** | **67.2%** | **23.1%** | **0.698** | **0.983** | **0.349** | **0.698** |
| `b10, s3` | `mean` | 79.0% | 15.6% | 0.835 | 0.961 | 0.540 | 0.492 |
| `b12, s1` | `mean` | 71.3% | 20.0% | 0.732 | 0.963 | 0.365 | 0.405 |
| `b12, s2` | `mean` | 42.8% | 26.2% | 0.323 | 0.733 | 0.325 | 0.429 |
| `b12, s3` | `top5` | 45.7% | 21.1% | 0.275 | 0.881 | **0.770** | 0.421 |

At the primary cell (`b10, s2`, `mean`), `monstera` projections correlate across the 24 generic seeds with: `cacao` (`r = +0.798, rho = +0.723`), `lantana` (`r = -0.745, rho = -0.755`), `tulip` (`r = -0.758, rho = -0.763`), `pine` (`r = -0.857, rho = -0.815`), and **`bicycle` (`r = -0.848, rho = -0.863`)** — even though the *ambient* cosine between `monstera` and `bicycle` is only `-0.37`! That gap (`-0.37` ambient vs `-0.848` projected!) is the smoking gun of **severe residual-stream anisotropy**: a dominant low-rank global scene/lighting mode (`bright_top`: `rho(monstera) = -0.588`, `rho(bicycle) = +0.596`, `rho(tulip) = +0.562`) drives nearly all Euclidean projections simultaneously.

#### B. Why Split-Half Cosine `0.963–0.987` Does NOT Prove Concept Specificity
A split-half cosine of `0.96–0.99` merely shows that adding a fixed text prompt (`"tropical plants, a Monstera plant"`) induces a *repeatable* activation shift across seeds (including shared token-insertion, lighting, foliage-density, and border-sink shifts). Because `contrast()` subtracts the imbalanced mean of the other 6 prompts, `tulip`, `pine`, and `bicycle` also achieve `split_cosine = 0.90–0.97` even though at `b12, s3` their unit directions have tiny projection (`9.6–12.8`) onto their *own* uncontrasted changes compared to their contrasted norms (`68.5–80.9`).

#### C. Causal Intervention Direction ≠ Discriminative Probe
Following Park, Choe, & Veitch (ICML 2024, `2311.03658v2.pdf`) and Shabalin et al. (`14_Interpreting_large_text_to_.pdf`, showing >99% dead SAE features in FLUX.1 without PCA whitening), a causal shift vector $\Delta_k = \mathbb{E}[h(\text{generic} + \text{name}_k) - h(\text{generic})]$ is a **primal steering vector** under an OOD text insertion, *not* a **dual linear measurement vector**:

$$w_{\text{LDA}} = \Sigma_{\text{within}}^{-1} (\mu_1 - \mu_0) \neq \Delta_k$$

Euclidean projection $\langle h, \Delta_k \rangle$ implicitly assumes isotropic within-class covariance $\Sigma \propto I$. Our executable counterexample (`review/tests/test_counterexamples.py::test_causal_direction_fails_as_euclidean_probe_under_anisotropy`) constructs an anisotropic residual stream in which the true causal vector has `split_cosine > 0.98`, yet $\langle h, \Delta \rangle$ yields **`AUC < 0.36`** (inverted, mirroring Monstera's `0.349`), while the whitened/Fisher readout yields **`AUC > 0.95`**.

#### D. Spatial Audit of `positions.block10-step2.npz`
- `monstera` bounding boxes (`n = 55` across 14 shown images) sit exclusively in the lower foreground (`median y0 = 0.780`, `median y1 = 0.970`), while `banana_like` boxes (`n = 111`) fill upper/mid image (`median y0 = 0.350`, `median y1 = 0.630`).
- Even restricting `b10, s2` centered `monstera` projection to the **lower half (`y >= 0.5`)** gives `AUC = 0.413` and `rho(bright_top) = -0.630` (upper half: `AUC = 0.333`, `rho = -0.471`).
- Uncentered `top 5%` concentrates on the 1-pixel border (`monstera: 25.6%`, `cacao: 22.2%`, vs `6.15%` random; `tulip: 0.5%`, `lantana: 1.0%`, `bicycle: 1.1%`). Per-position centering yields `cen_top5 = 0.452` (vs `unc_top5 = 0.476`), `cen_bot5 = 0.270`. Static between-position variance accounts for `7.8%–18.5%` of total projection variance.

#### E. Exploratory `b12, s3` Top-5% (`AUC = 0.770, p1 = 0.0164`) Under Correlated Multiple Testing
- Exact Mann-Whitney U (`excl. seed 22`): `AUC = 0.7698`, one-sided `p = 0.0164`, two-sided `p = 0.0327`.
- Sensitivity to probable seed 22: `22_as_pos` → `AUC = 0.7778 (p1 = 0.0126)`; `22_as_neg` → `AUC = 0.7429 (p1 = 0.0242)`.
- **Multiple-testing correction across the 18 Monstera statistics (9 cells × {mean, top5}):**
  - Holm-Bonferroni: **`p1 = 0.2947`**, **`p2 = 0.5894`**.
  - Benjamini-Hochberg FDR: **`p1 = 0.2947`**, **`p2 = 0.5894`**.
  - **Westfall-Young max-stat permutation (20,000 perms, preserving cross-block/step correlation):** **`p1 = 0.1626`**, **`p2 = 0.2862`**.
- **Within-scene stratification:** `forest` (`9+/6-`) = `0.8889`, `wall` (`2+/3-`) = `0.3333`, `sky` (`3+/0-`) = degenerate.
- **Verdict:** Does **not** survive multiple-testing adjustment; `positions.block12-step3.npz` is absent so border-sink contamination cannot even be audited. **Do not reverse the preregistered stop, and do not chase a more expressive probe on 23 images.**

---

### 2. Evaluator Error Sensitivity & Labeling Validity

1. **Human check limits:** `0/15` wrong on confirmed gives one-sided 95% Clopper-Pearson upper bound **FP ≤ 18.1%** (Wilson `[0.000, 0.204]`); `0/3` missed on absent gives **FN ≤ 63.2%** (Wilson `[0.000, 0.561]`). Furthermore, images were hand-picked (not random stratified), judged by one person, and asked with hinted yes/no prompts rather than open naming.
2. **Uniform FN simulation (`audit_other_experiments.py`, 2,000 draws):** Suppose Krea 2 Turbo truly sampled `m_true` distinct plants uniformly per image from the 18 accessible species across 24 images, and the labeler detected each occurrence only with recall `r`:

| `m_true` / img | Recall `r` | E[distinct] | P(distinct ≤ 2) | E[max single] | P(max ≥ 14) |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.00 | 13.5 | 0.000 | 3.8 | 0.0000 |
| 1 | 0.50 | 8.9 | 0.000 | 2.5 | 0.0000 |
| 1 | **0.37** | **7.1** | **0.003** | **2.1** | **0.0000** |
| 2 | **0.37** | **11.4** | **0.000** | **3.1** | **0.0000** |
| 3 | **0.37** | **14.1** | **0.000** | **4.0** | **0.0000** |

   *Crucial caveat:* Uniform FN cannot explain the gap (`1` distinct confirmed, `monstera = 14/24`). **Differential recognizability** (e.g., fenestrated *Monstera* detectable at 90% even when occluded, small *Lantana*/*Calathea* detectable at 5%) *could* widen the apparent gap, though `banana_like_plant = 40/40` and low `spread = 17.55` confirm real visual collapse.
3. **Blinding & dependence flaws:** Single vision model (`claude-opus-5-6`) throughout; `blind_labels_v2.jsonl` explicitly has `blind: false`; `krea2-blind-64` records `extra.recognized = true` on 2/64 images; 26 repeated images carried over across `place-*` runs; `second-labeler` (Qwen3-VL-4B) failed calibration and is **not architecture-independent** from Krea 2's Qwen3-VL-4B text encoder.

---

### 3. Pseudoreplication, Sample Sizes, and Sequential Degrees of Freedom
- **`krea2-place*` (`n = 8`):** Actually **4 plants × 2 seeds**, *not* 8 independent draws. Wilson 95% CIs are wide (`7/8`: `[0.529, 0.978]`; `5/8`: `[0.306, 0.863]`; `2/8`: `[0.071, 0.591]`; `1/8`: `[0.022, 0.471]`; `0/8`: `[0.000, 0.324]`). Comparing `taps s2–7` (`7/8`) vs `s0–1` (`1/8`) confounds position with duration (6 steps vs 2 steps).
- **`krea2-amplify` (`n = 32` pairs):** Pools 4 arms sharing the exact same 8 seeds (`16..23`) — effective independent seed count is 8, so unadjusted McNemar over 32 pairs is anticonservative (as PR 3 itself noted).
- **Development-set reuse:** Seeds `16..39` were repeatedly reused across `gap-check`, `added-tokens`, `name-space`, `amplify`, `place*`, `early-composition`, and `latent-kinds`. **Stage 0 must use fresh seeds (`>= 40`).**
- **Exact McNemar audit (`krea2-early-composition`):** Stored p-values match exact binomial recomputation (`scenes` vs `random` confirmed `0 vs 5`, `p2 = 0.0625`; w/ probable `0 vs 7`, `p2 = 0.0156`). Note `random` confirmed `5/16` includes **4/5 already in `seen`** (`heliconia`, `ti-plant`, `calathea` × 2), leaving only **`1/16`** truly unseen (`fan-palm`).

---

### 4. Definition of the Target Distribution (Answering §7.1)
Uniform coverage over a hand-picked 21-plant list is **not** a defensible production objective:
- Some species (e.g., *Monstera*, *Banana*) genuinely co-occur more often in "tropical garden" photos than *Cacao* or *Papaya* (which are agricultural trees).
- A generic category implies an *assemblage* in `tropical plants` (allowing multiple species per image, raising per-image count vs across-image diversity!) whereas `a geological formation` implies a *single hero subject*.
- Named-prompt success proves **parametric accessibility**, not that every named species belongs equally in every context (`"tropical garden"` vs `"tropical farm"`).

**Defensible target objective (inventory-free at inference):**
Maximize **within-prompt cross-seed semantic entropy / concept-level coverage** $H_{\text{sem}}(p_\theta(\cdot \mid c))$ — operationalized as (a) **distinct open-vocabulary subordinate taxa** across `N` seeds (deduplicated by taxonomic synonymy/rank), separated from (b) **taxa count per image** and (c) **layout/lighting spread** — subject to three constraints:
1. **Category validity:** $P(y \in c \mid x) \ge \tau_{\text{cat}}$ (no drift outside the hypernym).
2. **Explicit-constraint fidelity:** zero degradation on explicitly stated attributes, quantities, relations, and named sibling objects (e.g., `"red"`, `"on the left"`, `"with a dog"`).
3. **Distribution/quality fidelity:** morphological plausibility (`hybrid/malformed` rate not elevated) and visual quality / preference non-inferior to baseline (using *relative* metrics such as TPIPS-Vendi or human/dual-VLM open naming, never raw CLIP/LPIPS distance).

Crucially, **open-vocabulary evaluation across unlisted valid concepts** (e.g., *Aglaonema*, *Dracaena*, *Alpinia*) must become first-class alongside fixed-list benchmarks, so methods are not penalized for generating valid unlisted members.

---

## V. Literature and Prior-Art Findings

### Supplied Papers (All 8 Read in Full)
1. **Park, Choe, & Veitch (ICML 2024), `2311.03658v2.pdf`** — *The Linear Representation Hypothesis and the Geometry of LLMs*: Formalizes the **causal inner product** (dual measurement vs primal intervention, Thm. 2.2/2.5/3.2). Directly explains why Euclidean projection onto a causal shift fails under anisotropic covariance. Also notes non-binary/part-of relations (`thing⇒part`) fail simple binary linearity — directly relevant to competing mutually exclusive hyponyms.
2. **Kwon, Lee, & Choi (ICML 2026), `2606.06813v1.pdf` (DAVE)** — *Breaking the Lock-in*: Prop. E.5–E.6 explains early DC collapse under MSE flow matching. **Critical nuance:** Table 1 shows low CFG (`w=2`) recovers **34%–99%** of DAVE's Recall gain (often with better FID); **`Ours Random` beats `Ours` on FLUX.1-dev Recall**; and on **SD3.5-Large-Turbo (Table 5)** DAVE moves Recall only `0.384 → 0.431` (Vendi `1.383 → 1.643`), measuring layout/style rather than subordinate identity. *(Note: minor typo — Fig. 13 p. 21 duplicates a caption.)*
3. **Baryshnikov & Ryabinin (2023), `2310.09247v1.pdf`** — *Hypernymy Understanding Evaluation via WordNet*: Defines ISP & SCS; Table 3 shows SCS correlates only moderately with human diversity (`r = 0.40–0.52`); Fig. 2 shows **SCS spikes spuriously under low steps / OOD noise**; Fig. 3 shows CFG trades SCS for ISP monotonically; Table 4 shows caption frequency weakly explains ISP/SCS (`0.00–0.29`); Table 11 shows hypernym–hyponym CLIP cosine correlates **positively with ISP (`+0.40`) and negatively with SCS (`-0.14` to `-0.19`)**.
4. **Dahary, Koren, Garibi, & Cohen-Or (June 2026), `2603.28762v2.pdf`** — *On-the-fly Repulsion in the Contextual Space*: Applies batch Vendi repulsion inside MMDiT text tokens (`tau = 1` first step only for Flux-dev, plus late single-stream blocks, `M = 50–100` inner-block steps). **Three independent catches:**
   - **Prose/math inversion (p. 4):** Eq. (4) defines $\mathcal{L}_{\text{div}} = -\sum \lambda_k \log \lambda_k$ (which is **positive** von Neumann entropy, not negative!); Eq. (2) performs gradient *ascent* (`+`), so the formula works, while the prose calling it "negative entropy" is inverted.
   - **Table 8 vs Table 7 discrepancy (p. 18):** On SD3.5-Turbo, Table 8 "All blocks" (`Vendi 1.764, IR 0.829`) equals Table 7 `[0, 1/4]`; on SD3.5-Large, Table 8 "All blocks" (`1.960, 0.852`) equals Table 7 `[6/7, 1]`.
   - **Suspicious CADS baseline (Table 2 & 3):** Reports `CADS s = 10^-20` collapsing ImageReward from `1.075 → 0.377` (Appendix A claims `s ∈ [0.1, 0.7]`) — likely a bug in their CADS reimplementation or rescaling term! Do **not** cite their paper as proof CADS fails.
   - *Takeaway:* Batch-coupled (`B >= 4`), coarse diversity (explicitly disclaims fine-attribute control in Limitations).
5. **Shabalin et al. (2025), `14_Interpreting_large_text_to_.pdf`** — *Interpreting Large T2I Diffusion Models with Dictionary Learning (FLUX.1 Schnell)*: **Directly confirms extreme MMDiT residual-stream anisotropy** — standard SAEs produce **>99% dead features** without **PCA whitening** (Sec. 3.3–3.4, Fig. 5)! Also notes steering is *localized* to compatible prompts (Sec. 5.3).
6. **Tinaz, Fabian, & Soltanolkotabi (NeurIPS 2025), `2504.15473v2.pdf`** — *Emergence and Evolution of Interpretable Concepts*: Shows scene layout emerges during step 1 (`t = 1.0`), style shifts mid-trajectory (`t = 0.5`), and **Appendix D & G (Figs. 17–18)** document **context-free activations firing exclusively at borders/corners regardless of semantics** — matching our exact border-sink finding on Krea 2 `b10.s2`!
7. **Toker, Orgad, Ventura, Arad, & Belinkov (ACL 2024), `2024.acl-long.524.pdf`** — *Diffusion Lens*: Shows LM text encoders (T5-XXL, unlike CLIP) retrieve knowledge **gradually across layers** — general category → class → exact species (Figs. 9–10), with uncommon concepts emerging only in upper layers. Explains why tapping 12 layers of Qwen3-VL-4B matters and why a generic hypernym halts early in semantic specificity. Also reports human-human κ = 48.2% on ambiguous early object presence and notes their annotators were instructed to be "liberal towards a positive answer."
8. **He et al. (Jan 2026), `2601.15441v1.pdf` (CASL)** — *Concept-Aligned Sparse Latents*: Supervised SAE alignment on U-Net `h`-space requiring 1,000 real images/concept + ~6h A100 training; tested only on narrow single-domain DDPMs (CelebA-HQ, AFHQ-Dog, LSUN-Church), not open-vocabulary DiTs. Table 11 shows EPR varies wildly across classifier backbones (`ViT-B/16` vs `ResNet18`). **Not suitable as a name-free cross-category expansion method.**

### Overlooked External Primary Literature (Verified via Search/Browse)
- **`F16/krea2-turbo-sda`** (Hugging Face model card verified in full): Rank-32 LoRA (`alpha=32`, 109 images, 200 steps, `lr=2.5e-4`), **trained strictly at `sigma = 0.9567` (Turbo step 1; step 0 is pure noise)**, teacher = Krea 2 Raw (no CFG), loss = `1 - cos(dS, dT)` in CLIP ViT-H/14 + Forward XM best-of-5 + Huber 0.08 self-anchor, mandatory `gate=2` (steps 0–1 only). Explicitly caveats: *"does not change prompt semantics."*
- **Yuan et al. (Dec 21, 2026), `arXiv:2612.35009v1`** — *Analyzing and Stabilizing Classifier Score Distillation (ASCSD)*: Controlled GMM theory + T2I score interpolation showing **condition granularity governs mode collapse in CFG-augmented distillation**! Coarse prompts produce group-level classifier-score directions $-\nabla_{x_t}\log p(c \mid x_t)$ that collapse subordinate modes; finer condition groupings yield more mode-discriminative directions! Directly explains why hypernyms collapse disproportionately in distilled Turbo models and suggests **fine-condition-aware distillation**.
- **ReSeed (`arXiv:2610.37110v1`, ICLR 2027):** Step-1-only tiny bias (`0.00196%` params on FLUX.1-dev) aligning student first-step velocity to teacher secant velocity; recovers ~90% of teacher diversity gap (visual/feature diversity; subordinate taxa untested).
- **Bhat et al. (ECCV 2026), `arXiv:2606.27371v1`** — *Don't Settle at the Mode! Feature Self-Guidance*: Batch dispersion on early MMDiT features (block 2 on FLUX.1-dev, `t ∈ [1.0, 0.8]`) paired with **same-block manifold projection** $\beta B_\ell(\tilde{h}) + (1 - \beta)\tilde{h}$ (missing from PR 3/4).
- **Sadat et al. (`arXiv:2310.17347`, CADS):** Simple condition-annealed Gaussian noise on text conditioning — **completely omitted** from the team's experiments!
- **GFT (`arXiv:2501.15420`, ICML 2025):** Explains how guidance-free models bake sampling temperature into weights.
- **DIMCIM (Teotia et al., ICCV 2025, `arXiv:2506.05108v1`):** Formalizes default-mode diversity ("Does-it") vs generalization ("Can-it") and shows 0.85 correlation with training-data diversity; scaling models increases generalization *while lowering default-mode diversity*.
- **ELROND (Skierś, `arXiv:2602.10216v2`, Oct 2026):** Recovers conditioning-space tangent directions via gradients, decomposes via PCA/SAE, and injects into token embeddings to mitigate mode collapse in distilled models (including FLUX Schnell). Interesting but gradient-heavy per prompt unless amortized.
- **SHIFT (`arXiv:2604.09213v2`, Oct 2026):** Contrastive DiT activation steering across flow-matching layers (concept removal/style/add; supervised per target concept).
- **Concept Reachability (Rodriguez, `arXiv:2505.19313v1`, May 2025):** Shows underspecification/scarcity causes sharp phase transitions in prompt reachability while steering retains reachability.
- **SliderSpace (`arXiv:2502.01639v1`, Feb 2025):** Low-rank LoRA decomposition of visual capability directions (unsupervised per-prompt/concept, high training cost per domain).
- **T-DIG (`arXiv:2610.29003v2`, Nov 2026) & Semantic Browsing (`arXiv:2606.23679v1`, June 2026):** Both are **explicit LLM prompt-rewriting systems** (T-DIG trains Qwen3.5 LoRA via GRPO). Not eligible as the primary internal solution, **but `TPIPS-Vendi` from T-DIG is a strong evaluation metric reference**, and T-DIG serves as an upper-bound prompt-expansion baseline.
- **DiffuSteer (Wang, Ding et al., *Neurocomputing*, July 2026):** Only bibliographic abstract/ScienceDirect record available (open full text inaccessible); not relied on for claims.
- **Krea 2 official README (`krea-ai/krea-2`):** Explicitly recommends *"train LoRAs on RAW and apply them on Turbo"*.
- **Qwen3-VL-4B config (`Qwen/Qwen3-VL-4B-Instruct/config.json`):** Verified `"tie_word_embeddings": true` (so `lm_head` shares weights with `embed_tokens` if the full checkpoint is present locally — unverified for ComfyUI's repackaged single-file safetensors).

---

## VI. Revised Causal Model

The original team's A / B / C taxonomy *(A: weak seed signal; B: needs extra conditioning; C: strong dominant mode)* is **incomplete and non-exclusive**: C and B readily co-occur, A conflates *signal existence* with *isotropic linear detectability*, and **Turbo distillation (`D`)** is missing altogether.

```mermaid
flowchart TD
    K["1. Parametric Knowledge W<br/>(Morphology stored in weights)"] --> A["2. Named-Prompt Accessibility<br/>Enc(generic, name) -> concept c"]
    A --> S["3. Generic Conditional Support<br/>p(c | generic) > 0?"]
    S --> Q["4. Mode Skew (Raw Base Prior)<br/>MSE DC collapse + caption skew"]
    Q --> D["5. Distillation Amplification (Turbo)<br/>Coarse-cond CSD + step-1 sigma=0.9567"]
    D --> R["6. Noise-to-Mode Routing<br/>x_1 + step 1 choose attractor basin"]
    R --> T["7. Transmission (blocks 0-11)<br/>Added name tokens carry c (5/8 @ b7 s2-7)"]
    T --> C["8. Compositional Competition<br/>Default banana-like/monstera crowds scene"]
    C --> E["9. Evaluator Detectability<br/>Single-VLM recall skew & recognizability"]
    R -. "Unwhitened Euclidean probe<br/>fails under anisotropy (AUC 0.35)" .-> P["Probe Readout ≠ Signal Existence"]
```

**Nine distinct causal quantities that must NOT be conflated:**
1. **Parametric knowledge** (exists in transformer/TE weights).
2. **Named-prompt accessibility** (`18/21` on `tropical-plants` — lower bound on #1).
3. **Generic conditional support** (`p(c | generic) > 0` vs literally `0`).
4. **Conditional probability / skew** (why `monstera` = 14/24 and `papaya` = 0/24).
5. **Distillation-induced collapse** (Turbo `40/40` banana-like vs Raw `2/8`, driven by coarse-conditioning classifier scores [`arXiv:2612.35009`] and step-1 `sigma = 0.9567` [`SDA`, `ReSeed`]).
6. **Sampling / routing** (whether initial noise `x_1` can steer basins *without* changing `C`).
7. **Representation existence vs probe detectability** (linear Euclidean projection fails under anisotropy and border sinks).
8. **Transmission & rendering** (added multi-token states at `taps` / `block.07.text` steps 2–7 cleanly steer `blocks 8–11`!).
9. **Evaluator detectability** (small/occluded taxa missed disproportionately).

**Key implication:** Solving SemanticExpansion does **not** require step 6–7 to already carry a *pre-existing discrete plant identity* in an unmodified generic run! An external stochastic module `SlotGen(C, Z)` or a fine-condition-aware distillation LoRA intervenes directly at **step 4–5 (or injects at step 7)** to broaden the realized distribution using existing parametric knowledge (#1).

---

## VII. Architectural Comparison

Recall the 5-way boundary: (1) explicit names at inference *(disallowed as primary)*; (2) named examples for mechanism discovery *(allowed)*; (3) named examples for offline training *(allowed)*; (4) transferable name-free runtime mechanisms *(target!)*; (5) genuinely new knowledge *(out of scope)*.

| Rank | Candidate | Missing Info Source | Variation Source | Preserves Validity / Constraints | Avoids Mean Collapse | Runtime Concept List? | Unseen-Domain Generalization | Supporting / Contradicting Evidence | Data / Compute (96 GB GPU) | Smallest Falsifying Test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1** | **Self-Distilled Multi-Token Latent Slot Generator** `C' = [C, SlotGen(C, Z)]` *(cond. flow-matching / VQ-AR on `taps` `12×2560`, offline-trained)* | Offline hypernym pairs distilled into `SlotGen` weights + frozen Krea 2 | Independent semantic seed `Z ~ P(Z)` | Generic `C` stays untouched; train w/ constrained prompts + CFG-like slot scaling | **Generative** (CFM / discrete VQ), *never* MSE regression! Models joint cross-tap + cross-token modes | **No** (boundary 3→4) | **Open question (main risk!)** — tests if hypernym→hyponym jump transfers across categories vs memorizing a dictionary | **Pro:** `added-tokens 15/16`, `taps s2–7 7/8`, cross-context portability, `name-space` shows 1-token mean fails. **Con:** Gaussian `name-space` failed; risk of OOD dead zones / dictionary memorization | ~2–4k `(cat, hypo)` cached Qwen3-VL embeds (~5 min encode); **<1 hr train, 0 diffusion backprop!** (<16 GB VRAM) | Train on 100 cats, test **zero-shot** on 3 held-out cats vs `gaussian name-space` & `wrong-category` swap (Branch 1A) |
| **2** | **Distillation-Recovery / Fine-Condition Step-1 LoRA** *(deterministic `x_1`-routed, `sigma=0.9567`, rank 32; `SDA`/`ReSeed`/`ASCSD`-inspired)* | Frozen Raw / diverse hyponym-conditioned teacher velocities | Diffusion noise `x_1` (deterministic adapter!) | Self-anchor (Huber) + `gate=2` preserves explicit prompts & quality | Marginal distribution matching / best-of-K / Raw-teacher cosine dispersion (no MSE averaging to 1 mode) | **No** (boundary 3→4; or pure Raw teacher!) | **High** (modifies distillation collapse globally, not per-category!) | **Pro:** `F16/krea2-turbo-sda` works in 200 steps; `ReSeed` recovers ~90% teacher diversity; `arXiv:2612.35009` explains coarse-cond collapse; Krea README says train on Raw. **Con:** `SDA` disclaims semantic shifts; Raw may still lack species! | 100–500 prompts, 200–1000 steps; ~15–60 min, ~55–70 GB VRAM (BF16 LoRA) | Stage 0: test existing `SDA LoRA` + `raw-then-turbo (sigma=0.9045)` first! |
| **3** | **Training-Free Conditioning/Feature Exploration** (`CADS`, Raw low-CFG, `Feature Self-Guidance` w/ projection, `ELROND`*) | Frozen base model prior | Noise in `taps` (`CADS`) or batch dispersion (`FSG`/`CR`) | Annealing (`CADS`) or manifold projection (`FSG`) | Stochastic perturbation / batch repulsion | **No** | **High** (if effective!) | **Pro:** Zero training, `CADS` untested! **Con:** `DAVE` weak on SD3.5-Turbo; `CR` coarse & batch-coupled (`B>=4`); `CADS` risks drift; `ELROND` needs per-prompt grads | Zero train; negligible–25% inference overhead (`ELROND`: heavy) | Stage 0: `CADS` sweep & Raw CFG |
| **4** | **Deterministic/Stochastic Transformer LoRA (Raw + Turbo, full steps)** | Teacher / diversity-regularized reward (e.g., Vendi/coverage) | `x_1` or `Z` injected via AdaLN/FiLM | KL/velocity anchor to base model | Distribution-matching or repulsive reward across batch | **No** (boundary 3→4) | High if trained broadly | Weak direct signal without Stage 0; full-step editing risks quality collapse (`SDA` had to gate to steps 0–1) | 4–12 hrs, ~65–85 GB VRAM | Only pursue if Stage 1A/1B hit ceiling |
| **5** | **Frozen Qwen3-VL Latent Continuation** *(soft embedding rollout using tied `embed_tokens`)* | Qwen3-VL LM pretraining prior | Temperature sampling in *continuous* logit-weighted space | Appends soft tokens to `C` | Sampling prevents mean collapse | **Borderline** (discrete token decoding = **disguised prompt expansion!**) | Very high (LM knows world taxonomy) | Unverified if ComfyUI TE keeps `embed_tokens`; chat-template mismatch; may emit unrenderable concepts | Zero train; extra LM forward pass | Check safetensors keys first; **low priority** due to objective boundary |
| **6** | **SAE / CASL Probing & Steering** | Unsupervised/supervised sparse basis | Feature modulation | High (if monosemantic) | Per-feature selection | Often needs concept labels (CASL) | Low–medium | `FLUX.1` needs PCA whitening (`Shabalin 2025`); `CASL` needs 1k real imgs/concept & 6h A100 | 6+ hrs + large cache | **Not recommended** |

*Practical RTX PRO 6000 Blackwell (96 GB) / ComfyUI / Quantization notes:*
- **Branch 1 (`SlotGen`)** outputs a `[B, m, 12, 2560]` tensor appended directly to cached conditioning `prompt_embeds` — tiny VRAM overhead (<100 MB), trivially seedable via an **independent semantic seed `Z`**, cacheable, planner-pass consistent, and **orthogonal to diffusion LoRAs**! *Caveat:* Check ComfyUI's `comfy_model.py:351,391` (`mask=None`) and quantized text-encoder embedding scale calibration (calibrate `SlotGen` against BF16 and FP8 outputs).
- **Branch 2 (`Step-1 LoRA`)** is native ComfyUI `.safetensors` LoRA (`gate=2` schedule compatible with custom semantic schedules), zero extra inference VRAM, zero separate `Z` seed (routes via diffusion seed `x_1`), works cleanly with quantized diffusion backbones (verify LoRA merging precision!).

---

## VIII. Recommended Research Roadmap

### Continue
- Preserve preregistered decision rules, exact McNemar/Clopper-Pearson stats, replay-hash verification, and `krea2` upstream-aligned runner.
- Keep `taps` and `block.07.text` (steps 2–7) as verified injection interfaces (from PR 3).
- Upgrade evaluation to **fresh blind batches + open-vocabulary taxa naming + independent dual evaluator** (never reuse Qwen3-VL-4B as "independent" labeler).

### Stop Immediately
- **Stop** probing natural single-concept directions inside unmodified generic Turbo runs (`krea2-latent-kinds` follow-ups, `b12.s3` chasing, or fitting nonlinear probes to 23 images).
- **Stop** using uncentered `top 5%` spatial summaries or imbalanced `contrast()` centering across heterogeneous object/tree prompts.
- **Stop** relying on single-VLM labeling with unblinded (`blind: false`) or previously viewed carry-over images.

### Hold
- Hold `krea2-scene-settings` expansions and additional `landforms` phrasing sweeps until Stage 0 clarifies distillation vs base-model bias (and keep `landforms` + untouched held-out hierarchies clean for Stage 1 generalization tests!).
- Hold multi-category full-transformer RL/GRPO or SAE/CASL training.

### Reconsider Previously Rejected / Deprioritized Approaches
| Approach | Original Reason Rejected / Held | Reassessment Verdict |
| --- | --- | --- |
| **Learned stochastic conditioning adapter** | Stalled by `hypothesis-matrix.md` pending natural-signal localization | **Reopen (Top Priority after Stage 0).** All 3 `research-contracts.md:105` gates are already met; natural-signal detection is unnecessary. |
| **Raw vs Turbo comparison** | Held due to Raw speed (78.5s/img) & pilot `raw-then-turbo` stopping at `0.957` | **Reopen narrowly in Stage 0.** Handover at `sigma = 0.90453` costs only ~17s/img (~11 Raw steps + 6 Turbo steps) and isolates step 1! |
| **Statistical conditioning models** | Rejected after Gaussian `krea2-name-space` failed | **Reopen in nonlinear/multimodal form only.** Unimodal Gaussian failure says nothing about joint cross-tap conditional flow matching / VQ-AR (`SlotGen`). |
| **Minimum-intervention test (`place-minimum.json`)** | Planned on PR 3, not yet run | **Hold (low priority).** Useful for trimming `SlotGen` injection sites later (e.g., `until_block=11`, `steps 2–4`), *not* a blocker for Stage 0 or Stage 1A. |
| **Later-step seed amplification** | Deferred after steps 0–1 failed | **Keep deferred.** Less principled than `FSG` (w/ manifold projection) or `SlotGen`/`Step-1 LoRA`. |
| **Name-dependent diagnostics** | Properly barred from production | **Keep separate.** Essential for offline training supervision (boundary 3) and upper-bound oracle baselines; never for inference. |

### Newly Identified Opportunities
1. **`F16/krea2-turbo-sda` (`gate=2`)** empirical test specifically for *subordinate semantic taxa* (not just Vendi/CLIP spread!).
2. **`CADS`** (`arXiv:2310.17347`) training-free baseline on `taps` (properly calibrated, avoiding Contextual Repulsion's broken `s=10^-20` setting).
3. **Fine-condition-aware distillation** (`arXiv:2612.35009`) + **`ReSeed`** step-1 bias (`arXiv:2610.37110`) for Krea 2 Turbo.
4. **`TPIPS-Vendi`** (`arXiv:2610.29003v2`) as a supplementary continuous axis-specific diversity metric alongside open-vocabulary taxonomic counting.
5. **Independent check of ComfyUI `qwen3vl` safetensors keys** (verifying `embed_tokens` presence & mask behavior in `comfy_model.py`).

---

## IX. Complete Next-Experiment Specification

This is a **2-stage, decision-gated protocol** executable on a single **RTX PRO 6000 Blackwell (96 GB)**. Do not skip Stage 0; do not run Stage 1 until Stage 0 hits its stopping gate.

### Stage 0 — Distillation vs Base-Model Hypernym Collapse (Decisive Gate)

- **Research question:** Does eliminating Turbo's step-1 distillation (`sigma = 0.95672`) or adding simple condition-annealed noise (`CADS`) recover missing subordinate plant species on fresh seeds — or does hypernym collapse persist in Raw and post-step-1 generation?
- **Competing hypotheses:**
  - *H0 (Distillation-dominated):* `raw-then-turbo (sigma=0.90453)`, `turbo-sda`, and/or `raw-g0/raw-native` recover substantially more distinct subordinate taxa than `turbo-native`.
  - *H1 (Base-prior-dominated):* Raw and post-step-1 arms still collapse to ~1–2 dominant taxa (even if visual spread rises and `banana_like` drops).
  - *H2 (Layout-only recovery):* `turbo-sda` raises visual spread and lowers `banana_like` without increasing distinct subordinate taxa (confirming its model card caveat).
- **Mechanistic rationale:** Directly resolves the pilot `raw-then-turbo` handover flaw (`0.957` → `0.90453`), tests the sole active node of `F16/krea2-turbo-sda` (`sigma=0.9567`), and evaluates the omitted `CADS` baseline on identical seeds.
- **Required implementation & pre-checks:**
  1. Consolidate PR 1's latest `docs/visual-labeling.md` + runner onto a clean experiment branch (do not mutate PRs 1–4).
  2. Add `handover_sigma = 0.90453` support to `raw-then-turbo` (Raw `mu = 0.90625`, first 11 steps down to `0.90220`, Euler interpolate or start Turbo step 2 at `0.90453` — log exact sigma delta!).
  3. Add LoRA loading for `F16/krea2-turbo-sda` applied strictly to Turbo steps 0–1 (`gate=2`). Verify SHA256 and exact weight parity.
  4. Add `CADS` on `taps` (`y_tilde = sqrt(gamma) * y + s * sqrt(1 - gamma) * eps`, with `gamma` linearly annealed from `0 -> 1` over `t ∈ [1.0, 0.7]`, `tau_1 = 0.7, tau_2 = 1.0`, noise calibrated by **matching std per tap** — pre-calibrate `s` on 4 **dev** seeds `100..103` so `quality` stays `>= 3/4 good` and `category_adherence == yes` before running test seeds!).
  5. **Record local Qwen3-VL safetensors header** (`embed_tokens` presence? FP8 vs BF16?) for Stage 1 planning (read-only metadata check, 5 sec).
- **Inputs & existing artifacts:** Krea 2 Raw + Turbo BF16 checkpoints, Qwen3-VL-4B TE (full BF16 if available; log exact precision), VAE; `concepts/tropical-plants.json` (18 drawn-by-name concepts from v2 primary) and `concepts/landforms.json` (secondary prompt check).
- **Experimental arms (16 fresh seeds `40..55` for `"tropical plants"`):**
  - `A0`: `turbo-native` (8 steps, `mu=1.15`, `g=0`) — **negative/baseline control**
  - `A1`: `turbo-sda` (`F16/krea2-turbo-sda`, `gate=2`, steps 0–1)
  - `A2`: `raw-then-turbo-s90` (Raw `g=3.5` from `1.0 → 0.90453`, then Turbo steps 2–7)
  - `A3`: `cads-turbo` (pre-calibrated `s` on dev seeds `100..103`, applied on `taps` steps 0–2)
  - `A4`: `raw-g0` (52 steps, `mu=0.90625`, `g=0`) — fast guidance-free Raw control (~39s/img)
  - `A5`: `raw-native` (52 steps, `mu=0.90625`, `g=3.5`) — full base-model reference (~78.5s/img)
  - *Secondary sanity check (8 seeds `40..47`, `"a geological formation"`):* `A0`, `A1`, `A3` only (24 images).
  - *Positive reference (no new GPU needed if reusing gap-check named criteria, or 16 seeds `oracle-list` on `turbo-native` = +16 images, ~1.6 min)*: **include `A_oracle`** (`"tropical plants, <3 random drawn-by-name>"`) to anchor upper-bound distinct taxa count on the exact same seeds `40..55`!
  - **Total images:** `7 × 16 + 24 = 136` images (+ 8–12 dev images for CADS `s` calibration).
- **Sample selection & dev/held-out separation:**
  - Seeds `100..103` = CADS scale calibration only (excluded from metrics).
  - Seeds `40..55` = **fresh confirmatory Stage 0 test set** (never used in PR 1–4!).
  - Validation & held-out concept hierarchies remain **completely untouched** for Stage 1.
- **Evaluation protocol (blind, dual-check):**
  - Fresh blind shuffle across all arms (no carry-over images from PR 1–4, no arm/folder names in context).
  - **Primary labeler:** Open-vocabulary taxon naming *before* fixed-list lookup (record every identifiable tropical genus/species, `confirmed`/`probable`, `morphology`, `hybrid`, `technical_quality`, `category_adherence`, `banana_like_plant`).
  - **Human audit (mandatory):** Random **stratified** sample of 36 images (6 per main arm, blind-shuffled) scored by a human with **open naming + presence**, reporting exact confusion matrix and Clopper-Pearson CIs.
- **Primary & secondary metrics:**
  - **Primary:** (1) Distinct **confirmed** drawn-by-name listed concepts across 16 seeds (`D_16`); (2) Paired per-seed indicator of ≥1 **non-usual** (`not {monstera, banana, bird-of-paradise, travellers-palm}`) confirmed listed concept (`S_new`, exact one-sided McNemar vs `A0` with Holm correction across 5 comparisons `A1..A5` vs `A0`).
  - **Secondary:** Open-vocabulary distinct real tropical genera (`D_open`, deduplicated), per-image taxon count, `banana_like_plant` rate, `visual spread` (16×16 / DINO/CLIP distance), `hybrid/malformed` rate, `good_quality` rate, `category_adherence` rate.
- **Statistical analysis & power:** With 16 paired seeds, `6 vs 0` discordant pairs yields exact one-sided McNemar `p = 0.0156` (two-sided `0.0312`), `7 vs 0` yields `p1 = 0.0078` (survives Holm over 5 arms: `0.039`). Report exact Wilson/CP 95% CIs for all rates and bootstrap 95% CIs (10,000 draws over seeds) for `D_16` and `D_open` differences vs `A0`.
- **Decision / stopping rules (preregistered):**
  - **Quality/category validity gate (per arm):** An arm fails usability if `good_quality < 12/16`, `hybrid/malformed >= 4/16`, or `category_adherence != yes` in `>= 4/16`.
  - **H0 supported (→ Branch 1B):** Any usable arm in `{A1, A2, A4, A5}` achieves **`D_16 >= 5`** (vs `A0` expected ~1–2), **Holm-adjusted paired `p1 < 0.05`** on `S_new` (or `>= +4` gain in `D_open` with CI excluding 0), and drops `banana_like` to `<= 10/16`.
  - **H2 (layout-only):** `A1` lowers `banana_like` by `>= 6/16` or raises `spread >= +2.0` while `D_16 <= 2` and `D_open` CI overlaps 0.
  - **H1 supported (→ Branch 1A):** `A2`, `A4`, and `A5` are all usable yet **all** achieve `D_16 <= 3` and fail Holm `S_new` vs `A0` (even if `banana_like` drops).
  - **Inconclusive:** `D_16 = 4`, unadjusted `p < 0.05` but Holm `>= 0.05`, or human audit reveals `> 25%` FP / mismatch changing arm ordering → double seeds (`56..71`) *only* for the borderline arm and `A0` before branching.
- **Estimated compute & effort:**
  - VRAM: `~58 GB` peak (`A2` keeps both Raw and Turbo resident, matching `baseline.md:217`).
  - Runtime: `A0` 1.6m + `A1` 1.8m + `A2` 4.5m + `A3` 1.8m + `A4` 10.4m + `A5` 21m + `A_oracle` 1.6m + landforms 2.4m + dev calib 1.5m ≈ **47–60 min GPU + ~20 min coding/eval** (engineering effort: ~0.5 day).

---

### Stage 1 (Conditional on Stage 0)

- **Branch 1A (if H1 holds — Base-prior-dominated): Minimal Cross-Category Self-Distilled Latent-Slot Generator (`SlotGen`)**
  - **Core hypothesis:** A lightweight conditional generative model `SlotGen(C_pool, Z) -> Δ_slots ∈ R^{m × 12 × 2560}` (`m = 3` tokens) trained offline with **conditional flow matching** (or discrete Residual-VQ + small AR prior) on cached Qwen3-VL multi-tap `(generic_prompt, ", " + hyponym)` pairs — **with zero 12.8B diffusion backprop** — transfers modality-preserving subordinate semantic states to **wholly unseen categories**.
  - **Dataset:** ~120–160 training categories × 25 hyponyms each (built offline via WordNet/Wikidata — *offline training only, zero runtime list!*) encoded once with Krea 2's Qwen3-VL-4B (`~3,500` prompts, **<5 min GPU**). Hold out **3 entire categories** (e.g., `landforms` + 2 untouched held-out categories) + 25% of `tropical-plants` species (never seen during training) + explicit-constraint test prompts (`"red <cat> on the left beside a wooden chair"`).
  - **Arms (on 24 fresh seeds per held-out category):** (i) `turbo-native`, (ii) `gaussian name-space` (matched-norm unimodal baseline), (iii) `wrong-category SlotGen` (**negative control**: feed `C` from an unrelated category!), (iv) `SlotGen(C, Z)` (independent semantic seed `Z`), (v) `oracle-list` (**upper bound**).
  - **Pass criterion:** Beats `turbo-native`, `gaussian`, and `wrong-category` on **at least 2 of 3 wholly unseen categories** (Holm-adjusted paired `p1 < 0.05` on `S_new` or `D_open` gain ≥ +3 distinct valid taxa) with **≥ 85% explicit-constraint preservation** and no quality/hybrid regression (`< 4/24`).
  - **Fail criterion:** Succeeds on held-out *species* of *seen* categories but fails wholly *unseen* categories → confirms dictionary memorization; do not scale offline dataset blindly — pivot to Stage 1A-v2 adding frozen MMDiT velocity-matching supervision (rank-reduced) or Branch 1B.
  - **Compute:** ~10–30 min training (`< 16 GB` VRAM!), ~15 min generation/eval.

- **Branch 1B (if H0 holds — Distillation-dominated): Fine-Condition Step-1 Distillation-Recovery LoRA**
  - **Core hypothesis:** Training a rank-32 LoRA (`sigma = 0.9567`, `gate=2`, ~300–600 steps, inspired by `F16/krea2-turbo-sda`, `ReSeed`, and `arXiv:2612.35009`) where the student sees **only generic prompts** + noise `x_1`, while matching the marginal diversity/cosine-velocity distribution of **fine-condition teacher outputs** (`Raw(generic, rand_hyponym)` or `Raw(generic, g=1.0)`), recovers subordinate taxa across **unseen categories** without inference-time `Z` or concept lists.
  - **Controls:** `turbo-native`, `F16/krea2-turbo-sda`, `Raw` reference, **wrong-category / pure-noise control**, plus explicit-constraint preservation prompts.
  - **Compute:** ~30–60 min GPU on 96 GB (~60–75 GB VRAM).

---

## X. Handoff to the Original Research Coordinator

**Before running your next GPU experiment, fix these 5 items:**
1. **Unify branches:** Merge/reconcile PR 1 (`7971190`, 25 commits missing in PR 4), PR 2 (`022938d`, 29 missing in PR 4), PR 3 (`494afba`), and PR 4 (`995da36`) so contracts (`docs/visual-labeling.md`), `components.py`, and results live cleanly on one base.
2. **Patch `early_composition.py`:** Fix donor-leak filtering (`pineapple` = `bromeliad` on `plants.s26`, effective count `1/16 fails`) and decouple `control` distance ratio from `damaged_images >= 4` at line 130.
3. **Patch `components.py` (if ever reused):** Center/z-score spatial maps before `top-k` (line 209–212), stop using imbalanced `contrast()` over mixed object/tree prompts (line 179–182), and match contrastedness in line 197. Keep `krea2-latent-kinds` **stopped**.
4. **Upgrade evaluation:** Stop reusing Qwen3-VL-4B as second labeler (shares text-encoder weights) and stop carrying over previously seen/unblinded images (`blind: false`). Adopt open-vocabulary naming first + a blind, stratified 36-image human audit on fresh seeds `40..55`.
5. **Run Stage 0 immediately** (see Section IX): Test `turbo-native`, `F16/krea2-turbo-sda (gate=2)`, `raw-then-turbo` handed over at **`sigma = 0.90453` (covering step 1!)**, `cads-turbo`, `raw-g0`, `raw-native`, and `oracle-list` on 16 fresh seeds (~47–60 min GPU). Use its preregistered gate to pick **Branch 1A (`SlotGen`, zero diffusion backprop)** vs **Branch 1B (Fine-Condition Step-1 LoRA)**.

**What to keep intact:** Your preregistered rules, exact replay checks, `krea2` upstream-aligned runner, `taps`/`block.07.text` causal findings, and scientific honesty about negative results.

---

## XI. Review Coverage and Limitations

### Exact Repository Revisions Reviewed
| Ref | Branch | Verified HEAD SHA |
| --- | --- | --- |
| `main` | `main` | `8734f9e63299a5954f6d10fab2dc33dd4fd71612` |
| PR 1 | `xmarre/project-thread-7alo1g` | `7971190b15c97668475519319575a45552c7918a` |
| PR 2 | `xmarre/project-thread-17kxk3` | `022938d1bccc36caa74be8d139dd116226ebc124` |
| PR 3 | `xmarre/project-thread-xf9uyd` | `494afbaf7e5891f0b87376d0b8191d5bed98b5c7` |
| PR 4 | `xmarre/project-thread-chm6kh` | `995da36444f6499778af58a763e6ef8cbe65137f` |

Review branch: `review/gemini-independent-audit` (branched from PR 4 head; initial checkpoint commit `b0a5b63`). No existing branch or PR was modified.

### Upstream Source Code Inspected (Full Files)
- `krea-ai/krea-2` (`db3984f`): `krea2_mmdit.py`, `krea2_encoder.py`, `krea2_sampling.py`.
- `Comfy-Org/ComfyUI` (`0044fea`): `comfy_model.py`, `comfy_te.py`.
- `huggingface/diffusers` (`v0.43.0`): `diffusers_transformer.py`, `diffusers_pipeline.py` (all 720 lines read).

### Project Source Code, Plans & Artifacts Inspected
- **PR 4:** `docs/research-contracts.md`, `evaluation-protocol.md`, `visual-labeling.md`, `docs/literature/*`, `docs/experiments/{krea2-baseline, krea2-early-composition, krea2-latent-kinds, krea2-late-reading}.md`, `docs/results/{krea2-pilot, krea2-gap-check, krea2-second-gap-check, krea2-scene-repetition, krea2-scene-settings, krea2-early-composition, krea2-latent-kinds}.md`, `semantic_expansion/{latent_kinds, early_composition, scene_repetition, setting_check, gap_check, metrics, power, backends/krea2, judge/decision}.py`, `tests/test_latent_kinds.py`, `experiments/early-composition.json`, `results/krea2-latent-kinds/{analysis.json, components.turbo.json, monstera_labels.json, regions.jsonl, positions.block10-step2.npz}`, `results/krea2-early-composition/{analysis.json, blind_key.json, blind_labels.jsonl}`, `results/krea2-gap-check/{analysis.json, analysis_v2.primary.json, blind_key.json, blind_labels.jsonl, blind_labels_v2.jsonl}`, `results/krea2-second-gap-check/analysis.*.json`, `results/krea2-scene-repetition/{analysis.json, distances.npz, index.jsonl}`, `results/krea2-scene-settings/{analysis.json, blind_key.json, blind_labels.jsonl}`.
- **PR 3:** `docs/architecture/{hypothesis-matrix, krea2-conditioning}.md`, `docs/experiments/krea2-swaps.md` (lines 1–512), `docs/results/{krea2-swap-screen, krea2-category-screen, krea2-added-tokens, krea2-name-space, krea2-amplify, krea2-place, krea2-place-late, krea2-place-tokens, krea2-place-context, krea2-place-strength}.md`, `semantic_expansion/interventions/{components, attention, session, values, compile, namespace, amplify, geometry, rows, run, design, checks, score, probe}.py`, `tests/test_comfyui_parity.py`, `experiments/{latent-components, name-space, place-strength, place-minimum}.json`, `results/{krea2-name-space/encoder.turbo.json, krea2-amplify/spread.turbo.json, krea2-place/geometry.turbo.json, krea2-place/attention.place-strength.turbo.json}`.
- **PR 2:** `docs/results/{krea2-phrase-check, human-label-check, second-labeler}.md`.
- **PR 1:** `results/krea2-blind-64/{README.md, blind_labels.jsonl}`, diff of `docs/visual-labeling.md` vs PR 4.

### Literature Actually Read
- **All 8 supplied PDFs read in full (OCR + visual figures):** `2311.03658v2.pdf` (Park et al., ICML 2024), `2606.06813v1.pdf` (DAVE, ICML 2026), `2310.09247v1.pdf` (Hypernymy WordNet, 2023), `2603.28762v2.pdf` (Contextual Repulsion, June 2026), `2024.acl-long.524.pdf` (Diffusion Lens, ACL 2024), `2601.15441v1.pdf` (CASL, Jan 2026), `14_Interpreting_large_text_to_.pdf` (Shabalin et al., FLUX.1 Dictionary Learning), `2504.15473v2.pdf` (Tinaz et al., NeurIPS 2025).
- **Web sources browsed / verified:** `huggingface.co/F16/krea2-turbo-sda` (full model card), `arXiv:2606.27371v1` (partial HTML through Sec. 4.5), primary search snippets for `arXiv:2612.35009v1`, `arXiv:2610.37110v1`, `arXiv:2602.10216v2`, `arXiv:2604.09213v2`, `arXiv:2506.05108v1`, `arXiv:2502.01639v1`, `arXiv:2505.19313v1`, `arXiv:2610.29003v2`, `arXiv:2501.15420`, `arXiv:2606.23679v1`, `Qwen/Qwen3-VL-4B-Instruct/config.json`.

### Independently Executed Analyses & Tests (Python 3.12 Stdlib Only)
- `review/scripts/npz_reader.py` — pure-Python `.npy`/`.npz` parser.
- `review/scripts/audit_latent_kinds.py` — reproduced all 9×2×7 AUCs, exact Mann-Whitney p-values, PCA/collinearity, direction cosine matrices, Holm/BH/20,000-perm Westfall-Young max-stat, seed-22 sensitivity, `positions.block10-step2.npz` uncentered vs centered / border-sink / lower-vs-upper half audit, within-scene checks, and label confounding checks.
- `review/scripts/audit_other_experiments.py` — reproduced `gap-check` v1/v2 (`ti-plant` shift), evaluator FN sensitivity simulation, Clopper-Pearson/Wilson CIs, `second-gap-check`, `scene-settings` (`coconut-palm` zero impact), `scene-repetition` NPZ spreads, `early-composition` exact McNemar + `pineapple` leak + `control="weak"` bug, PR 3 geometry/spread/exact CIs, `shifted_sigmas`, and BF16 timestep shifts.
- `review/tests/test_counterexamples.py` — **5/5 tests PASS** (`python3 -m unittest discover -s review/tests -v`, 0.137 s): anisotropic intervention-vs-decoder inversion, `contrast()` algebraic identity & `bicycle` mirror, uncentered `top-k` static border-sink bias, `early_composition.py:130` short-circuit, and BF16 Turbo timestep shift.

### Inaccessible Artifacts & Remaining Uncertainty
- **No generated images** (`.png`/`.jpg`/`.webp`), **no model checkpoints/weights**, and **no raw `.pt` tensors** (e.g., `place.states.pt`) are present in any PR branch. Visual label accuracy, morphology, and hybrid judgments could **not** be independently inspected.
- **`positions.block12-step3.npz`** (and 7 other cell position maps) are not stored in the repo; border-sink analysis could only be executed on `b10.s2`.
- **Full text of `DiffuSteer`** (Wang, Ding et al., *Neurocomputing* 2026) was inaccessible.
- **Original repo `pytest` suite** was not run because `numpy`/`torch`/`pytest` are absent in the review VM (no packages installed per review constraints).
- **Local WSL2 / ComfyUI runtime:** Quantized FP8/GGUF encoder behavior, presence of `embed_tokens` in the user's Qwen3-VL safetensors file, and Turbo at 2048×2048 remain unverified.
- **Out-of-scope:** Executing Stage 0/1 GPU runs, implementing production adapters, or modifying existing PR branches.
