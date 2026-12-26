# Proposal: Isolating Semantic Selection, Perturbation, and Neutral Insertion (Plus Raw Parity)

**Status: frozen draft — NOT executed. Awaits explicit GPU approval.** Do not run until approved. Does not consume the 25 reserved categories.

## 1. Scientific Question

`krea2-phrase-fresh` achieved end-to-end *works* on both blind raters (`+6` A, `+5` B), **but** exploratory decomposition ([mechanism audit](../results/krea2-phrase-fresh-mechanism-audit.md)) showed:
- Only `1/8` (A) and `1/6` (B) primary-endpoint items were simultaneously `V`, `rec=="yes"`, novel against `plain`, and `place: yes→yes` (`Cape Coat`).
- `place` flipped `no→yes` on `7` pairs (A) / `6` pairs (B), including on `p0.pool3` (`Tuner`, divergent rendering) and `p5.pool1–2` (`U` bird names).
- Meanwhile, `krea2-phrase-fresh` tested **Turbo only**, whereas the target production workflow uses **both Krea 2 Raw and Turbo**.

This experiment separates three causes without mixing in candidate filtering (`greedy k=0` / `min_token_lp`), which stays a separate follow-on experiment (**Experiment B**).

## 2. Experiment A — Turbo Mechanism Isolation

### Arms (same 6–8 fresh open prompts, same diffusion seeds, `batch_size = 1`)

| Arm | Conditioning at marked `phrase` | Isolates |
|---|---|---|
| `plain` | `… phrase, …` (unchanged prompt) | Baseline collapse & baseline `place` rate |
| `neutral` | `… phrase, of its kind, …` (or length-matched name-free appositive, exact token count matched per prompt to `pool`'s median added tokens, e.g., 2–3 neutral tokens, zero identity words, zero punctuation changes) | Pure token-insertion / distance / double-comma perturbation effect on `place`, subject presence, and diversity |
| `pool` | Current unmodified `krea2-phrase-fresh` pool (`heat = 2.0`, `gate = 0.01`, `k = s % 8`, open phrase, iterative exclusion) | Full training-free reference (selection + perturbation + insertion) |

- **New data logged at zero extra GPU cost:**
  - `token_log_probs` per generated token (`min_token_lp`, `first_token_lp`, `sum_lp`, `mean_lp_per_token`) in `choices.json` — prepares Experiment B without running a second text pass.
  - `DualClock` (`monotonic_s`, `epoch_s`, `clock_gap_s`) in `timing.json` so periodic host freezes remain separated from code overhead.
  - Full `repeat.json` verification on all prompts (run before final budget margin, e.g. reserve `10 s`).
- **Prompt set:** 6 fresh open concepts from the unused non-reserved pool (different from `phrase-fresh`'s 6 prompts so `plain` failures are fresh), 4 protected conditions each, balanced mix of simple and relational `place` phrasing, registered fresh development seeds (check `semantic_expansion/contracts/seeds.json` before committing the runnable JSON plan).
- **Sample size:** `6 prompts × 3 arms × 3 diffusion seeds = 54 images` (all 54 generated and blind-rated together in one shuffled archive, using `phrase_scoring.score_v2` with exact `Fraction(2, 3)` rendering threshold and primary-endpoint decomposition!).
- **Optional low-cost diagnostic (if time permits, separate arm or follow-up):** `pool` shuffled-prompt control (assigns a pool candidate from *another* prompt? No — that violates category membership intentionally; instead keep `neutral` strictly category-preserving!).

### Decision rules (v2.0 scorer, two isolated blind raters, pre-key commit)

| Contrast | Interpretation |
|---|---|
| `pool` vs `neutral` (primary mechanistic test) | **Selection + semantic perturbation adds value beyond token insertion** if `pool` exceeds `neutral` in distinct valid kinds (both all-4-conditions AND conditions-ignored reported side by side) with no ≥3 loss of kept conditions. |
| `neutral` vs `plain` | Directly measures the **non-specific layout/insertion effect** (`place` flip rate, subject rescue, hybrid drop). If `neutral` reproduces `pool`'s `place` gain, the `place` rescue in `phrase-fresh` was positional perturbation, not semantic choice. |
| `pool` vs `plain` | Replicates `krea2-phrase-fresh` on a fresh prompt set. |

## 3. Raw Parity Check — Run *Before* Further Turbo-Only Optimization

**Recommendation: run a small Raw parity check immediately after (or ahead of) Experiment B, before spending time tuning Turbo-specific filters (`greedy k=0`, `min_token_lp`, or attenuation).**

Rationale:
- Krea 2 Raw (`steps = 52, guidance = 3.5, mu = None`) lacks Turbo distillation and post-training; its default collapse, `place` error rate, writing bleed, and response to appended names can differ materially from Turbo.
- On the earlier baseline host, Raw-native took `313.9 s/img` vs Turbo `24.6 s/img` (**`12.8×` ratio**). Scaled to the measured `5.72 s/img` Turbo speed on the RTX PRO 6000 Blackwell, Raw-native is estimated at **`~73 s/img`** (`~80 s/img` effective with `3.2 s / 35.3 s` host pauses — **unmeasured on Blackwell; run 1-image calibration first!**).
- Minimal decisive Raw parity design:
  - `6` prompts (reuse Experiment A's prompts so Turbo–Raw comparison uses identical texts, reported as separate model profiles per `research-contracts.md`!) × `2` arms (`plain`, `pool`) × `1` diffusion seed = **`12` images** (expand to `2` seeds = `24` images only if `12` images leave transmission ambiguous).
  - Reuse Experiment A's saved `choices.json` (same TE, same prompt, zero extra candidate-generation cost!).
  - Answers: (1) does Raw show the same prototype collapse on these open concepts, (2) does Raw transmit the appended choice at a comparable rate, and (3) does Raw share Turbo's `place` flip?

## 4. Separate Experiment B — Candidate Filtering & Greedy `k=0` (Do Not Bundle Into A)

Only after Experiment A + Raw parity clarify what actually drives gains:
- Text-only screen first (zero images, `~1–2 min` GPU): compare `heat=2.0` pool vs `greedy k=0` pool (with full exclusion-history diffs logged) vs `min_token_lp` diagnostics on 30–50 fresh open prompts, blind-labeled for `V/G/C/W/U` and synonym collapse.
- Never fit a filter cutoff to `krea2-phrase-fresh`'s 48 entries.

## 5. Realistic Timing Estimates (RTX PRO 6000 Blackwell, incl. Host Pauses)

Measured basis from `krea2-phrase-fresh`: `load = 23.2 s` (pre-hashed cached weights), cold `k=0 = 2.56 s`, warm candidate median `0.163 s` (`~1.4 s` per 8-entry pool), Turbo `wall_time_s = 5.72 s/img`, periodic host pause `~3.2 s` per `35.3 s` (**`+9.1%` real-time tax**).

| Run | Images | Load + pools | Diffusion (`wall`) | Host-pause tax (~9–10%) | Repeat check + margin | Recommended `limit_seconds` |
|---|---:|---:|---:|---:|---:|---:|
| **Exp A (Turbo isolation)** | 54 | `23 + 11 = 34 s` | `54 × 5.75 = 311 s` | `+34 s` | `+25 s` | **`420 s` (7.0 min)** |
| **Raw 1-img timing probe** | 1 | `23 s` | `~73 s` (est.) | `+10 s` | `+14 s` | **`150 s` (2.5 min)** |
| **Raw parity (12 img, 1 seed)** | 12 | `23 + 0 = 23 s` | `~876 s` (est.) | `+90 s` | `+60 s` | **`1080 s` (18 min)** *(revise after probe)* |
| **Exp B (text-only, 40 prompts × 2 modes)** | 0 | `23 + ~110 = 133 s` | `0 s` | `+13 s` | `+14 s` | **`180 s` (3.0 min)** |

Note: If `limit_seconds` uses `DualClock.elapsed_monotonic()`, also set a hard outer wall-clock supervisor timeout (`limit_seconds + 20%`) so external host pauses never cause silent overrun or prematurely kill the last image like `p5.pool3`.
