# Three-Arm Krea 2 Turbo Mechanism Isolation: named kinds add diversity, inserted text can repair placement

> **Read with the [review](../reviews/phrase-tests-review.md).** The counts and fixed verdicts below stand. Corrected there: p-values that treat images of one prompt as independent (over prompts, placement p = 0.25), "13/18 identical" (10 of 15 and 9 of 14 with a valid kind), the claim that the neutral texts hold no cues of view, and the claim that the encoder's *selection* was isolated. The test isolates *naming a kind*.

**Result: the two effects separate cleanly across 18 complete matched triplets (`54/54` images, zero missing observations).**

1. **Semantic selection (`pool` vs `neutral`) drives all identity diversity and cuts hybrids in half.** Distinct valid visual kinds ignoring conditions rise from **6 (A) / 7 (B)** (`neutral`) and **8 (A, B)** (`plain`) to **14 (A, B)** (`pool`, **`+8` A / `+7` B vs `neutral`**, `5/6` prompts up, `0` down). On the joint primary endpoint (all 4 protected conditions kept), `pool` beats `neutral` by **`+6` (`works`: 3/3/0 prompts, `lost = +2`)** for Rater A and **`+5` (`partly`: 2/4/0 prompts, `lost = +1`)** for Rater B (`mechanism_classification`: `semantic_selection_adds_beyond_neutral` A, `mixed_or_inconclusive_between_pool_and_neutral` B; single-image `valid` disagreement on `p5.pool2` `"Bottle washer"` drives the 3-vs-2 prompt split).
2. **Non-specific neutral insertion (`neutral` vs `plain`) drives all placement rescue and zero identity diversity.** `place` kept jumps from **`7/18` (`plain`) to `15/18` (`neutral`, `+8/-0` discordant flips, exact one-sided McNemar `p = 0.0039`, both raters)** and lifts `images_all4_kept` from `4/18` to `11/18` (`lost = -7`). Yet `neutral` repeats the exact `plain` visual kind in **`13/18` triplets** (collapsing `p3` from 3 decorations to 3 miniature Christmas trees, reducing `any` kinds from `8` to `6` A / `7` B) and leaves hybrids untouched (`3→3` A, `4→4` B).
3. **End-to-end replication (`pool` vs `plain`): *works* on both blind raters.** Distinct valid kinds with all 4 conditions kept rise from **`1` to `9` (`+8`, `4/2/0` prompts, `lost = -5` A / `-6` B)**. Selection passes (**`14/18` A, `13/18` B**, threshold `12/18`), rendering passes (**`13/13 = 100.0%` A, `11/12 = 91.7%` B**, exact `Fraction(2, 3)` rule), and **`8/9` A / `9/9` B** primary wins are direct **`V + transmitted`**.

One Krea 2 Turbo run (`krea2-phrase-isolation.turbo`, exact commit `1071fdcd407479ba83d13f05d3b4ff1d0a21c3c8`, `code_dirty: false`, contract `2.9`, seeds `2120`–`2122`, peak VRAM `41.85 GB`, `layout apart = 0.0`, `stored rows = 51`, **`repeat.json`: `6/6` prompts `True`**). Total GPU run time: `395.6 s` WSL wall (`395.5 s` Windows host wall); cumulative GPU wall-clock across all Turn-3 attempts: **`421.0 s` of `600 s`** (`25.4 s` failed pre-fix `gitdir` load + `395.6 s` completed run; Attempt 1 exited during `argparse` before importing `torch`, `0 s` GPU). **Krea 2 Turbo only** (no Raw GPU work; no training, no downloads, no reserved categories read). Protocol: [krea2-phrase-isolation.md](../experiments/krea2-phrase-isolation.md). Evidence class: **Empirical result** (development feasibility sample: 6 prompts, 3 diffusion seeds).

![Plain vs variable neutral insertion vs pool of eight across six fresh open concepts](../../results/krea2-phrase-isolation/sheet.jpg)

## 1. Main Comparison and Frozen Verdicts (Scorer v3.0)

All blind labels were validated, hashed, and pushed to PR #5 before opening `key.json` (`1ee15dd`: Pass 1 and position-blind candidate labels; `28382ed`: Pass 2; `key.sha256: 24e475592ab0579ee83fbd565f2574e70de6892d4b03050c5f6fe40b96cf6e86`). Pre-key inter-rater agreement: candidate letters **`40/43` (93.0%)**, Pass-1 `valid` **`51/54` (94.4%)**, Pass-1 conditions **`215/216` (99.5%)**, Pass-2 `recognizable` **`375/387` (96.9%)**.

| Metric (Rater A / Rater B, 18 complete triplets) | `plain` | `neutral` | `pool` |
|---|---:|---:|---:|
| **Distinct valid kinds, all 4 conditions (`all4`)** | 1 / 1 | 3 / 4 | **9 / 9** |
| **Distinct valid kinds, cond. ignored (`any`)** | 8 / 8 | 6 / 7 | **14 / 14** |
| Images keeping all 4 conditions (`kept4`) | 4 / 4 | **11 / 11** | 9 / 10 |
| `place` kept (of 18) | 7 / 7 | **15 / 15** | 12 / 13 |
| `count` kept (of 18; `p4` failed `9/9` across all arms) | 14 / 14 | 14 / 14 | 15 / 15 |
| `attribute` kept (of 18) | 18 / 18 | 18 / 18 | 18 / 18 |
| `other subject` kept (of 18; `p0` mirror rescue) | 16 / 16 | 18 / 18 | 18 / 18 |
| Subject lost (`in_category == "no"`) | 0 / 0 | 0 / 0 | 1 / 1 (`p4.pool2` clock) |
| Hybrid / Invented main subject | 3 / 4 | 3 / 4 | **1 / 2** |
| Morphology correct | 10 / 11 | 12 / 12 | **15 / 12** |
| Quality good | 9 / 17 | 12 / 17 | 13 / 17 |
| Images with any text/writing | 10 / 8 | 10 / 8 | 9 / 8 |
| Selection (all 18 scheduled choices) | — | — | **14/18 / 13/18 (`passed` / `passed`)** |
| Rendering (novel valid, exact `Fraction(2, 3)`) | — | — | **13/13 / 11/12 (`passed` / `passed`)** |

| Contrast (`A − B`, Rater A / Rater B) | `Δ all4` `[p0..p5]` | Up/Same/Dn (`all4`) | `Δ any` `[p0..p5]` | `lost` | `place` flips (`no→yes / yes→no`, McNemar `p`) | Frozen verdict (`all4`) |
|---|---:|---|---:|---:|---|---|
| **`pool − neutral`** | **+6** `[2,0,3,0,0,1]` / **+5** `[2,0,3,0,0,0]` | 3/3/0 / 2/4/0 | **+8** `[1,1,3,2,0,1]` / **+7** `[1,1,3,1,0,1]` | +2 / +1 | `0/3` (`0.125`) / `0/2` (`0.250`) | **`works` / `partly`** |
| **`neutral − plain`** | **+2** `[0,0,0,1,0,1]` / **+3** `[0,0,0,2,0,1]` | 2/4/0 / 2/4/0 | **−2** `[0,0,0,−2,0,0]` / **−1** `[0,0,0,−1,0,0]` | −7 / −7 | **`8/0` (`0.0039`) / `8/0` (`0.0039`)** | **`partly` / `partly`** |
| **`pool − plain`** | **+8** `[2,0,3,1,0,2]` / **+8** `[2,0,3,2,0,1]` | 4/2/0 / 4/2/0 | **+6** `[1,1,3,0,0,1]` / **+6** `[1,1,3,0,0,1]` | −5 / −6 | `5/0` (`0.0313`) / `6/0` (`0.0156`) | **`works` / `works`** |

Cross-rater 4-cell matrix (`Img A/B × Cand A/B`): `pool_vs_plain = works (+8)` in all 4 cells; `neutral_vs_plain = partly (+2/+3)` in all 4 cells; `pool_vs_neutral = works (+6)` with Image Rater A and `partly (+5)` with Image Rater B; `selection = passed` (`13–14/18`) and `rendering = passed` (`11/12` to `13/13`, `91.7%–100.0%`) in all 4 cells. Note on locked labels (unchanged from `28382ed`): three `valid: false` `p2` hybrid rows contain string `"null"` instead of JSON `null` (`img027`, `img053` A; `img040` B), with zero effect on scoring because `valid_visual_kind` rejects `valid == false`.

## 2. Mechanism Decomposition (Exploratory)

- **Primary-endpoint decomposition:** Unlike `krea2-phrase-fresh` (where `4/8` A and `4/6` B primary wins were `V + transmitted` and only `1` each had `place yes→yes`), **`8/9` (A) and `9/9` (B) `pool` primary wins here are direct `V + transmitted`** (the lone exception is A's `p5.pool2`, `"Bottle washer"`, `nonV(W)+valid_img_recovery`, rated `valid=false` by B).
- **Neutral control verification:** **`18/18` exact token-count matches** (`actual_added_delta_pool_minus_neutral = 0` on all 18 triplets), zero specificity/diversity/composition cues in `NEUTRAL_BANK`.
- **Two separable effects (reassessment of the causal model):**
  1. **Clause insertion → spatial layout rescue (`neutral − plain`):** Adding `", <neutral>, "` after the marked phrase flipped `place` on `p0` (`1/3 → 3/3`), `p3` (`0/3 → 3/3`), and `p5` (`0/3 → 3/3`) — **8 of 11 plain failures, 0 regressions** — and also rescued `p0`'s missing bathroom mirror (`other subject: 1/3 → 3/3`). `p1` (`ship left of buoy`) stayed `0/9` across all arms (pier/dockworker framing lock).
  2. **Semantic selection → identity diversity & hybrid breaking (`pool − neutral`):** `neutral` kept `plain`'s exact visual kind in **`13/18`** triplets (and collapsed `p3` from 3 kinds to 3 identical miniature Christmas trees). `pool` kept `plain`'s kind in only `2/18` A / `3/18` B triplets, cured `p2`'s `3/3` chimeric striped fox-kitten beast (`baby goat`, `Baby fox`, `Baby rabbit`), and cut hybrids from `3→1` A / `4→2` B.
- **Residual caveat on `neutral`:** `neutral` outperformed `pool` slightly on `place` (`15/18` vs `12–13/18`, `p = 0.125` A / `0.25` B, inconclusive). Mild deictic/presence wording (`"in view"`, `"as seen"`, `"shown"`) cannot be separated from pure comma-clause perturbation without an even flatter control; however, non-deictic `pool` candidate names also drove `+5/-0` A (`p=0.031`) / `+6/-0` B (`p=0.016`) `place` flips here and `+7/-1` (`p=0.035`) in `krea2-phrase-fresh`.
- **Notable prompt-text / unexpected renders:** `p5.pool2` (`Bottle washer`, `W`) drew a white kiosk literally labeled `"Bottle washer"`; `p5.pool1` (`Coin-operated laundry chute`, `U`) drew `"Coin-operated"` on a kiosk header; `p5.pool3` (`Vending machine`) misspelled `"Vedding machine"`; `p4.pool1` (`Old-fashioned tin soldier`) rendered a wooden nutcracker soldier (`rec=yes` A / `partly` B); `p4.pool2` (`Old-fashioned brass alarm clock`, `W`) rendered faithfully (`in_category="no"`).

## 3. Selection Quality, Exclusion Failures, and `token_log_probs`

- **Pool validity (`n = 48`):** `34/48` (`70.8%`) A, `32/48` (`66.7%`) B; distinct valid kinds per prompt `[6, 4, 7, 5, 5, 3]` A and `[6, 4, 7, 4, 4, 3]` B. Position halves `0..3` vs `4..7`: `18 vs 16` A, `17 vs 15` B (`no clear degradation`).
- **Soft-exclusion failures (new critical finding):**
  - **`4/48` (8.3%) normalized duplicates:** `p1` (`a cargo or working ship`) emitted **`'Bulk carrier'`** four times (`k=1, 3, 6, 7`) despite `'Bulk carrier'` appearing verbatim in `excluded` every time (`k=6` and `k=7` had identical `lp=-0.614, top1=0.543` because `excluded` deduplicates the string, freezing the prompt!). `p5` repeated `'Coin-operated laundry chute'` (`k=7`) after `'Coin operated laundry chute'` (`k=5`). One `k=6` duplicate (`Bulk carrier`) reached rendering (`p1.pool3`), costing `p1` one distinct vessel kind.
  - **`1/48` `<unfinished>`:** `p2 k=5` ran past `answer_tokens = 8` with raw decoded text **`'Baby badger (but you said not to'`** — Qwen3-VL-4B literally started acknowledging the exclusion clause!
- **Per-token log-probability filtering audit (`n = 47` finished entries with `content_token_log_probs`):**

| Feature | `isolation` AUROC `V vs non-V` (A / B) | `isolation` AUROC `V vs U` (A / B) | Combined `fresh + isolation` (`n = 95`, A / B) |
|---|---:|---:|---:|
| `min_token_lp` (`mlp`) | **0.771 / 0.779** | 0.725 / 0.727 | *(not saved in `phrase-fresh`)* |
| Summed `lp` | 0.756 / **0.819** | 0.716 / 0.805 | **0.673 / 0.744** |
| Mean `lp / tok_n` (`avg`) | 0.654 / 0.710 | 0.618 / 0.695 | 0.627 / 0.681 |
| `first_token_lp` (`flp`) | 0.518 / 0.573 | 0.289 / 0.391 | — |
| `top1` (`strongest first token`) | 0.620 / 0.646 | 0.402 / 0.441 | — |

- **`flp` and `top1` fail below chance on `V vs U`:** Late-exclusion entries lock onto a shared prefix (`"Hair"`, `"Coin-operated"`, `"Baby"`) with `top1 >= 0.98` while emitting garbled continuations (`Hair irony`: `flp=-0.013, mlp=-4.092`; `Hair spacing comb`: `flp=-0.018, mlp=-5.754`; `Coin operated laundry chute`: `flp=-0.267, mlp=-3.410`).
- **Still no clean single threshold:** `Coin return machine` (`U`, `lp=-1.070, mlp=-0.619`) outscores valid `Holiday Light Garland` (`lp=-10.867, mlp=-5.077`) and `Hot air brush` (`lp=-4.407, mlp=-4.372`). **Hard duplicate/unfinished rejection is better justified than a tuned log-probability cutoff.**

## 4. Performance and Resolution of the WSL Periodic Timing Discrepancy

Simultaneous **Windows host polling** (`win_host.txt`, outside WSL), **WSL polling** (`host.txt`, `0.5 s` interval), and **NVIDIA CUDA Events** (`phases.json`) resolve the `phrase-fresh` `19.26 s` gap:

| Clock source | Jumps (`>1.0 s` over `0.5 s` poll) | Total run time | 54-image loop span | Difference vs GPU CUDA Events |
|---|---:|---:|---:|---:|
| Windows host `Stopwatch` | **0** | **`395.183 s`** | — | baseline |
| Windows host `UtcNow` | **0** | **`395.188 s`** | — | baseline |
| WSL `CLOCK_REALTIME` (`time.time()`) | `10` steps every `~33.2 s` (`+0.55..+1.17 s`) | `395.466 s` | **`343.765 s`** | `+0.131 s` (0.04%) |
| **GPU CUDA Events (`denoise + decode_save`)** | — | — | **`343.634 s`** | `0.000 s` |
| WSL `CLOCK_MONOTONIC` (`time.monotonic()`) | `0` jumps (drifts slow!) | `384.132 s` (`−11.33 s`) | **`334.063 s`** | **`−9.571 s` (`−2.87%`)** |

- **Verified cause:** The Windows host **never paused** (`0` jumps). The GPU **never stalled** (`denoise_ms` on `CLOCK_REALTIME`-jump images averages `6141.8 ms` vs `6163.9 ms` on normal images; `records.append` totaled `0.016 s`, `0.26 ms` median). Even on *normal* images without a jump, `gpu_s / wall_time_s` averages **`1.0287` (`1.022–1.050`)**: **WSL2's `CLOCK_MONOTONIC` ticks `2.87%` slower than hardware GPU and Windows wall time**, and Hyper-V time synchronization steps `CLOCK_REALTIME` forward every `~33 s` to catch up. (This also explains why `phrase_images.py` looked gap-free: both its timers used the same slow `CLOCK_MONOTONIC`.)
- **Operational rule:** Never guard WSL2 GPU wall-clock budgets with `time.monotonic()` alone; use `CLOCK_REALTIME` (`time.time()`) or an external Windows `Stopwatch`.
- **Candidate pool latency:** `48` entries in **`8.55 s`** (`0.662 s` first entry, `0.095–0.279 s` thereafter, **`0.168 s` median**, `~1.34 s` per 8-entry pool). Model load: `27.7 s` mono (`30.5 s` epoch). Peak VRAM: `41.85 GB`. `repeat.json`: **`6/6` prompts `True`**.

## 5. Implications, Limits, and Next Action

- **Combined empirical picture (`krea2-phrase-fresh` + `krea2-phrase-isolation`, 12 fresh concepts, 89 images, 96 candidates):** `pool` passed `works` against `plain` on both blind raters in *both* experiments (`+6/+5` and `+8/+8`), achieved **`21/23` (91.3%)** novel valid transmission for both raters combined, eliminated severe prototype hybrids (`p5` bird, `p2` baby animal), and added only `~1.34 s` per 8-entry pool with `6/6` repeatability.
- **Limits:** Six prompts per experiment remain a feasibility sample; two prompts here (`p4` basket count `0/9`, `p1` buoy left/right `0/9`) saturated `all4` identically across all arms; raters are isolated vision-language agents rather than humans; neutral deictic words cannot distinguish pure punctuation pauses from weak visibility cues.
- **Track decision:** Evidence supports proceeding from paper architecture to the isolated, implementation-ready ComfyUI integration reference in `semantic_expansion/comfyui_ref/` (targeting **Krea 2 Turbo** inside `Krea2SemanticTextEncode`, tested on CPU in `tests/test_comfyui_ref.py`, zero changes to production ComfyUI). The vocabulary-independent latent-selection research objective stays strictly separate.
- **Single highest-value next action (not run; awaits GPU approval):** Wire `semantic_expansion/comfyui_ref/` into a reviewable overlay/PR branch of `scale-locked-residual-diffusion` (keeping production untouched until reviewed), and run one focused Krea 2 Turbo parity + `reject_duplicates=True` validation (optional companion check: compare `pool_mode="independent_blocks"` and whether a punctuation-only neutral control matches deictic `neutral` on `place`).
