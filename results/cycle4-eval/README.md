# Cycle 4 — Per-Image Semantic Quality, Non-Square Transfer, and Stage-Aware Sizing

**Scope correction.** The membership results below describe the cached-score experiment with fixed exclusions. The node uses full-string scoring and rebuilds exclusions from accepted answers. See the [policy audit](../cycle5-eval/README.md) before applying these results to the node.

Target workflow: **Krea 2 Turbo only** (RTX PRO 6000 Blackwell 96 GB). No training, downloads, production checkout edits, merges, or reserved categories used.

Cumulative GPU expenditure: **`~807.4 s / 1,200 s`** Windows host wall-clock (`43 / 60` new Turbo images):

| Run | Description | Host s | Images |
| --- | --- | ---: | ---: |
| `stage1_attempt1` | Fast-fail (`first_lp` KeyError on `<unfinished>`, preserved in run dir) | ~51 | 0 |
| `stage1` | 10 fresh prompts (8 open, 2 restrictive) × 16 anchored seeds (`fam_t2` + `fam_t0`) + prefix-cache benchmark | 127.2 | 0 |
| `stage2` | All 15 differing `s=0..7` pairs (`raw_anc` vs `rej_cm0`, matched `1024²` Turbo 8 steps) | 255.4 | 30 |
| `stage3_nonsq` | Non-square `2496x1664` (`3:2`, `steps=12`, `max_stage_upscale=3.0`, `sB` + `sP`) | 362.1 | 13 |
| `pr35_member_check_smoke` | Live `ComfyQwen3VLBackend.member_score` parity & cache-isolation smoke test | 11.7 | 0 |
| **Total** | | **~807.4** | **43** |

---

## 1. Priority 1 — Per-Image Semantic Quality (`rej_cm0` vs alternatives)

### Offline CPU simulation (saved held-out pools, optimizing kinds per rendered image)
- On `every-token` held-out (`80` prompts, `K=8` images, `4.0 s` `1024²` render): `raw` `V=0.611, Kinds=3.71, Top1=0.445, Rare=0.498, U=0.158, enc=200 ms, K/10s=1.103` vs `rej_cm0` (`P(yes)>=P(no)`, 0 fitted thresholds) **`V=0.723 (+11.2 pts), Kinds=4.10 (+0.39), Top1=0.423, Rare=0.562 (+6.4 pts), U=0.075, enc=375 ms, K/10s=1.171 (+6.2%)`**. `bo4 hard` collapsed diversity (`Kinds=2.95, Rare=0.352, K/10s=0.739`).
- On Cycle-3 Stage A held-out (`14` complex prompts, `K=4`): `raw` `V=0.599, Kinds=2.37` vs `rej_cm0` `V=0.686, Kinds=2.63`.

### Stage 1 — Fresh 10-prompt encoder evaluation (244 unique names, 2 blind raters: `233/244 = 0.955` binary `V` agreement)

**OPEN prompts (`0..7`), Rater A (`K=1, 4, 8, 16`) & Rater B (`K=16`):**

| Policy | `K` | Rater | Valid | Kinds | EffK | Dup | Top1 | Rare | W | U | UNF | encMs | `K/10s(1k)` | `K/60s(2k)` |
| --- | ---: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_anc` | 1 | A | 0.625 | 0.62 | 0.62 | 0.000 | 1.000 | 0.025 | 0.250 | 0.125 | 0.00 | 197 | 1.489 | 2.799 |
| **`rej_cm0`** | 1 | A | **0.750** | **0.75** | **0.75** | 0.000 | 1.000 | 0.025 | 0.250 | **0.000** | 0.00 | 289 | **1.749** | **3.336** |
| `raw_anc` | 4 | A | 0.812 | 3.12 | 3.10 | 0.000 | 0.406 | 0.294 | 0.125 | 0.062 | 0.00 | 183 | 1.868 | 3.503 |
| **`rej_cm0`** | 4 | A | **0.844** | **3.25** | **3.23** | 0.031 | **0.396** | **0.294** | 0.125 | **0.031** | 0.00 | 251 | **1.911** | **3.624** |
| `raw_anc` | 8 | A | 0.750 | 5.62 | 5.53 | 0.047 | 0.259 | 0.597 | 0.109 | 0.125 | 0.02 | 189 | 1.679 | 3.151 |
| **`rej_cm0`** | 8 | A | **0.812** | **6.00** | **5.90** | 0.062 | 0.304 | **0.626** | 0.125 | **0.047** | **0.00** | 278 | **1.753** | **3.339** |
| `t0_fb` | 8 | A | 0.812 | 5.50 | 5.28 | 0.125 | 0.306 | 0.468 | 0.109 | 0.047 | 0.00 | 169 | 1.649 | 3.086 |
| `bo2_cm` | 8 | A | 0.812 | 5.50 | 5.30 | 0.094 | 0.357 | 0.436 | 0.109 | 0.047 | 0.00 | 457 | 1.543 | 3.020 |
| `raw_anc` | 16 | A | 0.773 | 8.75 | 7.89 | 0.203 | 0.276 | 1.000 | 0.094 | 0.109 | 0.02 | 181 | 1.308 | 2.452 |
| **`rej_cm0`** | 16 | A | **0.820** | **9.00** | **8.03** | 0.242 | 0.312 | 0.948 | 0.109 | **0.055** | **0.00** | 271 | **1.317** | **2.505** |
| `t0_fb_rej_cm0` | 16 | A | 0.859 | 8.12 | 7.28 | 0.375 | 0.324 | 0.629 | 0.109 | 0.023 | 0.00 | 262 | 1.192 | 2.263 |
| `raw_anc` | 16 | B | 0.758 | 8.50 | 7.60 | 0.203 | 0.356 | 1.000 | 0.102 | 0.102 | 0.02 | 181 | 1.271 | 2.382 |
| **`rej_cm0`** | 16 | B | **0.805** | **8.62** | **7.68** | 0.242 | **0.347** | 0.926 | 0.117 | **0.047** | **0.00** | 271 | 1.262 | **2.401** |

- `rej_cm0` (Rater B) at `K=1/4/8`: `Valid 0.625->0.750 / 0.750->0.812 / 0.734->0.812`, `Kinds 0.62->0.75 / 2.88->3.12 / 5.38->5.88`.
- **Restrictive prompts (`8..9`, `K=16`, Rater A / B):** `raw_anc` `V=0.281/0.250, Kinds=3.00/2.50, UNF=0.06` vs `rej_cm0` `V=0.312/0.281, Kinds=3.00/2.50, UNF=0.00`.
- **All 30/160 swaps (`18.8%`):** net validity **`+9/−2 (+7)` Rater A**, **`+8/−1 (+7)` Rater B**.
- **`chk_member` AUROC (`P(yes)>=P(no)`):** `0.846/0.847` open (`TPR=0.933/0.925, TNR=0.492/0.475`), `0.805/0.849` restrictive. Rejects `25/41` `U`, `16/38` `W`, `9/127` `V`.
- **Greedy continuation (`t0_fb`, `t0_fb_rej_cm0`) and always-2 ranking (`bo2_*`, `sig2_cm`) collapsed diversity** (`Dup 0.203 -> 0.375`, `Rare 1.000 -> 0.629`) and lost end-to-end `K/10s(1k)` at `K=8, 16`.
- **Prefix-cache BPE discrepancy in the experiment:** `chk_prefix_bench` (60 pairs) showed `48.46 ms` uncached vs `43.46 ms` trailing-space prefix-cached (`mean_abs_diff = 0.964`, 1 sign flip `'Garden ruler'`). Root cause verified with `qwen25_tokenizer`: ending the prefix at `"Proposed answer: "` prevented BPE merging the leading space into the first answer token (`Flameback`: 22 vs 20 tokens). PR #35 uses **exact full-string tokenization** (`diff = 0.0` verified on GPU).

### Stage 2 — Changed-pair Turbo `1024²` image evaluation (all 15 differing pairs in `s=0..7`, 30 images)
Steady-state render time: `3.83–4.01 s/image` (peak VRAM `32.5 GB`). Blind Pass 1 agreement: `cond_ok 30/30 = 1.000`, `valid_cat 25/30 = 0.833`; `30/30` stayed `"photo"`.

| Slice | Arm | Rater | `valid_cat` | `cond_ok` | `joint` | `qual` | Pass-2 `rec` |
| --- | --- | :-: | ---: | ---: | ---: | ---: | ---: |
| All 15 pairs | `raw_anc` | A | 10/15 | 13/15 | 9/15 | 3.67 | 2/15 |
| All 15 pairs | **`rej_cm0`** | A | **11/15** (`+3/−2`) | 13/15 | 9/15 (`+2/−2`) | **4.07 (+0.40)** | **8/15** |
| All 15 pairs | `raw_anc` | B | 9/15 | 13/15 | 8/15 | 3.93 | 3/15 |
| All 15 pairs | **`rej_cm0`** | B | **13/15** (`+4/−0`) | 13/15 | **11/15** (`+4/−1`) | **4.27 (+0.34)** | **8/15** |
| Open 10 pairs | `raw_anc` | A / B | 8/10 / 8/10 | 8/10 / 8/10 | 7/10 / 7/10 | 3.50 / 3.70 | **0/10 / 1/10** |
| Open 10 pairs | **`rej_cm0`** | A / B | 7/10 / 9/10 | 8/10 / 8/10 | 5/10 / 7/10 | **4.00 / 4.20 (+0.50)** | **7/10 / 7/10** |
| Rest 5 pairs | `raw_anc` | A / B | 2/5 / 1/5 | 5/5 / 5/5 | 2/5 / 1/5 | 4.00 / 4.40 | 2/5 / 2/5 |
| Rest 5 pairs | **`rej_cm0`** | A / B | **4/5 / 4/5** | 5/5 / 5/5 | **4/5 / 4/5** | 4.20 / 4.40 | 1/5 / 1/5 |

Comparison sheet: [c4_s2_compare_sheet.jpg](c4_s2_compare_sheet.jpg).

Key observations & limitations:
- Clear visual wins: `p0 s=5` (`Garden clamshell` malformed ribbed hybrid -> `Garden rake`), `p4 s=0` (`Peach lime` -> `Lemon`), `p5 s=3` (`Risk` printed on chess board -> `Checkers`), `p7 s=4/6` (generic/stone fallback -> distinct steel cantilever/truss bridges).
- Category recovery masked candidate-level `W`: on `p9 s=4/5`, `"Kumquat"` (`W` text) recovered to valid small clementines/mandarins (`V=T`), whereas `"Pink Grapefruit"`/`"Pomelo"` overrode the constraint into large grapefruits (`V=F`). On `p5`, cardboard games (`Catan`, `Candy Land`, `Pandemic`) passed `chk_member`, while `raw_anc`'s rejected names reverted to wooden checkers/chess (with mislabeled names). On `p8 s=5`, `chk_member` falsely passed `"Lute"` (`+6.5`).
- Therefore **`expand_member_check` ships on SLRD PR #35 (`17562e4`) as an opt-in `advanced: True` control (`default: False`)**, NOT a default change. Live FP8 smoke test matched Stage 1 uncached scores identically (`diff = 0.0` on all 4 checks; `p0 s=5` swapped `Garden clamshell -> Garden rake`, warm hit `True`).

---

## 2. Priority 2 — Repeated-marker warning beyond first anchored block

Fixed on SLRD PR #35 in **`451fe5b`** with targeted regression tests (`test_repeated_marker_beyond_first_block_and_cache_matrix`), verified on both PR #35 CI and disposable Patcher stack (`slrd-stack-test`).

---

## 3. Priority 3 — Real 27-workflow audit & stage-aware planner sizing

Corrected `results/cycle3-eval/README.md` with exact aspect-preserving aligned planners (`2048²`: `992² -> 1024²`; `2496x1664`: `1216x816 -> 1248x832`; `1664x2496`: `816x1216 -> 832x1248`; `4096²`: `992²` 3 stg -> `1024²` 2 stg).

Audit of all 27 Krea 2 workflows in `/home/toor/ComfyUI/user/default/workflows/` (18 unique `(target, pmp, max_stage_upscale, lock)` configs; real outputs are `14–30 MP`, `steps=12`, `pmp ∈ {1.3, 2.0, 3.0, 3.5, 4.0}`, `U ∈ {3, 4, 5}`):
- 2 already 1 stage; 9 need `>+50%` planner area to drop a stage.
- **6 of 16 multi-stage configs (38%) drop an entire refinement stage within `+20%` planner area** (est. `−12.7%` to `−16.9%` compute):
  - `ComfyUI_42311` (`3552x5328`, `pmp=2.0`, `U=3`, 3 stg) -> `1184x1776` (`+5.6%`, 2 stg, est. `−16.9%`).
  - `ComfyUI_41287` (`4352²`, `pmp=2.0`, `U=3`, 3 stg) -> `1456²` (`+6.9%`, 2 stg, est. `−16.4%`).
  - `ComfyUI_41128` / `ASAG3` (`3744x5616`, `pmp=2.0`, `U=3`, 3 stg) -> `1248x1872` (`+17.4%`, 2 stg, est. `−13.2%` to `−14.8%`).
  - `ReDiverse_FT_AB` (`4576²`, `pmp=2.0`, `U=3`, 3 stg) -> `1536²` (`+19.0%`, 2 stg, est. `−12.7%`).
  - `Krea2_HDR_25LoRAs` (`4096²`, `pmp=3.5`, `U=4`, `lock=0.6`, 2 non-uniform stages `{1:0.124, 2:0.457, 4:0.419}`) -> `2048²` (`+19.7%`, **1 uniform `{4:1.0}` stage**, est. `−16.8%`).
- These estimates use the aggregate growth limit. Rounding can violate individual stage limits. See the [aligned geometry audit](../cycle5-eval/README.md). Do **not** silently redefine decimal vs binary MP; propose optional `stage_aware_planner_sizing` in a **separate Scale-Locked PR** (keep out of PR #35).

---

## 4. Priority 4 — Non-square `2496x1664` (`3:2`, `steps=12`, `U=3.0`) transfer test

13 of 16 scheduled images completed cleanly inside the `380 s` host cap (`362.1 s`, peak VRAM `36.4 GB`). `pmp=1.30` -> `1408x928 -> 1872x1248 -> 2496x1664` (2 stages); `pmp=1.42` -> `1456x976 -> 2496x1664` (1 stage).

| ID | s | `grid>8` | `gt15` | `ex8(x,y)` | `lap` | `gHalf` | `pCorr` | `eCorr` |
| --- | ---: | ---: | ---: | :-: | ---: | ---: | ---: | ---: |
| `sB_d3301_coup_44` | 35.9 | 0.0690 | 0.0187 | (1.26,1.28) | 18.97 | 7.62 | 0.927 | 0.493 |
| `sB_d3301_indep_44` | 22.1 | **0.0106** | 0.0021 | (1.06,1.05) | 17.92 | 6.45 | 0.937 | 0.497 |
| `sB_d3301_066_33` | 18.7 | 0.0385 | 0.0111 | (1.07,1.17) | 22.33 | 7.13 | 0.923 | 0.482 |
| **`sB_d3301_142mp_1stg`** | **15.7** | 0.0223 | 0.0037 | (1.03,1.22) | 19.38 | 6.16 | **0.951** | **0.543** |
| `sB_d3302_coup_44` | 22.5 | 0.0342 | 0.0034 | (1.07,1.20) | 20.77 | 7.76 | 0.937 | 0.467 |
| `sB_d3302_indep_44` | 22.6 | **0.0069** | 0.0007 | (1.02,1.04) | 19.27 | 6.58 | 0.946 | 0.486 |
| `sB_d3302_066_33` | 18.9 | 0.0228 | 0.0007 | (1.05,1.07) | 22.03 | 7.26 | 0.935 | 0.484 |
| **`sB_d3302_142mp_1stg`** | **15.8** | 0.0143 | 0.0007 | (1.07,1.11) | 20.50 | 6.09 | **0.962** | **0.533** |
| `sP_d3301_coup_44` | 22.7 | 0.1631 | 0.0485 | (1.68,1.46) | 9.94 | 5.50 | 0.973 | 0.436 |
| `sP_d3301_indep_44` | 22.9 | **0.0151** | 0.0021 | (1.18,1.00) | 8.61 | 4.73 | 0.978 | 0.470 |
| `sP_d3301_066_33` | 19.0 | 0.0120 | 0.0007 | (1.19,1.02) | 10.32 | 5.19 | 0.969 | 0.426 |
| **`sP_d3301_142mp_1stg`** | **15.9** | 0.0210 | 0.0028 | (1.23,1.02) | 7.76 | 4.19 | **0.986** | **0.518** |
| `sP_d3302_coup_44` | 22.7 | 0.1897 | 0.0664 | (1.67,1.73) | 8.68 | 4.66 | 0.980 | 0.467 |

Crop sheets: [c4_s3_sB.jpg](c4_s3_sB.jpg), [c4_s3_sP.jpg](c4_s3_sP.jpg).

**Critical revision to Cycle-3 conclusion:**
- **Grid fix transfers to `3:2`:** `indep_44` cuts `grid>8` by **5×–10.8×** (`sP_d3301`: `0.1631 -> 0.0151`, `gt15`: `0.0485 -> 0.0021`) with crisp eyeglasses, hair, and mullions and zero face ghosting.
- **Ghosting IS observed at `lock=0.60, 4+4` on `sB` (`steps=12`, 2 stages):** both `coup_44` and `indep_44` show visible contour halos above the distant treeline/island and faint doubled diagonal cables (1:1 crops in `c4_s3_sB.jpg`). `066_33` reduced this sharply; **`142mp_1stg` (`1.42 MP`, 1 stage, `lock=0.60`) eliminated it completely while running 30% faster (`15.7–15.9 s` vs `22.6 s`)** with highest `pCorr`/`eCorr` (slightly softer micro-detail on `sP` hair/freckles: `gHalf 4.19` vs `4.73`).
- The one-stage configuration removed visible halos in these bridge crops. Planner dimensions and the refinement path changed together. This comparison cannot isolate a restart effect or establish halo removal at other resolutions.
