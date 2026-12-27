# Cycle 5 — Production Membership Audit, Blind Image Evaluation, and 4096² Validation

Target workflow: **Krea 2 Turbo only** (RTX PRO 6000 Blackwell 96 GB). No training, downloads, merges, production checkout edits, or reserved categories used.

Cumulative Cycle-5 GPU expenditure: **`1,733.6 s / 1,800 s`** Windows host wall-clock (`96.3%`), **`46 / 48`** new Turbo images:

| Run | Description | Host s | New images | Ledger |
| --- | --- | ---: | ---: | --- |
| `p1_encoder` | Recompute 244 Cycle-4 scores + matched `A/B/C/D` encoder pools (`p0..p19`, 22 marker pools, 458 unique names) + determinism | 608.3 | 0 | [p1_encoder/ledger.jsonl](p1_encoder/ledger.jsonl) |
| `p3_4096_probe` | `4096²` `sB` (`d5501`, `steps=12`, `pmp=3.5`, `U=4`, `lock=0.60`, `euler`): `A_coup`, `B_indep`, `C_sa2048` | 374.7 | 3 | [p3_4096/ledger_probe.jsonl](p3_4096/ledger_probe.jsonl) |
| `p1_images` | All 32 actual production `A != C` pairs on `p0..p9, s=0..7` (40 new `1024²` + 24 reused Cycle-4 = 64 blind images) | 301.6 | 40 | [p1_images/ledger.jsonl](p1_images/ledger.jsonl) |
| `p3_4096_sP` | `sB` `C_sa2048_lock075` (`lock=0.75`, 5 final steps) + `sP` `C_sa2048` and `B_indep` (`lock=0.60`); stopped before `sP A_coup` at 470 s cap | 449.0 | 3 | [p3_4096/ledger_sP.jsonl](p3_4096/ledger_sP.jsonl) |
| **Total** | | **1,733.6** | **46** | |

---

## 1. Cycle-4 Discrepancy Audit (Both Confirmed)

Run `python results/cycle5-eval/audit_cycle4.py` for the offline replay of Cycle 4's ledger. Live recomputation on Krea 2's Qwen3-VL-4B encoder confirmed both mismatches and showed larger impact than initial inspection:

- **Finding A — copied `cm` field:** Of 244 unique `(pid, text)` pairs in Cycle-4 `stage1_raw.jsonl`, only **60** had dual uncached + cached checks (`dual_max_diff = 0.0000` on recomputation); **184** copied `cm_cached` into `cm`. Recomputing all 244 with exact full-string tokenization found **10 sign flips** ([c4_recomputed_exact_scores.json](p1_encoder/c4_recomputed_exact_scores.json)):
  `p0 'Garden ruler'` (`-2.7493 → +1.0005`, dual), `p2 'Concert drum'` (`-1.7497 → +1.7502`), `p5 'Chess'` (`+3.0001 → -2.25`), `p5 'Pandemic'` (`+4.0 → -1.25`), `p6 'Soy Sauce'` (`-1.2495 → +5.2502`), `p7 'Arch bridge with wrought iron supports'` (`-0.9997 → +0.7502`), `p7 'Cantilever bridge'` (`+3.2501 → -0.9998`), `p7 'Wooden桁桥'` (`+0.7504 → -0.2496`), `p8 'Guaranteed Violin'` (`-5.0 → +2.5`), `p9 'Citron'` (`+2.75 → -0.25`).
- **Finding B — exclusion history divergence:** Cycle 4 built `pool0` unchecked, while PR #35 builds pools sequentially using accepted entries in later exclusions. Pairwise token-ID divergence across [p1_comparison.jsonl](p1_encoder/p1_comparison.jsonl):

| Slice | Draws | `A != B` | `A != C` | `B != C` | `C != D` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `p0..p9` (original) | 160 | 31 (19.4%) | **63 (39.4%)** | **45 (28.1%)** | 18 (11.2%) |
| `p10..p19` (fresh) | 192 | 77 (40.1%) | **103 (53.6%)** | **73 (38.0%)** | 20 (10.4%) |
| **All `p0..p19`** | **352** | **108 (30.7%)** | **166 (47.2%)** | **118 (33.5%)** | **38 (10.8%)** |

On `p0..p9, s=0..7` (80 draws), **32** pairs actually differed between `A` and `C` (not 15), and **48** pairs had identical token IDs.

---

## 2. Production `expand_member_check` Encoder Evaluation (22 Pools, 458 Names)

Four arms matched per prompt and seed: **A** (`expand_member_check=False`), **B** (Cycle-4 `exp_exact`: full-string score, unchecked `pool0` exclusions), **C** (actual PR #35 production: full-string score, sequential checked exclusions, keep-best on exhaustion), **D** (`prod_drop_neg`: drop all-negative exhaustion to `<unfinished>`).

Two independent position-blind raters labeled all 458 unique names ([labels_a.json](p1_encoder/labels_a.json), [labels_b.json](p1_encoder/labels_b.json)): binary `V` agreement **`423/458 (0.924)`**.

**ALL 22 pools (`p0..p19`: 14 open + 4 restrictive + 4 multi-marker):**

| Arm | `K` | Rater | Valid | Kinds | EffK | Dup | Top1 | Rare | W | U | G | UNF | att | encMs | `K/10s(1k)` | `K/60s(2k)` |
| --- | ---: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 8 | A | 0.580 | 4.45 | 4.41 | 0.057 | 0.335 | 0.574 | 0.159 | 0.170 | 0.040 | 0.045 | 1.00 | 222 | 1.319 | 2.489 |
| B | 8 | A | 0.670 | 4.91 | 4.83 | 0.068 | 0.311 | 0.601 | 0.153 | 0.097 | 0.062 | 0.000 | 1.48 | 396 | 1.396 | 2.708 |
| **C** | 8 | A | 0.659 | **5.05** | **4.99** | **0.023** | 0.310 | 0.513 | 0.170 | 0.097 | 0.062 | 0.000 | 1.47 | 391 | **1.436** | **2.784** |
| D | 8 | A | 0.653 | 5.00 | 4.95 | 0.057 | 0.312 | 0.538 | 0.153 | 0.085 | 0.062 | 0.034 | 1.49 | 393 | 1.423 | 2.759 |
| A | 8 | B | 0.597 | 4.59 | 4.55 | 0.057 | 0.335 | 0.574 | 0.159 | 0.170 | 0.023 | 0.045 | 1.00 | 222 | 1.359 | 2.565 |
| B | 8 | B | 0.699 | 5.14 | 5.06 | 0.068 | 0.296 | 0.599 | 0.153 | 0.091 | 0.040 | 0.000 | 1.48 | 396 | 1.461 | 2.833 |
| **C** | 8 | B | 0.688 | **5.27** | **5.22** | **0.023** | **0.269** | 0.500 | 0.170 | 0.097 | 0.034 | 0.000 | 1.47 | 391 | **1.501** | **2.910** |
| A | 16 | A | 0.582 | 6.91 | 6.39 | 0.193 | 0.329 | 1.000 | 0.159 | 0.156 | 0.054 | 0.037 | 1.00 | 217 | 1.024 | 1.931 |
| B | 16 | A | 0.670 | 7.55 | 6.84 | 0.224 | 0.315 | 0.913 | 0.145 | 0.091 | 0.080 | 0.000 | 1.51 | 411 | 1.069 | 2.079 |
| **C** | 16 | A | 0.668 | **7.86** | **7.33** | **0.182** | **0.285** | 0.748 | 0.145 | 0.082 | 0.094 | 0.000 | 1.54 | 411 | **1.114** | **2.166** |
| D | 16 | A | 0.670 | 7.82 | 7.28 | 0.227 | 0.318 | 0.773 | 0.122 | 0.077 | 0.071 | 0.051 | 1.56 | 409 | 1.108 | 2.154 |
| A | 16 | B | 0.599 | 7.00 | 6.46 | 0.193 | 0.342 | 1.000 | 0.159 | 0.159 | 0.034 | 0.037 | 1.00 | 217 | 1.037 | 1.956 |
| B | 16 | B | 0.702 | 7.82 | 7.07 | 0.224 | 0.313 | 0.867 | 0.142 | 0.091 | 0.048 | 0.000 | 1.51 | 411 | 1.108 | 2.154 |
| **C** | 16 | B | 0.702 | **8.14** | **7.57** | **0.182** | **0.256** | 0.762 | 0.145 | 0.085 | 0.054 | 0.000 | 1.54 | 411 | **1.153** | **2.242** |

**Subgroup breakdown (`K=16`, Rater A):**

| Slice | Pools | A Valid / Kinds | B Valid / Kinds | C Valid / Kinds | C−A Kinds |
| --- | ---: | --- | --- | --- | ---: |
| Original open (`p0..p7`) | 8 | 0.773 / 8.75 | 0.836 / 9.12 | 0.820 / **9.75** | +1.00 |
| Original restrictive (`p8..p9`) | 2 | 0.250 / 2.50 | 0.344 / 3.00 | 0.312 / 2.50 | 0.00 |
| Fresh open (`p10..p15`) | 6 | 0.719 / 9.00 | 0.802 / 9.33 | 0.802 / **9.33** | +0.33 |
| Fresh restrictive (`p16..p17`) | 2 | 0.500 / 5.00 | 0.625 / **6.50** | 0.625 / 5.50 | +0.50 |
| Fresh multi-marker (`p18..p19`) | 4 | 0.203 / 3.25 | 0.328 / 4.50 | 0.359 / **5.75** | **+2.50** |
| All open + multi | 18 | 0.628 / 7.61 | 0.712 / 8.17 | 0.712 / **8.72** | +1.11 |
| All restrictive | 4 | 0.375 / 3.75 | 0.484 / **4.75** | 0.469 / 4.00 | +0.25 |

- **Why C beat B on text diversity:** Keeping the accepted replacement in sequential exclusions prevents later slots from regenerating it (`Dup` dropped `0.224 → 0.182` at `K=16`; `0.068 → 0.023` at `K=8`). Note `Rare` (share of `A`'s singleton valid kinds recovered) dropped (`1.000 → 0.748`) because replacing a slot changes later exclusions, trading some specific singletons for more total distinct valid kinds (`Top1` also decreased `0.329 → 0.285`).
- **Arm D rejected:** Dropping negative-scoring exhaustions to `<unfinished>` traded `W` (`0.145 → 0.122`) for `UNF` (`0.000 → 0.051`) with slightly lower `Kinds` and higher `Dup`. Production keeps `C`'s keep-best + exhaustion warning.
- **Per-pool `K=16` Rater A (`C − A`):** 13 improved, 6 tied, 3 regressed (`3_0`: 8→6, `10_0`: 10→9, `14_0`: 12→10).
- **Measured latency & determinism:** Cold average across 22 pools: `A = 217 ms`, `C = 411 ms` (**`+194 ms`**, 1.54 attempts — ~2× Cycle 4's cached estimate). Example full cold 16-seed pool wall times: `p0` (1 marker) `A=3.84 s / C=4.69 s`; `p18` (2 markers) `A=10.55 s / C=23.56 s`. Warm cache: `p0` `0.58 ms A / 0.62 ms C`; `p18` `0.78 ms A / 0.86 ms C`. Determinism (`p0` & `p18`): `fwd_eq_rev=True`, `fwd_eq_rnd=True`, `evict_eq_fwd=True`.

---

## 3. Blind Image Evaluation — All 32 Actual Production `A != C` Pairs (`p0..p9, s=0..7`)

64 shuffled blind images (40 new `1024²` Turbo + 24 reused Cycle-4 images matching exact conditioning IDs and diffusion seeds; [blind_key.json](p1_images/blind_key.json), [pass1_labels_a.json](p1_images/pass1_labels_a.json), [pass1_labels_b.json](p1_images/pass1_labels_b.json)). Visual sheet: [c5_p1_compare_sheet.jpg](p1_images/c5_p1_compare_sheet.jpg).

Inter-rater agreement: `valid_cat = 61/64 (0.953)`, `cond_ok = 63/64 (0.984)`. All 64 images were rated photographic (`photo=32/32` both arms, both raters).

| Slice | Pairs | Rater | `A` `valid_cat` / `cond_ok` / `joint` / `qual` | `C` `valid_cat` / `cond_ok` / `joint` / `qual` | `Δ(C−A)` `valid_cat` / `joint` |
| --- | ---: | :-: | --- | --- | --- |
| All differing | 32 | A | 22 / 19 / 11 / 4.19 | 23 / 18 / 11 / 4.25 | +3/−2 / +2/−2 |
| Open (`p0..p7`) | 23 | A | 17 / 10 / 6 / 4.00 | 17 / 9 / 5 / 4.04 | +1/−1 / +0/−1 |
| Restrictive (`p8..p9`) | 9 | A | 5 / 9 / 5 / 4.67 | 6 / 9 / 6 / 4.78 | +2/−1 / +2/−1 |
| All differing | 32 | B | 22 / 19 / 11 / 4.16 | 24 / 19 / 12 / 4.41 | +5/−3 / +4/−3 |
| Open (`p0..p7`) | 23 | B | 18 / 10 / 7 / 3.96 | 18 / 10 / 6 / 4.17 | +2/−2 / +1/−2 |
| Restrictive (`p8..p9`) | 9 | B | 4 / 9 / 4 / 4.67 | 6 / 9 / 6 / 5.00 | +3/−1 / +3/−1 |

- **Distinct valid kinds in the 32-pair differing slice:** `valid_cat` distinct kinds rose `16 → 19 (+3)` (Rater A) and `16 → 20 (+4)` (Rater B), driven mainly by `p4` (`V: 5→8` / `4→8`) and `p0` (`V: 2→3`). Distinct `joint` (`valid_cat ∧ cond_ok`) kinds fell slightly `8 → 7 (-1)` (Rater A) and `9 → 8 (-1)` (Rater B), because all 16 `p4` images failed the 2-napkin count condition and `p7s4` (`Corrugated iron bridge → Cantilever bridge`) gained a third boat in the mist.
- **Full 80-draw additive draw-count delta** (the 48 unchanged draws are pixel-identical between `A` and `C` so contribute `0`): Rater A `valid_cat=+1/80, cond_ok=-1/80, joint=+0/80`; Rater B `valid_cat=+2/80, cond_ok=+0/80, joint=+1/80`. Total distinct kinds across all 80 draws cannot be computed without labeling the 48 unchanged images.
- **Key visual wins / regressions:** `p0s5` (`Garden clamshell` slotted scoop `V00 → Garden rake` `V11`), `p8s5` (`Guitar` 6-string classical `V00 → Guaranteed Violin` 4-string `V11`), `p9s3` (`Navel orange` `V00 → Tangerine` `V11`), `p4s7` (`Kiwifruit` rendered as grapefruit → `Fortunella marginata` rendered as mandarin). Regression: `p5s4` (`Checkers` `V11 → Scrabble` `V00` garbled grid), `p9s7` (`Kumquat` `V11 → Blood Orange` `V00`). All board-game images (`p5`) continued to exhibit mislabeled or cardboard-hybrid outputs.
- **Decision:** Text-level selection gains are solid (`+0.95` to `+1.14` valid kinds at `K=16`, `+8.8%` to `+11.2%` `K/10s(1k)`), **but rendered `1024²` image-level `joint` gains over `A` are near-flat (`+0` to `+1` across 80 draws) at `p0..p9`**, dominated by baseline scene-condition failures (`p4` napkin count, `p0` clay-pot count, `p5` board-game rendering). Keep **`expand_member_check` opt-in (default off)**.

---


> **Cycle-6 correction (timing, peak VRAM, and root cause):** `sB4k_d5501_C_sa2048_lock075` (`149.7 s`, `+72.7%`, `+5 GB` alloc) included cold first-call overhead (`planner 56.6 s` vs `30.2 s` warm); true warm `lock=0.75` vs `0.60` `4096²` final-stage cost is **`+43.6 s` (`64.6 s → 108.2 s`, `+67.5%`)** with identical `34.6 GB` sampling alloc. `_StageClock` resets peak memory stats per stage, masking the `4096²` `WanVAE` decode peak (`47.1 GB` alloc, `64.3–64.6 GB` reserved). See [results/cycle6-eval/README.md](../cycle6-eval/README.md) for the enlargement root-cause isolation and final exact 80-draw `C − A` joint-kind result (`−2` Rater A, `−3` Rater B).

## 4. `4096×4096` Turbo Validation & Stage-Aware Planner Sizing (PR #36)

Reference config matching `Krea2_HDR_25LoRAs` planner geometry (`pmp=3.5, U=4, steps=12, trajectory`, tested with `euler`/`simple` base model without LoRAs; [probe.jsonl](p3_4096/probe.jsonl), [sP_plus.jsonl](p3_4096/sP_plus.jsonl)).

| Image ID | Stages | `lock` | Final steps | `sample_s` | `dec_s` | Peak MB (`alloc/res`) | `grid>8` | `gt15` | `ex8(x,y)` | `lap` | `g2k` | `pCorr` |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `sB4k_d5501_A_coup` | `1872²→2768²→4096²` (coupled) | 0.60 | 3 | 110.7* | 10.0 | 39604/49711 | 0.1667 | 0.0568 | (1.22,1.43) | 23.13 | 7.67 | 0.924 |
| `sB4k_d5501_B_indep` | `1872²→2768²→4096²` (indep) | 0.60 | 3 | 97.0 | 8.4 | 34585/41004 | **0.0479** | 0.0196 | (1.13,1.12) | 23.12 | 6.97 | 0.929 |
| `sB4k_d5501_C_sa2048` | `2048²→4096²` (1 stg) | 0.60 | 3 | **86.7** | 7.2 | 34580/41608 | 0.0555 | **0.0119** | (1.07,1.14) | 27.32 | 5.97 | **0.953** |
| `sB4k_d5501_C_sa2048_lock075` | `2048²→4096²` (1 stg) | **0.75** | **5** | 149.7 | 17.2 | 39596/48587 | **0.0109** | **0.0000** | **(0.99,1.01)** | **30.55** | 6.60 | n/a |
| `sP4k_d5502_B_indep` | `1872²→2768²→4096²` (indep) | 0.60 | 3 | 97.9 | 7.7 | 34588/44686 | 0.1101 | 0.0486 | (1.26,1.03) | 5.99 | 3.11 | n/a |
| `sP4k_d5502_C_sa2048` | `2048²→4096²` (1 stg) | 0.60 | 3 | **86.2** | 9.2 | 34581/43558 | **0.0527** | **0.0102** | (1.21,1.08) | **6.30** | 3.06 | n/a |

*\*`A_coup` includes cold planner startup (`38.8 s` vs `23.9 s` steady `B_indep`).*

Sheets: [c5_4k_sB.jpg](p3_4096/c5_4k_sB.jpg), [c5_4k_sB_matched.jpg](p3_4096/c5_4k_sB_matched.jpg), [c5_4k_planner_vs_final.jpg](p3_4096/c5_4k_planner_vs_final.jpg), [c5_4k_sB_lock075.jpg](p3_4096/c5_4k_sB_lock075.jpg), [c5_4k_sB_harbor_lock_cmp.jpg](p3_4096/c5_4k_sB_harbor_lock_cmp.jpg), [c5_4k_sP.jpg](p3_4096/c5_4k_sP.jpg).

**Key findings:**
1. **Stage-aware `2048²→4096²` (`C_sa2048`) vs steady 2-stage `B_indep`:** **`−10.6%` sampling time on `sB` (`86.7 s` vs `97.0 s`)** and **`−12.0%` on `sP` (`86.2 s` vs `97.9 s`)**, matching peak allocated VRAM (`34.6 GB`). Less than the `−16.8%` FLOP proxy because `4096²` dominates runtime (`56 s` = `~65%`). On `sP`, `C_sa2048` cut `grid>8` by **2.1×** (`0.1101 → 0.0527`) and `gt15` by **4.8×** (`0.0486 → 0.0102`), with visibly weaker 8-px weave on blurred window mullions and coat edges.
2. **Root cause of `4096²` `"HARBOR"` double-outlines and faceted halos:** The `2048²` planner (`c5_4k_sB_harbor_lock_cmp.jpg` left) rendered `"HARBOR"` cleanly with no double-outlines. All three `lock=0.60` `4096²` finals (`A_coup`, `B_indep`, `C_sa2048`) produced vertical double/triple-outline echoes on `"HARBOR"` and faceted tower halos (also faint ear/coat halos on `sP_4k`). Raising `composition_lock_sigma` from `0.60 → 0.75` (5 Euler steps instead of 3 on `4096²`) **eliminated the `"HARBOR"` double-outline and drove `gt15` to `0.0000` (`grid>8 = 0.0109`, `ex8 = (0.99, 1.01)`, `lap = 30.55`)**, at **`+63.0 s` (`+72.7%`)** sampling cost (`149.7 s`) and `+5.0 GB` allocated VRAM (`39.6 GB`). Subtle roofline staircasing and cable fringing still remained.
3. **Limits of scope:** `sP A_coup` was skipped to stay inside the 470 s run cap; `lock=0.75` was tested on `sB` 1-stage with `euler` only (not 2-stage, `sP`, or `sa_solver_pece` as used in `Krea2_HDR_25LoRAs`). Larger planner geometry (`2048²` vs `1872²`) also changes composition slightly.

---

## 5. Aligned Planner Geometry Check (PR #36)

[PR 36](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/pull/36) validates growth after 16-pixel alignment at every stage transition (fixing three edge cases caught during review). With a 2.0 MP request and 20% area allowance:

| Output | Earlier planner | Largest transition | Revised planner | Largest transition |
| --- | --- | ---: | --- | ---: |
| `3552 × 5328` | `1184 × 1776` | `3.0081×` | `1200 × 1792` | `2.9793×` |
| `4352 × 4352` | `1456 × 1456` | `3.0146×` | `1472 × 1472` | `2.9636×` |
| `3744 × 5616` | `1248 × 1872` | `3.0119×` | `1248 × 1888` | `2.9996×` |

At `4096 × 4096`, `pmp=3.5`, `U=4`, the selected planner remains `2048 × 2048` (`+19.7%` area, 1 uniform stage).
