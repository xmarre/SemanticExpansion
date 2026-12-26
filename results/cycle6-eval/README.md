# Cycle 6 — 4096² Double-Contour Isolation, SA-PECE Verification, and Final 80-Draw Semantic Endpoint

Target workflow: **Krea 2 Turbo only** (RTX PRO 6000 Blackwell 96 GB). No training, downloads, merges, production checkout edits, or reserved categories used.

Cumulative Cycle-6 GPU expenditure (Windows host wall-clock, `≤ 1,800 s`, `≤ 40` new images):

| Run | Description | Last ledger `host_s` | Task wall `s` | Images | Ledger |
| --- | --- | ---: | ---: | ---: | --- |
| `p1_att1` | Fast-fail (`sc.ScaleLockConfig` typo, 0 images) | 188.7 | ~195 | 0 | [p1_isolation/ledger.jsonl](p1_isolation/ledger.jsonl) |
| `p1_att2` | Saved 69 MB `2048²` Euler planner cache + `clean060_pre`, `clean075_pre` (callback arity typo) | 228.0 | 281 | 2 | [p1_isolation/ledger_attempt2.jsonl](p1_isolation/ledger_attempt2.jsonl) |
| `p1_p2_cache` | Matched `2×2` Euler factorial (`A/B/C/D` + `x0_step0/1`) + `E_pece_final_060` (reused cache) | 671.9 | 680 | 7 | [p1_isolation/ledger_from_cache.jsonl](p1_isolation/ledger_from_cache.jsonl) |
| `p4_enlarge` | `bicubic_pre`, `nearest_pre`, `sesqui_pre`, `pixlanc_pre`, `G_pixlanc_060_3` (`lock=0.60`, 3 Euler steps) | 244.1 | 256 | 5 | [p1_enlargement/ledger.jsonl](p1_enlargement/ledger.jsonl) |
| `p4_unch_18` | 18 unchanged (`A == C`) `1024²` images on `p3` (6), `p5` (2), `p7` (4), `p8` (6) | 195.3 | 207 | 18 | [p4_unchanged/ledger.jsonl](p4_unchanged/ledger.jsonl) |
| **Total** | | **1,528.0** | **~1,619** | **32** | |

`H_sesqui_060_3` (~206 s cold fresh process) was skipped to stay strictly inside the `1,800 s` budget.

---

## 1. Root Cause of 4096² Double-Contours & Matched `2×2` Euler Isolation (Priority 1)

**Demonstrated root cause:** Bilinear latent upsampling (`slrd_core.resize_4d_tensor`, called by `_full_lock_handoff` in `slrd_runtime.py:1254`) of `2048²` `WanVAE` trajectory predictions creates severe period-8/9 pixel ringing and vertical triple-bar `HARBOR` ghosting **before any `4096²` DiT step executes** ([c6_pre_vs_planner.jpg](p1_isolation/c6_pre_vs_planner.jpg), [c6_p1_onset.jpg](p1_isolation/c6_p1_onset.jpg)).

**Targeted contour-echo diagnostic** (`eval_c6_4k.py`): 1D signed horizontal gradient autocorrelation `s8 = corr(gx(x), gx(x+8))` and unsigned `ux8` on the `HARBOR` sign ROI `(563, 2012, 1075, 2524)` and tower/cables ROI `(1700, 750, 2212, 1262)`, alongside `grid_measure.py` (`gt8`, `gt15`, `ex8`). `8 px` is one latent cell at `4096²`.

Exact Krea 2 Turbo 12-step `simple` sigma schedule (`shift = 1.15`):
`[1.0, 0.972032, 0.940471, 0.904531, 0.863338, 0.815589, 0.759511, 0.69289, 0.612339, 0.512844, 0.387176, 0.223216, 0.0]`.
- `lock=0.60`: release index `9` (`0.512844`), suffix `[0.512844, 0.387176, 0.223216, 0.0]` (`3` steps).
- `lock=0.75`: release index `7` (`0.692890`), suffix `[0.692890, 0.612339, 0.512844, 0.387176, 0.223216, 0.0]` (`5` steps).
- Cross-cells (`B_060_5`, `C_075_3`) used `slrd_runtime.restart_stage_sigmas` (flow-uniform) with the **exact same saved `clean_060`/`clean_075` and `patch_coupled` `highres_noise`**.

Parity vs Cycle 5: `mae(A_060_3, C5_sa2048) = 0.7584 / 255`, `mae(D_075_5, C5_lock075) = 0.8281 / 255` (fp16-cached anchor rounding).

| Arm | Enlargement | `lock` | Steps | NFEs | `sample_s` | `dec_s` | `gt8` | `gt15` | `ex8(x,y)` | `g2k` | `HARBOR s8` | `ux8` | `tower s8` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `planner_2x` | pixel Lanczos | — | — | — | — | — | — | — | — | 6.58 | **−0.171** | 0.140 | −0.189 |
| `clean060_pre` | latent bilinear | 0.60 | 0 | 0 | — | 14.4* | **0.2613** | **0.0964** | (1.46,0.81) | 3.44 | **+0.408** | **0.447** | **+0.242** |
| `clean075_pre` | latent bilinear | 0.75 | 0 | 0 | — | 2.5 | **0.2200** | **0.0855** | (1.41,0.76) | 3.14 | **+0.377** | **0.409** | **+0.202** |
| `A_060_3_x0_step0` | latent bilinear | 0.60 | 1 | 1 | — | 2.5 | 0.0908 | 0.0200 | (1.57,1.16) | 4.74 | +0.222 | 0.307 | +0.140 |
| `A_060_3_x0_step1` | latent bilinear | 0.60 | 2 | 2 | — | 2.4 | 0.0766 | 0.0179 | (1.29,1.16) | 5.36 | +0.256 | 0.325 | +0.114 |
| `A_060_3` | latent bilinear | 0.60 | 3 | 3 | 150.1* | 16.4* | 0.0548 | 0.0121 | (1.07,1.14) | 5.97 | **+0.256** | 0.331 | +0.100 |
| `B_060_5` | latent bilinear | 0.60 | 5 | 5 | 106.2 | 3.4 | 0.0377 | 0.0062 | (1.01,1.14) | 6.63 | **+0.252** | 0.323 | +0.090 |
| **`C_075_3`** | latent bilinear | **0.75** | **3** | **3** | **64.6** | 2.8 | 0.0146 | 0.0002 | (1.10,1.03) | 5.83 | **−0.108** | 0.152 | +0.031 |
| `D_075_5` | latent bilinear | 0.75 | 5 | 5 | 108.2 | 2.5 | 0.0113 | **0.0000** | (1.00,1.01) | 6.60 | −0.083 | 0.131 | +0.041 |
| `E_pece_final_060` | latent bilinear | 0.60 | 3 | **6** | 131.8 | 4.0 | 0.0341 | 0.0064 | (1.01,1.11) | **7.19** | **+0.198** | 0.275 | +0.099 |
| `G_pixlanc_060_3` | **VAE→Lanczos→VAE** | **0.60** | **3** | **3** | 129.3* | — | **0.0062** | **0.0002** | **(1.05,1.02)** | 6.29 | **−0.116** | **0.084** | **−0.279** |

*\*First `4096²` call in its process (cold startup overhead); `pixlanc_pre` cold upscale roundtrip took `12.0 s`.*

Visual sheets: [c6_p1_2x2.jpg](p1_isolation/c6_p1_2x2.jpg), [c6_p1_onset.jpg](p1_isolation/c6_p1_onset.jpg), [c6_p2_pece.jpg](p2_pece/c6_p2_pece.jpg), [c6_enl_pre.jpg](p1_enlargement/c6_enl_pre.jpg), [c6_enl_final.jpg](p1_enlargement/c6_enl_final.jpg).

**Additional pre-refinement enlargement tests (0 DiT steps):**

| Enlargement | `up_s` | `gt8` | `gt15` | `ex8(x,y)` | `HARBOR s8` | `ux8` | `tower s8` |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `bilinear` | 0.00 | 0.2613 | 0.0964 | (1.46,0.81) | +0.408 | 0.447 | +0.242 |
| `bicubic` | 0.00 | 0.1833 | 0.0497 | (1.26,0.78) | +0.397 | 0.395 | +0.171 |
| `nearest` | 0.00 | 0.0828 | 0.0168 | (1.51,1.03) | +0.262 | 0.311 | +0.042 |
| `sesqui_wan21` | **1.77** | 0.1371 | 0.0940 | **(2.20,1.01)** | **−0.068** | **0.082** | +0.018 |
| **`pixel_lanczos`** | 12.00* | **0.0097** | **0.0007** | **(0.96,0.98)** | **−0.129** | **0.078** | **−0.259** |

**What is demonstrated:**
1. **Step count at `0.60` does not fix it:** `B_060_5` (5 Euler steps, `106.2 s`) left `HARBOR s8` virtually unchanged (`+0.256 → +0.252`).
2. **Higher release sigma (`0.75`) clears it even at 3 steps:** `C_075_3` (`64.6 s`) dropped `HARBOR s8` from `+0.256 → −0.108` and `gt15` to `0.0002`.
3. **Every naive latent interpolation breaks:** `bilinear`, `bicubic`, and `nearest` all injected severe `HARBOR` ghosting before any DiT step ran, consistent with `WanVAE`'s 16-channel latents not being linearly interpolable across sharp sub-cell phase boundaries (plausible mechanism; direct single-channel ablation not run).
4. **Pixel-space Lanczos fixes it at `lock=0.60` and 3 steps:** `G_pixlanc_060_3` beat even `D_075_5` on `gt8` (`0.0062` vs `0.0113`), `HARBOR s8` (`−0.116` vs `−0.083`), `ux8` (`0.084` vs `0.131`), and `tower s8` (`−0.279` vs `+0.041`), with zero extra DiT steps and no extra model weights.
5. **`sesqui_wan21` clears lettering ghosting in `1.77 s`**, but introduces a horizontal period-8 spike (`ex8_x = 2.20`, `gt15 = 0.0940`, `P[0][16] = 0.053`). Whether 3 Euler steps clear that spike (`H_sesqui_060_3`) remains untested.

---

## 2. Actual `Krea2_HDR_25LoRAs` Solver (`sa_solver_pece`) at `4096²` (Priority 2)

Mapped Node 208 (`Krea2TurboFlowAlignedRegenerate`) from `Krea2_HDR_25LoRAs_RECOVERY_SuperBeasts_Optional.json`:
`planner_megapixels=3.5`, `steps=12`, `composition_lock_sigma=0.6`, `max_stage_upscale=4`, `sampler_name='sa_solver_pece'`, `scheduler='simple'`, `sa_eta=0`, `sa_s_noise=0.5`, `sa_predictor_order=1`, `sa_corrector_order=4`, `sa_simple_order_2=False`, `sa_spectrum_forecasts=True`, `sa_planner_spectrum_forecasts=True`, `regeneration_mode='trajectory'`, `latent_upscale_method='sesqui_wan21'` (**ignored** by `_full_lock_handoff` on single-stage `trajectory`!).

- **Nominal steps vs real NFEs:** `E_pece_final_060` (reusing the exact Euler planner anchors and `highres_noise` at `lock=0.60`, exercising `skip_locked_model_calls=True`, `analytic_full_lock=False`) executed **`3` nominal steps = `6` actual `4096²` NFEs** (`131.8 s`, `21.97 s/NFE`).
- **Outcome:** `SA-PECE` produced sharper micro-contrast (`g2k = 7.19` vs `6.63`), **but still retained the severe `HARBOR` double-outline** (`s8 = +0.198`, `ux8 = 0.275`, `gt8 = 0.0341`). Replacing Euler with `SA-PECE` at `lock=0.60` does not solve bilinear latent enlargement ghosting.
- **Not tested:** Full `SA-PECE` planner (`F_pece_full_060`, stopped early at cap) and `SA-PECE` combined with `pixel_lanczos` or LoRAs/Spectrum.

---

## 3. Corrected Warm Performance & Peak Memory Accounting (Priority 3)

Cycle 5's `0.75` vs `0.60` comparison (`149.7 s` vs `86.7 s`, `+72.7%`, `+5 GB` alloc) confounded cold first-call overhead with lock cost, and `slrd_runtime._StageClock` calls `torch.cuda.reset_peak_memory_stats()` at every stage boundary, hiding earlier stage peaks:

- **Cold startup overhead confirmed:** On `p1_att1` (post-WSL restart), the `2048²` planner's `tqdm` loop ran in `33 s` (`2.77 s/it`) while `sampling_call_seconds` was `122.3 s` (`~89 s` cold startup). On `p1_p2_cache`, cold `A_060_3` took `150.1 s` (`39,609 MB` alloc) and cold decode `16.4 s`; subsequent warm calls ran at `~21.5 s/step` (`C_075_3 = 64.6 s`, `B_060_5 = 106.2 s`, `D_075_5 = 108.2 s`), warm decode `2.5–4.0 s`.
- **True warm `lock=0.75` (5 steps) vs `lock=0.60` (3 steps) cost:** `+43.6 s` (`+67.5%` on the `4096²` final stage alone; `~+45%` on full pipeline with `~30 s` warm planner), with **zero extra peak allocated VRAM** (`34,609 MB` identical across `B_060_5`, `C_075_3`, `D_075_5`).
- **True whole-pipeline peak memory (`4096²`, no LoRAs):** `4096²` sampling alloc = `34.6 GB` (`34.8 GB` `SA-PECE`); **`4096²` `WanVAE` decode alloc = `47.1 GB`**, reserved = **`64.3–64.6 GB`** (exceeding Cycle 5's reported `41–48 GB`).

---

## 4. Final Exact 80-Draw Semantic Diversity Endpoint (Priority 4)

Independent verification confirmed only **18 unchanged (`A == C`) images** across `p3` (6: `s=0,1,2,3,4,6`), `p5` (2: `s=5,6`), `p7` (4: `s=0,1,2,3`), and `p8` (6: `s=0,1,2,3,4,6`) can alter `C − A` for distinct joint valid kinds (`Ja == Jc` on `p0, p1, p2, p4, p6, p9`, canceling identically).

Two isolated blind raters scored `u_00..u_17` ([labels_a.json](p4_unchanged/labels_a.json), [labels_b.json](p4_unchanged/labels_b.json)): **`18/18 (1.000)`** agreement on `valid_cat`, `cond_ok`, `c1`, `c2`, `c3`, `c4`.

**Exact all-80-draw distinct joint (`valid_cat ∧ cond_ok`) kinds (`C − A`, `expand_member_check=True` minus `False`):**

| Prompt | Rater A `A` / `C` (`C−A`) | Rater B `A` / `C` (`C−A`) | Key collision from unchanged draws |
| --- | --- | --- | --- |
| `p3` (`a classic hat`) | 4 / 4 (`0`) | 5 / 5 (`0`) | `u_10` (`bowler hat`) collided with `C`'s `s=7`; `u_04`/`u_11` (`fedora`) with `A`'s `s=5` |
| `p5` (`a wooden board game`) | 0 / 0 (`0`) | 1 / 1 (`0`) | `u_12`, `u_14` failed `cond_ok` |
| `p7` (`a historic bridge`) | 5 / 3 (**`−2`**, raw `−1`) | 5 / 3 (**`−2`**) | `u_07` (`iron arch bridge`) collided with `C`'s `s=7`; `C` lost `iron girder` and `pavilion bridge` |
| `p8` (4-string bowed) | 1 / 1 (`0`) | 2 / 1 (**`−1`**) | `u_05, u_08, u_16` all rendered `violin`; `A` retained `viola` |
| `p0,1,2,4,6,9` | cancel (`0`) | cancel (`0`) | `Ja == Jc` for both raters |
| **Total 80-draw `C − A`** | **`−2` canonical (`−1` raw)** | **`−3` canonical (`−3` raw)** | |

**Baseline-relative per-condition decomposition (32 differing pairs = 128 condition slots):**
Raw blind per-condition audit (`c6_p4_per_cond_a.json`) agreed `58/64` (A) / `57/64` (B) with Cycle-5 `cond_ok`. Direct inspection of all 7 disagreements confirmed `img_07, img_10, img_43, img_57, img_61` each show **one** folded linen napkin (`c2=False`, matching both Cycle-5 raters), `img_55` shows **one** mug (`c2=False`, matching Cycle-5 Rater A), and `img_51` is a borderline mirror glance (`c4=True`). **Every condition failure across the 64 Cycle-5 images is on `c2` (exact object count/placement).**

- **Condition slots (128, verified):** `both_pass = 112`, `inherited_fail = 11` (8 `p4` napkin, 3 `p0` clay pots), `repaired = 2` (`p5s0`, `p5s4`), `new_fail = 3` (`p5s1`, `p5s3`, `p7s4`). *(Raw unadjusted `c6_p4_per_cond_a`: `111 / 6 / 6 / 5`.)*
- **32 differing pairs (Rater A / B):**
  - `correct_alt_preserved_A_conds`: **`18/32 (56.2%)` / `19/32 (59.4%)`**
  - `same_kind_valid`: `4/32` / `3/32`
  - `correct_alt_broke_A_cond`: `1/32` (`p7s4`) / `2/32` (`p7s4`, `p5s1`)
  - `invalid_alt_C`: `9/32` / `8/32`

**Conclusion:** While `expand_member_check` improves text-level diversity (`+0.95/+1.14` valid kinds at `K=16`) and gives valid alternatives preserving `A`'s satisfied conditions on `56%–59%` of changed pairs, **exact 80-draw `1024²` joint distinct visual kinds decreased (`−2` / `−3`)** on `p0..p9`. Keep `expand_member_check` **opt-in (default `off`)** on PR #35.

---

## 5. Implementation Assessment (Priority 5)

- **No independent refinement-step control added:** `B_060_5` proved extra Euler steps at `lock=0.60` do not remove `HARBOR` ghosting; adding such a control would be redundant with `composition_lock_sigma`.
- **PR #35 (`2c1b5e1`) & PR #36 (`c9d3295`) left clean and unmodified:** Do not change defaults from `n=1` scene and do not mix an unrelated `VAE` socket into PR #35 or PR #36.
- **Proposed follow-up (separate PR #37, opt-in):** Add an optional `VAE` socket and `trajectory_upscale = ["bilinear", "pixel_lanczos", "sesqui_wan21"]` (default `"bilinear"`) in `Krea2TurboFlowAlignedRegenerate` / `_full_lock_handoff` (`slrd_runtime.py:1254`) after validating `pixel_lanczos` on `sP` portrait, non-square aspect ratios, and `sa_solver_pece` (plus testing `H_sesqui_060_3` to see if `3` DiT steps erase `sesqui_wan21`'s `ex8_x=2.20` banding in `1.77 s`).
