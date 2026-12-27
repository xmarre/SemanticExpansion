# Cycle-3 Evaluation: 2048x2048 Restart Noise, Bakery Style Crossover, and Candidate Validity Signals

All GPU runs used Krea 2 Turbo (`krea2_turbo_bf16.safetensors`, `qwen3vl_4b_fp8_scaled.safetensors`, `qwen_image_vae.safetensors`) on an RTX PRO 6000 Blackwell 96 GB with `torch.inference_mode()` and Windows host wall-clock supervision. No Raw model, training, download, default change, or production checkout edit was performed.

Cumulative GPU expenditure: `~825 s / 1,200 s` authorized (`44 / 60` Turbo images):
- Cycle-3 main campaign (Stage A encoder-only + Stage B 16 images + Stage C 24 images): `558.9 s` host (`563 s` wall), `40` images.
- Stage D1 (continuation-temperature encoder-only, 192 draws): `47.5 s` host (`98 s` total process including Turbo load before `first_stage_steps` contract rejection on single-stage `1.05 MP`).
- Stage D2b (single-stage `1.05 MP`, 12 steps, `lock=0.60`, 4 images): `152.1 s` host (`158 s` wall), `4` images.
- Two pre-loop fast-fail attempts after CLIP load (`~7 s` and `~3 s` host).

---

## 1. Scale-Locked `2048x2048` restart noise, steps, and planner sizing

### Key findings
- **Independent restart noise eliminates the 8 px grid and recovers full sharpness at 4+4 steps while preserving `composition_lock_sigma=0.60` fidelity.** Earlier softness at `independent 2+2` came from having only 2 Euler steps per stage, not from independent noise itself.
- **No ghosting or double contours** appeared on faces, wrought-iron railings, brick mortar, flowers, or striped fabric across 2 scenes (`s0` terrace, `sG` portrait + brick + wrought iron + striped shirt) × 2 diffusion seeds (`2201`, `2202`).
- **Replacing the 992 px `patch_coupled` restart root with pure i.i.d. `randn` at 2048 px (`white`)** behaved nearly identically to `restart_noise=independent`, so no new noise mode is needed.
- **Region separation on `sG`:** the striped shirt drives elevated `grid_measure.py` ratios in the lower half (`BOT`); on skin/brick/ironwork (`TOP`), `indep 4+4` reduces `>8` windows **22×** relative to `coupled 4+4` (`0.261 -> 0.012`).
- **Decimal vs binary MP mismatch:** `slrd_core.py` computes `planner_megapixels` using `1_000_000.0` (decimal), whereas `resolution.py` uses `1024 * 1024` (binary). With `max_stage_upscale=4.0`, `1.0` decimal MP yields aspect-preserving aligned planners that sit just above the `4.0` single-stage area cap: `992x992` (`ratio=4.262`, 2 stages) for `2048x2048`, `1216x816` (`ratio=4.186`, 2 stages) for `2496x1664`, `816x1216` (`ratio=4.186`, 2 stages) for `1664x2496`, and `992x992` (`ratio=17.049`, 3 stages) for `4096x4096`. Setting `planner_megapixels=1.05` yields `1024x1024` (`ratio=4.000`, 1 stage, uniform `group_counts=4`) for `2048x2048`, `1248x832` (`ratio=4.000`, 1 stage) for `2496x1664`, `832x1248` (`ratio=4.000`, 1 stage) for `1664x2496`, and `1024x1024` (`ratio=16.000`, 2 stages) for `4096x4096`, avoiding the extra completed-latent restart stage in every case.

### Summary (`s0` terrace and `sG` portrait, `steps=8`, `lock=0.60` unless noted)

| Scene / seed | Arm | Time | `grid>8` | `TOP>8` (`sG`) | `g1k` | `pCorr` / `eCorr` |
|---|---|---:|---:|---:|---:|---:|
| `s0 d=2201` | `coupled 2+2` (reused) | — | 2.83% | — | 6.83 | 0.895 / 0.362 |
| `s0 d=2201` | `coupled 4+4` (reused) | — | 15.28% | — | 8.20 | 0.882 / 0.354 |
| `s0 d=2201` | `indep 2+2` (reused) | — | 0.45% | — | 6.26 | 0.902 / 0.371 |
| `s0 d=2201` | `indep 3+3` | 14.4 s | 0.47% | — | 7.38 | 0.892 / 0.359 |
| `s0 d=2201` | `indep 4+4` | 18.1 s | 0.34% | — | 8.11 | 0.886 / 0.354 |
| `s0 d=2201` | `white 4+4` | 18.2 s | 0.23% | — | 8.19 | 0.887 / 0.362 |
| `s0 d=2201` | `0.66 coupled 3+3` (reused) | — | 0.18% | — | 7.93 | 0.843 / 0.292 |
| `s0 d=2202` | `coupled 4+4` | 18.3 s | 17.01% | — | 8.58 | 0.893 / 0.366 |
| `s0 d=2202` | `indep 2+2` | 10.9 s | 0.46% | — | 6.32 | 0.918 / 0.379 |
| `s0 d=2202` | `indep 3+3` | 14.5 s | 0.33% | — | 7.27 | 0.911 / 0.368 |
| `s0 d=2202` | `indep 4+4` | 18.4 s | 0.32% | — | 7.99 | 0.905 / 0.358 |
| `s0 d=2202` | `1.05 MP, 2` (1 stage) | 9.3 s | 0.29% | — | 6.31 | 0.934 / 0.446 |
| `s0 d=2202` | `0.66 coupled 3+3` | 14.3 s | 0.50% | — | 7.95 | 0.869 / 0.318 |
| `sG d=2201` | `coupled 2+2` | 11.2 s | 28.59% | — | 6.84 | 0.943 / 0.357 |
| `sG d=2201` | `coupled 4+4` | 17.9 s | 32.54% | 30.8% | 7.75 | 0.935 / 0.332 |
| `sG d=2201` | `indep 4+4` | 18.2 s | 8.92% | 3.7% | 7.38 | 0.939 / 0.324 |
| `sG d=2201` | `white 4+4` | 18.4 s | 8.96% | — | 7.54 | 0.940 / 0.334 |
| `sG d=2201` | `1.05 MP, 2` (1 stage) | 8.9 s | 5.82% | 1.7% | 7.10 | 0.945 / 0.421 |
| `sG d=2201` | `0.66 coupled 3+3` | 14.7 s | 8.78% | — | 7.57 | 0.927 / 0.313 |
| `sG d=2202` | `coupled 4+4` | 18.3 s | 24.14% | 26.1% | 9.03 | 0.902 / 0.287 |
| `sG d=2202` | `indep 4+4` | 18.2 s | 3.67% | 1.2% | 8.66 | 0.909 / 0.304 |
| `sG d=2202` | `1.05 MP, 2` (1 stage) | 9.1 s | 11.80% | 1.6% | 8.36 | 0.923 / 0.418 |
| `sG d=2202` | `0.66 coupled 3+3` | 14.5 s | 3.33% | 1.4% | 9.37 | 0.882 / 0.293 |

Stage D2b (`1.05 MP`, `steps=12`, `lock=0.60`, single stage `1024 -> 2048`): `13.10–13.39 s` warm, `all>8` = `0.35%–0.49%` (`s0`) and `top>8` = `1.83%–2.62%` (`sG`), sharp skin/hair/flowers (`g1k` = `6.79–8.31`), zero visible grid or ghosting. Note: `pCorr` is omitted for D2b because the 12-step planner was not saved separately.

Sheets: [sl2048_cycle3_s0.jpg](sl2048_cycle3_s0.jpg), [sl2048_cycle3_sG.jpg](sl2048_cycle3_sG.jpg), [sl2048_d2b_vs_indep44.jpg](sl2048_d2b_vs_indep44.jpg).

### Recommended existing settings (no default change)
- **At `2048x2048` (and `2496x1664`, `1664x2496`) with `composition_lock_sigma=0.60`:** set `planner_megapixels=1.05` (with `steps=12` for sharper single-stage output at `~13.2 s`).
- **For `> 4 MP` targets or any 2-stage workflow at `lock=0.60`:** set `restart_noise=independent`, `first_stage_steps=4`, `restart_stage_steps=4` (`~18.3 s` at `2048x2048`).

---

## 2. Bakery style-change crossover (16 Turbo images, 2 blind raters)

Both independent blind raters inspected shuffled `b01.png`–`b16.png` before opening `stage_b_blind/key.json` (`15/16` exact agreement; `b15` rated `drawn (clear)` by A and `mixed (doubtful)` by B).

- **Runner / cache bug ruled out:** `repro_d2_anch1` (`['Scones', 'Toaster']` @ `2202`) and `repro_d2_exp` (`['Apple Fritter', 'Mixing Bowls']` @ `2202`) reproduced prior PNGs with `MAE = 0.0` (`drawn` and `photo` respectively).
- **Direct token-ID splicing ruled out:** plain-text re-tokenization (`splice=False`) of `['Scones', 'Toaster']` @ `2202` and `['Lemon drop tart', 'Rolling Pin']` @ `2203` both stayed `drawn (clear)`.
- **Pure token count / comma insertion ruled out:** length-matched neutral insertions (`['item', 'unit']` @ `2202`, `['regular food item here', 'plain kitchen unit']` @ `2203`) both rendered `photo (clear)`.
- **Cause established: diffusion-seed × candidate-semantics interaction on a style-unspecified prompt.**
  - `['Croissant', 'Toaster']` was `photo` at `2200` and flipped to `drawn (clear)` at `2202`.
  - `['Scones', 'Toaster']` was `photo (clear)` at `2200` and `2201`, and `drawn (clear)` at `2202`.
  - `['Lemon Glazed Donut', 'Pastry Blender']` was `drawn/mixed` even at `2200`, `photo (clear)` at `2201`, and `drawn (clear)` at `2203`.
  - `['Danish Patty', 'Toaster']` stayed `photo (clear)` even at `2203`.
- **Explicit style protection works:** adding `"A photograph of "` to all 4 previously drawn pairs restored `4/4` to `photo (clear)` for both raters while keeping all chosen identities. Do not inject photographic prefixes automatically, as users may request non-photographic styles.

Sheet: [bakery_crossover_sheet.jpg](bakery_crossover_sheet.jpg).

---

## 3. Candidate validity without collapsing diversity

### Offline leak-free analysis of saved datasets
- **`every-token` (`dev=295` / 32 prompts -> `eval=1,794` / 129 prompts):** `chk_whole` (`Eval AUC=0.808`, `Rare=0.821`) and `chk_member` (`Eval AUC=0.794`, `Rare=0.813`) outperform `lp` (`0.708`), `mean_lp` (`0.669`), and `freq` (`0.587`).
- **`anchored` long sequences (`751` draws / 12 prompts):** `freq >= 2` predicts validity (`freq 1`: 58.3% valid, `freq >= 9`: 100.0%), but filtering by `freq >= 2` at equal budget (`B=64`, held-out prompts 6–11) collapses distinct valid kinds from `18.33 -> 6.33` and rare coverage from `1.00 -> 0.02`.
- **`candidate-instructions` cross-arm agreement (`126` base draws / 16 prompts):** `n_arms=6` is `93.3%` valid vs `n_arms=1` `52.6%`, at `6×` generation cost.

### Stage A: encoder-only continuation signals & yes/no self-check (`174` draws / 22 prompts; `dev` = `ci_base` 0–7, `eval` = `ci_base` 8–15, `fresh` = 6 prompts)

| Signal | Extra cost | `DevA` | `EvalA` / `B` | `FreshA` / `B` | `WithinP` |
|---|---:|---:|---:|---:|---:|
| `first_lp` | 0 ms | 0.469 | 0.587 / 0.606 | 0.523 / 0.580 | 0.620 |
| `neg_first_ent` | 0 ms | 0.538 | 0.489 / 0.502 | 0.355 / 0.446 | 0.359 |
| `sum_lp` | 0 ms | 0.685 | 0.690 / 0.745 | 0.621 / 0.691 | 0.698 |
| `min_rest_lp` | 0 ms | 0.792 | 0.708 / 0.762 | 0.673 / 0.712 | 0.726 |
| `neg_mean_rest_ent` | 0 ms | 0.823 | 0.683 / 0.667 | 0.800 / 0.748 | 0.730 |
| `chk_member` | 47.0 ms | 0.636 | 0.847 / 0.839 | 0.709 / 0.761 | 0.782 |
| `chk_real` | 44.1 ms | 0.691 | 0.561 / 0.557 | 0.639 / 0.687 | 0.645 |

`chk_real` falsely rejects valid compositional phrases (`"Tailored evening gown"`, `"Fortified church"`, `"Tribal warclub"`). `chk_member` at dev `q20` (`-6.50`) rejects `9/44` invalid (`20%`) and `2/66` valid (`3%`), lifting validity `0.600 -> 0.646` at `~+73 ms/draw` including retries; at equal encoder compute, drawing additional raw `anchored` candidates adds more distinct valid kinds than filtering.

### Stage D1: continuation temperature (`T_first=2.0`, held-out prompts 8–15, 2 blind raters, `85.9%` binary agreement)

| Arm | Valid A / B | Kinds/8 A / B | `UNF` | `U` (invented) | `W` (wrong cat) | `G` (general) |
|---|---:|---:|---:|---:|---:|---:|
| `t2.0` | 67.2% / 64.1% | 5.12 / 4.75 | 0 | 10 | 8 | 3 |
| `t0.7` | 65.6% / 53.1% | 5.12 / 4.12 | 3 | 10 | 5 | 4 |
| `t0.0` | 68.8% / 60.9% | 5.38 / 4.88 | 6 | 4 | 3 | 7 |

Lowering continuation temperature to `0.0` cut invented (`10 -> 4`) and wrong-category (`8 -> 3`) answers as predicted by `min_rest_lp`, but increased unfinished answers (`0 -> 6`, concentrated in prompts 10 and 15) and generic endings (`3 -> 7`), leaving net kinds/8 inconclusive (`+0.25` A / `+0.12` B). Default `heat=2.0` stays unchanged.

## Limits
- Two scenes and two seeds for `2048x2048`; ghosting was absent in both `0.60` and `0.66` on these scenes, so a wider ghosting stress test is still needed before changing any Scale-Locked default.
- All blind raters are the same vision-language model family in isolated contexts; shared blind spots remain possible.
- `D1` covers 8 held-out prompts with one draw sequence per arm.
