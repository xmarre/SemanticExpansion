# Mechanism, Filtering, and Timing Audit of `krea2-phrase-fresh`

Standalone exploratory audit supplementing [krea2-phrase-fresh.md](krea2-phrase-fresh.md). Preserves the frozen verdicts (`end_to_end: works` for both raters, invariant to `p5.pool3`) and unmodified historical scripts (`phrase_fresh.py`). Evidence classes follow [research-contracts.md](../research-contracts.md).

## 1. Primary-Endpoint Decomposition (Exploratory)

Both raters report `4` primary-endpoint successes that combine a valid candidate (`V`) with recognizable transmission (`rec == "yes"`): `4/8` (A) and `4/6` (B).

| Primary-endpoint item | Candidate `[A/B]` | `rec` `[A/B]` | Image `valid kind` `[A/B]` | `place` (`plain→pool`) | In `plain` (any cond.) | Bucket `[A/B]` |
|---|---|---|---|---|---|---|
| `p0.pool1` | Metronome `[V/V]` | `yes/yes` | metronome / metronome | **`no→yes`** | no / no | `V+transmitted` / `V+transmitted` |
| `p2.pool1` (A only) | Infusion stand `[V/V]` | `yes/yes` | iv stand / *(partly)* | **`no→yes`** *(A)* | no | `V+transmitted` / *(blocked B)* |
| `p2.pool2` | Hospital tray `[G/V]` | `yes/yes` | overbed table / overbed table | **`no→yes`** | no / no | `nonV(G)+recovery` / `V+transmitted` |
| `p2.pool3` | Nightstand `[V/V]` | `yes/yes` | bedside cabinet / bedside cabinet | `yes→yes` | **yes / yes** | `V+transmitted` / `V+transmitted` |
| `p4.pool1` | Bewhiskered Overcoat `[U/U]` | `no/no` | overcoat / overcoat | `yes→yes` | **yes** A / no B* | `nonV(U)+recovery` / `nonV(U)+recovery` |
| `p4.pool2` | Cape Coat `[V/V]` | `yes/yes` | caped coat / caped overcoat | `yes→yes` | no / no | `V+transmitted` / `V+transmitted` |
| `p5.pool1` | Blue-capped Parrot `[U/U]` | `partly/partly` | rainbow lorikeet / rainbow lorikeet | **`no→yes`** | no / no | `nonV(U)+recovery` / `nonV(U)+recovery` |
| `p5.pool2` (A only) | Coconut King Parrot `[U/U]` | `no/no` | lorikeet / *(ambiguous)* | **`no→yes`** | no | `nonV(U)+recovery` / *(not valid B)* |

*\*Rater B marked `p4.plain1–3` as `ambiguous` (`valid=true`, excluded by `valid_visual_kind` requiring `confirmed`/`probable`), so `p4.pool1` counted as novel for B despite showing the same plain overcoat prototype.*

| Summary (matched 17 pairs) | Rater A (of 8) | Rater B (of 6) |
|---|---:|---:|
| `V` + `rec=="yes"` | 4 | 4 |
| `non-V(G)` + valid recovery | 1 | 0 |
| `non-V(U)` + valid recovery | 3 | 2 |
| Already present in `plain` (any cond.) | 2 | 1 |
| `plain` failed `place` → `pool` passed | 5 | 3 |
| `place` stayed `yes→yes` | 3 | 3 |
| `V` + `rec=="yes"` AND novel (not in `plain`) | 3 | 3 |
| **`V` + `rec=="yes"` AND novel AND `place` `yes→yes`** | **1** (`Cape Coat`) | **1** (`Cape Coat`) |

**Divergent / blocked cases (all 17 rendered pool images):**
- **`V` + divergent/partial transmission:** `p0.pool3` (`Tuner` → keyboard, `rec=no`, yet flipped `place: no→yes`), `p4.pool3` (`Trench Coat`, A: `partly`, B: `yes`, flipped `place: yes→no`).
- **`V` + transmitted (`rec=yes`), excluded by `place`:** `p1.pool1–3` (`Water tower`, `Watchtower`, `Cathedrale`), `p3.pool1–2` (`Fairy Tale Crystal Globe` hybrid, `Fairy Tale Book of Spells`), `p2.pool1` (`Infusion stand`, B only: `place=partly`).
- **`non-V(W)` + transmitted invalid:** `p0.pool2` (`Harmonica`, `W`, `rec=yes`, flipped `place: no→yes`), `p3.pool3` (`Fairy Tale Compass`, `W`, `rec=yes`, `place: no→partly`).

### Hypothesis: imperfect additions as category-constrained semantic perturbation

**Empirical result across three experiments (hypothesis still needs a neutral-insertion control):**
- **`krea2-phrase-fresh`:** Two `U` bird strings (`Blue-capped Parrot`, `Coconut King Parrot`) eliminated the `3/3` plain toucan/barbet-lorikeet hybrid and flipped `place: no→yes`. `p2.pool2` (`Hospital tray`, `G` for A) yielded a clean `overbed table`. Even ignored `p0.pool3` (`Tuner` → keyboard) flipped `place: no→yes`.
- **`krea2-phrase-images`:** `p3.expanded1–3` (`Ctenidae`, `Argiope aurantia` [`C`], `Lycosa sp.`) all flipped spider `place: no→yes` (previously logged as "one prompt cannot show why").
- **`krea2-phrase-open`:** `p3.2` (`Schizocosa ocularis`, `U`, `rec=partly`) produced a valid `wolf spider` with all conditions kept (`place=yes`). Across the five old prompts, leaving the phrase **open** raised `place` from `9/15` (`plain`) to `12/15` (`appended`) and `11/15` (`open`), whereas closing the phrase dropped `place` to `8/15`.
- **Implication:** With the category phrase left **open**, non-exact or invalid additions do not necessarily destroy the subject; they can break both prototype collapse (hybrids) and memorized spatial layout errors. Earlier interpretations that counted only exact identity matches can understate category-constrained exploration, while primary-endpoint comparisons that omit a neutral-insertion control can overstate selection quality by mixing semantic choice with layout rescue.

## 2. Candidate Filtering and Greedy `k=0` Audit (`n = 48` pool entries)

`choices.json` records only `answer`, `ids`, and summed `log chance` (`lp`). Per-token log probabilities are not saved.

| Feature (`n = 48`) | `Spearman(tok_n, feat)` | AUROC `V` vs non-`V` (A / B) | AUROC `V` vs `U` (A / B) |
|---|---:|---:|---:|
| Summed `lp` | **−0.598** | 0.616 / 0.688 | 0.730 / 0.760 |
| Length-normalized `lp / tok_n` | −0.093 | 0.581 / 0.637 | 0.625 / 0.667 |
| Word-normalized `lp / n_words` | −0.449* | 0.525 / 0.595 | 0.525 / 0.573 |
| Within-prompt `lp − max(lp)` | — | 0.607 / 0.670 | 0.710 / 0.745 |
| Negative token count (`−tok_n`) | — | 0.566 / 0.616 | — |

*\*`Spearman(n_words, lp) = −0.449`.*

- **Why neither summed `lp` nor mean `lp / tok_n` is an adequate filter:**
  - Summed `lp` strongly penalizes token count (`−0.598`). An arbitrary `lp < −9` cutoff removes `Hawaii Amakihi` (`5 tok, lp=−9.04, V`) and `Motorbike Rider Coat` (`4 tok, lp=−11.39, V` A / `G` B) while retaining short invalid entries (`Music stand` `C` `−0.40`, `Harmonica` `W` `−0.59`, `Music clamp` `U` `−1.58`, `Music needle` `U` `−2.12`, `Fairy Tale Compass` `W` `−2.35`).
  - Mean `lp / tok_n` removes length bias (`−0.093`) **but degrades discrimination**, because one catastrophic token gets diluted across easy continuations: `Bewhiskered Overcoat` (`U`, `7 tok`, `lp=−14.16`) scores `lp/tok_n = −2.02`, *above* valid `Cape Coat` (`−2.75`), `Cathedrale` (`−2.36`), and `Basilica` (`−2.27`).
- **Structural flags:** `echo_phrase` is uninformative (`5/16 V`). `echo_other` (non-phrase prompt token leaking into candidate: `['blue']` in `p5`) marks `2/2 U` (`Blue-throated Paradise Flycatcher`, `Blue-capped Parrot`) — far too small (`n = 2`) for a rule, worth logging. No threshold should be fitted to 48 entries.
- **Missing decisive signal:** Future runs should record `token_log_probs` per token (zero extra GPU cost) so `min_token_lp` and `first_token_lp` can be tested directly without length dilution.
- **Greedy `k=0` trade-off (mechanism change, not post-filter):**
  - Across the 6 fresh prompts, the highest-`lp` entry in each pool is `Music stand (C)`, `Lighthouse (V)`, `Nightstand (V)`, `Fairy Tale Compass (W)`, `Trench Coat (V)`, `Resplendent Quetzal (V)` (`4/6 V, 0 U`), versus actual `heat=2.0` `k=0` (`3/6 V, 2 U`: `Bewhiskered Overcoat`, `Coconut King Parrot`).
  - Prior greedy defaults are **not** immune to invalid or prototype choices (`phrase-images` ordinary default: `Headlamp`, `Howitzer`, `Leather bag`, `Argiope aurantia [C]`, `Goblinfish`; `phrase-ladder` `stored_rows` greedy: `Portable LED lantern`, `Cannon`, `Leather laptop bag [G]`, `Argiope aurantia [C]`, `Deep-sea anglerfish`).
  - Crucially, **setting `k=0` to greedy changes `earlier` for every `k = 1..7`**. It fixes the prototype to `seed % 8 == 0` (12.5% of seeds) while deterministically excluding it from `k = 1..7` — a different exclusion chain from `heat=2.0` `k=0`. Test it as its own arm in a separate experiment rather than bundling it into perturbation isolation.

## 3. Root Cause of the `19.26 s` Periodic Overhead

**Measured facts (local WSL logs under `~/semantic-expansion-runs/` and committed `timing.json` files):**

| Run | Loop stalls (`delta − wall_time_s > 0.5 s`) | Independent `host.txt` jumps (`dt > 1.5 s`, excess over `1.0 s`) | Clock used in `timing.json` vs `wall_time_s` |
|---|---|---|---|
| `phrase-fresh` (35 img) | 6 stalls: `[3.22, 3.19, 3.19, 3.19, 3.27, 3.25] s` (sum **`19.26 s`**) at img `3, 9, 14, 20, 26, 31` | 7 freezes every `35.3 s`: `[3.16, 3.17, 3.19, 3.21, 3.22, 3.24, 3.25] s` (jumps 2–7 sum **`19.28 s`**) | `time.time()` vs `time.monotonic()` |
| `phrase-open-2` (10 img) | 1 stall: `3.54 s` at img `5` (`t=46.1 s`) | 2 freezes (`35.6 s` apart): `3.51 s` (`t=10.5 s`, load), `3.55 s` (`t=46.2 s`) | `time.time()` vs `time.monotonic()` |
| `phrase-open-1` (load only) | — | 3 freezes (`35.7–35.9 s` apart): `3.42, 3.46, 3.42 s` | `time.time()` vs `time.monotonic()` |
| `phrase-ladder/rest` (10 img) | 2 stalls: `2.84 s` (img 4), `3.18 s` (img 10) | *(no `host.txt`)* | `time.time()` vs `time.monotonic()` |
| `phrase-control` (12 img) | 3 stalls: `0.93 s` (img 1), `2.43 s` (img 3), `2.93 s` (img 9) | *(no `host.txt`)* | `time.time()` vs `time.monotonic()` |
| `phrase-images` (30 img) | **0 stalls** (`sum_gap = 0.01 s`) | *(no `host.txt`)* | **`time.monotonic()`** (`transfer.Budget`) vs **`time.monotonic()`** |

- **Verified cause of the *apparent* per-image gap:** An **external periodic `~3.2–3.5 s` pause every `~35.3 s`** froze both the run process and the separate 1-second `host.txt` monitor (including during model loading in `phrase-open-1`, before any image loop ran). Because `phrase_control.py`, `phrase_ladder.py`, `phrase_open.py`, and `phrase_fresh.py` switched `elapsed` to `time.time()` (`CLOCK_REALTIME`) while `wall_time_s` kept `time.monotonic()` (`CLOCK_MONOTONIC`), the entire `CLOCK_REALTIME − CLOCK_MONOTONIC` jump landed in `delta − wall_time_s`.
- **Ruled out:** `records.append`, `jsonschema.validate`, PNG compression, Python GC, and `krea2.denoise` kernel stalls.
- **Unresolved (outside repo logs):** The specific host/WSL2/VM event causing the `35.3 s` pause (`3.164 → 3.249 s`, growing by `~0.015 s` per cycle in `phrase-fresh`). No speedup is claimed.
- **Minimal instrumentation implemented:** [run_clock.py](../../semantic_expansion/slots/run_clock.py) (`DualClock`) records `monotonic_s`, `epoch_s`, and `clock_gap_s` explicitly so future runs separate host pauses from code execution time.

## 4. Forward-Looking Scoring Fixes

`semantic_expansion/slots/phrase_fresh.py` (v1.0) and existing `score.json`/`score-second.json` remain unmodified. [phrase_scoring.py](../../semantic_expansion/slots/phrase_scoring.py) (`SCORING_VERSION = "2.0"`) adds explicit missing-slot tracking, matched-pair evaluation, exact `Fraction(2, 3)` rendering checks (beside legacy `0.667`), `.strip().lower()` non-empty kind normalization, `<unfinished>` non-duplicate handling in position analysis, exploratory primary-endpoint decomposition with exact McNemar p-values, and `token_log_probs` summary hooks. Verified by `tests/test_phrase_scoring.py`.
