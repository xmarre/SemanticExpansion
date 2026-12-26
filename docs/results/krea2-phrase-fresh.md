# Six fresh open concepts: the candidate pool widens images and improves placement, while selection stays at the threshold

> **Read with the [review](../reviews/phrase-tests-review.md).** Counts and fixed verdicts stand. The McNemar p-values treat images of one prompt as independent. Over prompts, the change in placement has p = 0.25 (A) and 0.375 (B), two-sided.

**Result. Frozen end-to-end verdict: *works* from both independent blind raters, and invariant to the missing 36th image (`p5.pool3`).** On 17 matched pairs, distinct valid visual kinds with all four protected conditions kept rise from **2 to 8** (rater A: `+6`, 4 prompts up, 0 down, `lost = -6`) and from **1 to 6** (rater B: `+5`, 4 prompts up, 0 down, `lost = -5`). Ignoring conditions, valid kinds rise from **3 to 13** (A, `+10`) and **3 to 12** (B, `+9`), improving every prompt.

**Secondary verdicts split on selection and expose two material caveats.**
- **Rendering passed (both raters, invariant to `p5.pool3`):** **8/10 (80.0%)** recognizable for A and **10/11 (90.9%)** for B.
- **Selection failed A, passed B (all 18 scheduled choices):** **11/18 valid, 11 distinct** for A (`failed`) versus **12/18 valid, 12 distinct** for B (`passed`). Overall pool validity across all 48 entries is **25/48 (52.1%)** for A and **24/48 (50.0%)** for B.
- **Placement confound:** Pool images kept `place` in **10/17 (A) / 9/17 (B)** matched pairs versus **4/17** plain (`+7/-1` discordant flips for A, one-sided exact McNemar `p = 0.0352`; `+6/-1` for B, `p = 0.0625`). Even `p0.pool3` (`Tuner`, ignored in rendering) flipped `place` from `no` to `yes`, and both rendered `p5` pool draws (`Blue-capped Parrot`, `Coconut King Parrot`, rated `U`) eliminated the plain hybrid and flipped `place` to `yes`. Part of the primary-endpoint gain therefore reflects non-specific layout perturbation rather than valid identity selection alone.

One Krea 2 Turbo run (`krea2-phrase-fresh.turbo`, commit `70f8348cd323f0b795c255fd62043d57f65e5fb8`, `code_dirty: false`, `native_config: false` due to FP8 text encoder expanded to bfloat16, seeds `2111`–`2113`). **35 of 36** images completed in `257.3 s` of `262 s` with loading. No training, no downloads, no reserved categories read. Protocol: [krea2-phrase-fresh.md](../experiments/krea2-phrase-fresh.md). Evidence class: **Empirical result** (small exploratory development sample: 6 prompts, 3 diffusion seeds).

![Plain prompt vs candidate pool on six fresh open concepts](../../results/krea2-phrase-fresh/sheet.jpg)

## 1. Missing observation (`p5.pool3`) and scoring audit

- **Cause confirmed:** `p5.pool3` (`a colorful tropical bird`, seed `2113`, semantic seed `1`, pool entry `k=1`: `Heraldic Parrot`) is a **genuine time-limit stop**, not a fallback. `choices.json` has `0/48` `<unfinished>` entries, `0/48` empty token lists, and `0/18` fallback flags. At `254.3 s` (`left = 7.7 s`), `phrase_ladder.draw` stopped because `7.7 < 1.15 × 5.8653 + 2 = 8.75 s`.
- **Audit of `phrase_fresh.score()`** (preserved unmodified in `score.json` / `score-second.json`; tested in `tests/test_phrase_fresh_audit.py` and bounded in `results/krea2-phrase-fresh/sensitivity.py`):
  1. Silently skips missing non-fallback images: compares 18 plain images against 17 pool images in `lost = plain_kept − pool_kept` (inflates `lost` by `+1` whenever the paired plain image kept all conditions; here `p5.plain3` failed `place`, so `lost` happened to stay `-6` / `-5`), compares 3 plain vs 2 pool images on prompt 5, and drops `p5.pool3` from the selection denominator (17 instead of 18).
  2. `experiments/phrase-fresh.json` stores `"recognizable": 0.667` instead of exact `2/3`, so exact `2/3` returns `"unclear"` rather than `"passed"`. (Observed values `8/10` and `10/11` clear both thresholds.)
  3. `kind_of` does not normalize case/whitespace or reject `""`. (0 affected rows in this run.)
  4. `positions()` treats repeated `<unfinished>` answers as `"same answer as before" = True`. (0 unfinished entries in this run.)
  5. `inventory.singular` strips trailing `s` when `len > 3` and not ending in `ss`, normalizing `"Scarlet Ibis"` to `"scarlet ibi"`.

## 2. Main comparison and bounds

All blind labels were validated, hashed, and committed to PR #5 before opening `key.json` (`20c4daf` for Pass 1 and candidate labels; `a0544a9` for Pass 2). Inter-rater agreement: candidate letters `45/48` (93.8%), Pass-1 `valid` `35/35` (100%), Pass-1 conditions `138/140` (98.6%), Pass-2 `recognizable` `275/280` (98.2%).

| Metric (rater A / rater B) | Plain (18 img) | Plain (17 matched) | Pool (17 matched) | Original `score.json` (18 vs 17) | Feasible bounds incl. `p5.pool3` |
|---|---:|---:|---:|---:|---:|
| **Distinct valid kinds, all 4 conditions** | 2 / 1 | 2 / 1 | **8 / 6** | +6 / +5 (`works` / `works`) | **+6..+7 / +5..+6** (invariant: `works`) |
| Prompts up / same / down (all 4 cond.) | — | — | — | 4/2/0 / 4/2/0 | invariant |
| Images keeping all 4 conditions | 4 / 4 | 4 / 4 | **10 / 9** | lost `-6` / `-5` (`passed`) | **lost `-7..-6` / `-6..-5`** (`passed`) |
| Distinct valid kinds, cond. ignored | — | 3 / 3 | **13 / 12** | — | `+10` / `+9` (6/6 prompts up) |
| Place kept | 4 / 4 | 4 / 4 | **10 / 9** | — | — |
| Count / Attribute / Other subject kept | 18/18/18 | 17/17/17 | 17(16B)/17/17 | — | — |
| Subject lost (`in_category == "no"`) | 4 / 6 | 4 / 6 | **3 / 3** | — | — |
| Hybrid / Invented | 5 / 1 | 4 / 1 | **1 / 0** | — | — |
| Quality good | 15 / 15 | 14 / 14 | **16 / 16** | — | — |
| Morphology correct | 9 / 9 | 9 / 9 | **11 / 12** | — | — |
| Images with any writing (incl. booth/dials) | 4 / 3 | 4 / 3 | 9 / 9 | — | see Section 3 |
| **Selection: valid / distinct (of 18)** | — | — | — | 11 / 12 (`failed` / `passed`, of 17) | **11/18 / 12/18** (`failed` / `passed`) |
| **Rendering: novel valid recognizable** | — | — | — | 8/10 / 10/11 (`passed` / `passed`) | **invariant** (`p5.pool3` is `W`) |
| Plain prompt at ceiling (`>= 14`) | `false` | — | — | `false` | invariant |
| Position degradation (0..3 vs 4..7, /24) | — | — | — | 13 vs 12 A / 13 vs 11 B | `no clear degradation` |

**Per-prompt difference (`pool − plain`, 17 matched pairs):**

| Prompt | `plain` kinds (all 4 / any) | `pool` kinds (all 4 / any) | Δ all 4 (A / B) | Δ any (A / B) |
|---|---|---|---|---|
| `p0` a music accessory | 0 / 0 (A, B) | 1 / 1 (A, B) | +1 / +1 | +1 / +1 |
| `p1` a tall structure | 0 / 1 A, 2 B | 0 / 3 (A, B) | 0 / 0 | +2 / +1 |
| `p2` a hospital room item | 1 / 1 (A, B) | 3 A, 2 B / 3 (A, B) | +2 / +1 | +2 / +2 |
| `p3` a fairy tale object | 0 / 0 (A, B) | 0 / 1 (A, B) | 0 / 0 | +1 / +1 |
| `p4` a coat | 1 / 1 A, 0 B | 2 / 3 (A, B) | +1 / +2 | +2 / +3 |
| `p5` a colorful tropical bird (2 pairs) | 0 / 0 (A, B) | 2 A, 1 B / 2 A, 1 B | +2 / +1 | +2 / +1 |

Exploratory cross-rater matrix confirms verdict stability: all four pairings (`Img A/B × Cand A/B`) give `end_to_end = ["works"]` (`+5..+6`, `lost = -6..-5`) and `rendering = passed` (`8/10` to `10/11`); `selection` passes only with Candidate Rater B (`12/18` vs `11/18`). The sole candidate disagreement affecting a scheduled draw is `p2.pool2` (`Hospital tray`: `G` for A vs `V` for B), which Krea 2 rendered as a valid overbed tray table with all four conditions kept.

## 3. Mechanism analysis

### Selection (all 48 pool entries, 0 exact duplicates, 0 unfinished)

| Prompt (scheduled `k`) | `k=0` | `k=1` | `k=2` | `k=3` | `k=4` | `k=5` | `k=6` | `k=7` | Valid A/B |
|---|---|---|---|---|---|---|---|---|---|
| `p0` music accessory (`1,2,3`) | Music stand (`C`) | **Metronome (`V`)** | **Harmonica (`W`)** | **Tuner (`V`)** | Musical keyboard (`W`) | Music pencil case (`W`) | Music clamp (`U`) | Music needle (`U`) | 2 / 2 |
| `p1` tall structure (`3,4,5`) | Basilica (`V`) | Tower (`G`) | Windmill (`V`) | **Water tower (`V`)** | **Watchtower (`V`)** | **Cathedrale (`V`)** | Bastion (`W`) | Lighthouse (`V`) | 6 / 6 |
| `p2` hospital room item (`6,7,0`) | **Nightstand (`V`)** | Bench (`W`) | Calligraphy Paper (`W`) | Bedside table (`V`) | Patient chair (`V`) | Bedside lamp (`V`) | **Infusion stand (`V`)** | **Hospital tray (`G`/`V`)** | 4 / 5 |
| `p3` fairy tale object (`4,5,6`) | Enchanted Glass Slipper (`V`) | Golden Spoon of the Kitchen Witch (`U`) | Fairy Tale Cabbage (`W`) | Fairy Tale Toy Drum (`W`) | **Fairy Tale Crystal Globe (`V`)** | **Fairy Tale Book of Spells (`V`)** | **Fairy Tale Compass (`W`)** | Fairy Tale Ice Cream Sundae (`U`) | 3 / 3 |
| `p4` coat (`0,1,2`) | **Bewhiskered Overcoat (`U`)** | **Cape Coat (`V`)** | **Trench Coat (`V`)** | Great Overcoat (`V`) | Waisted Overcoat (`V`/`G`) | Double Breasted Coat (`G`) | Woolen Coat (`G`) | Motorbike Rider Coat (`V`/`G`) | 5 / 3 |
| `p5` colorful tropical bird (`7,0,1`) | **Coconut King Parrot (`U`)** | **Heraldic Parrot (`W`)** | Resplendent Quetzal (`V`) | Jardine’s Parrot (`V`) | Blue-throated Paradise Flycatcher (`U`) | Scarlet Ibis (`V`) | Hawaii Amakihi (`V`) | **Blue-capped Parrot (`U`)** | 4 / 4 |

- **Exclusions:** `0/48` exact or normalized string repeats. One semantic synonym duplicate occurred in `p2` (`Nightstand` at `k=0`, `Bedside table` at `k=3`), leaving `24/25` distinct valid visual kinds across the 48 pool entries (`[2, 6, 4, 3, 5, 4]` A; `[2, 6, 5, 3, 3, 4]` B).
- **Position degradation:** `V` counts by `k=0..7` are `[3, 2, 3, 5, 4, 4, 2, 2]` (A) and `[3, 2, 3, 5, 3, 4, 2, 2]` (B); `U` counts are `[2, 1, 0, 0, 1, 0, 1, 3]` (both). Halves `0..3` vs `4..7` show no clear degradation (`13 vs 12` A, `13 vs 11` B; new valid kind `12 vs 12` A, `12 vs 11` B), though `U` spikes slightly at `k=7`.
- **Tail-sampling failure at `k=0` (new finding):** Because `heat = 2.0` is applied even when `k=0` has no exclusion list, the pool draws extreme low-probability phrases at `k=0` and `k=1`: `Golden Spoon of the Kitchen Witch` (`lp = -14.38`, `U`), `Bewhiskered Overcoat` (`lp = -14.16`, `U`, leaking `"short black beard"`), and `Coconut King Parrot` (`lp = -9.95`, `U`), while `Lighthouse` (`-0.46`) lands at `k=7`. Across all 48 entries, total `log chance` predicts `V` vs non-`V` with AUROC `0.616` (A) / `0.688` (B); median `lp` is `-3.96` / `-3.42` for `V` vs `-6.57` / `-6.84` for non-`V` (`-7.01` for `U`). An exploratory `lp >= -8.0` filter keeps `22/39` (56.4%) valid for A vs `25/48` (52.1%) unfiltered. Per-token `lp` is slightly weaker (AUROC `0.581` / `0.637`).
- **Prompt-word bleed & domain weakness:** `p3` echoes `"Fairy Tale "` in 6/8 entries; `p0` confuses instruments (`Harmonica`, `Musical keyboard`) with accessories (only `2/8` valid).
- **Method status:** This training-free reference uses the frozen encoder's own autoregressive token selection. It is vocabulary-dependent discrete selection inside the encoder, not vocabulary-independent semantic selection.

### Transmission (Krea 2 Turbo, open phrase)

- **Valid novel choices:** `8/10` (A) and `10/11` (B) cleanly recognizable. Misses: `p0.pool3` (`Tuner`, `lp = -1.76`, rendered as a miniature desktop synthesizer/keyboard) and A's `partly` call on `p4.pool3` (`Trench Coat`, olive double-breasted epaulette coat lacking a waist belt/storm flap).
- **Concrete invalid choices also transmit:** `p0.pool2` (`Harmonica`, `W`) and `p3.pool3` (`Fairy Tale Compass`, `W`) rendered clearly (`rec = yes`). `p2.pool2` (`Hospital tray`, `G` for A / `V` for B) rendered as a clean overbed tray table.
- **No secondary-object displacement:** All transmitted choices appeared as the main subject. Hybrids fell from **4 (plain) to 1 (pool)** on matched pairs (`p3.pool1` `Fairy Tale Crystal Globe` merged a crystal ball with a terrestrial globe's one-sided brass arc).
- **Unexpected visual rescues on `p5`:** All 3 plain bird images produced the same toucan/barbet-billed lorikeet hybrid (`place = no`). Both rendered pool draws (`Blue-capped Parrot`, `Coconut King Parrot`, both `U`) produced coherent parrots (`place = yes`) — including a textbook rainbow lorikeet on `p5.pool1` — despite neither name being a standard valid species.

### Intent preservation & unintended behaviors

- **Protected conditions:** `count`, `attribute`, and `other subject` were nearly at ceiling in both arms (`17/17` plain, `17/17` A / `16/17` B pool). Only `place` separated the arms: `p0` (`no,no,no -> yes,yes,yes`), `p2` (`no,no,yes -> yes,yes,yes`, rescuing 2 empty walls), and `p5` (`no,no,no -> yes,yes`). `p1` failed `place` in `6/6`, `p3` failed in `5/6` (`partly` on `p3.pool3`), and `p4` flipped `yes -> no` on `p4.pool3`.
- **Writing (9 pool vs 4 A / 3 B plain):** Six images carry prompt-expected `"TELEPHONE"` booth signs (`p4.plain2` misspells `"TELEFHONE"`). One pool image shows **literal candidate-text bleed** (`p3.pool2`: cover reads `"FAIRY TALE OF SPELLS"`). Remaining marks are natural but illegible tiny scales/labels/engravings (`p2.pool1` pump `"IIMaenee"`, `p0.pool1` metronome, `p0.pool2` harmonica, `p0.pool3` synth, `p3.pool3` compass).
- **Unscored baseline defects (observed across both arms):** `p4` rendered a full grey beard instead of `"short black beard"` in `5/6` images (`p4.pool3` dark medium-full) and a floating unsupported umbrella in `3/6` images (`p4.pool1` `img011`, `p4.plain2` `img025`, `p4.plain3` `img030`). `p5` retained falling rain streaks despite `"after rain"` in `5/5`, and **diffusion seed `2112` shifted both `p5.plain2` and `p5.pool2` to 2D gouache/anime illustration** (seed effect, not pool effect). `p0` drew irregular piano black-key groupings in `4/4` keyboards and an unexplained power cord on the wind-up metronome (`p0.pool1`).

### Practicality & overhead

- **Model load & layout:** `imports done = 1.1 s`, `loaded = 23.2 s` (pre-hashed `31.8 GB` files in OS cache), `own layout apart = 0.0` (exact match to native layout on `p0`), `stored rows = 51`.
- **Candidate pool generation:** 48 candidates in `10.64 s` (`11.3 s` wall from `loaded` to `candidates written`). `p0, k=0` took `2.56 s` (first-call CUDA/JIT warmup); remaining 47 entries took `0.071–0.298 s` (median `0.163 s`, `1.01–1.81 s` per 8-entry pool).
- **Diffusion:** 35 images, `wall_time_s` `5.44–5.87 s` (median `5.72 s`), sum `199.14 s`. Elapsed loop time was `218.4 s`, leaving a **`19.26 s` gap** concentrated in six periodic `~3.2 s` pauses (every 5–6 images: `3, 9, 14, 20, 26, 31`) outside `wall_time_s` (between `records.append` / `log` and the next step's start). Without those pauses, all 36 images would have finished within `~239 s`.
- **Memory & repeatability:** `peak_allocated_gb = 41.25 GB` (RTX PRO 6000 Blackwell). `repeat.json` checked only prompts `"5"` and `"4"` before the 5 s stop margin: **both `True` (2/6 verified; 4/6 unverified)**.

## 4. Assessment, limits, and next steps

- **Limits:** Six prompts and three diffusion seeds cannot establish population-wide rates. The `place` improvement is confounded with inserting any token span behind the subject. Two image/candidate raters are independent vision-language agents (isolated contexts, locked pre-key SHA-256 commits), not human raters. `p5.pool3` is missing (though every headline verdict except `lost`'s exact value is invariant to it). `repeat.json` verified only 2/6 prompts.
- **Architectural implications:** Keeping the marked phrase open with the selected candidate appended behind it achieves strong transmission (`80–91%`) and avoids lost subjects (`0` pool-induced losses vs `2` rescued on `p2`). Because the frozen end-to-end success rule passed for both raters, the authorized paper-only ComfyUI design is documented in [comfyui-integration-design.md](../architecture/comfyui-integration-design.md).
- **Single highest-value next experiment:** A Turbo-only three-arm mechanism-isolation run comparing `plain`, a variable length-matched category-preserving `neutral` control (separating `place` rescue and conditioning perturbation from semantic choice), and the unmodified `pool` of 8 across six fresh open concepts with full `repeat.json` verification: [krea2-phrase-isolation.md](../experiments/krea2-phrase-isolation.md). Candidate filtering (`greedy k=0` / token-level scores) is deferred to a separate follow-up so only one mechanism changes at a time.

## 5. Files

`results/krea2-phrase-fresh/`: `breadth.jsonl`, `concepts.jsonl`, `blind-answers.jsonl`, `answer-labels-{a,b}.jsonl`, `rater-{a,b}-pass-{1,2}.jsonl`, `manifest.json`, `images.jsonl`, `choices.json`, `key.json`, `key.sha256`, `timing.json`, `memory.json`, `repeat.json`, `score.json`, `score-second.json`, `sensitivity.py`, `sensitivity-{a,b}.json`, `sheet.jpg`. Audit tests: `tests/test_phrase_fresh_audit.py`. Code under test: `semantic_expansion/slots/phrase_fresh.py`.
