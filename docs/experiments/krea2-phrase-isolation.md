# Protocol: Three-Arm Krea 2 Turbo Mechanism Isolation (`plain`, `neutral`, `pool`)

**Status: frozen before any candidate or image is generated.** Code: `semantic_expansion/slots/phrase_isolation.py`. Scorer: `semantic_expansion/slots/phrase_scoring_3arm.py` (`SCORING_VERSION = "3.0"`). Plan: `experiments/phrase-isolation.json`. Contract `2.9`, development seeds `2120–2122`. **Krea 2 Turbo only** (no Raw GPU work; max `54` images, max `600 s` cumulative GPU wall-clock, `limit_seconds = 540`). No training, no downloads, no reserved categories read.

## 1. Scientific Question

Separate three mechanisms behind the `krea2-phrase-fresh` gain:
1. **Semantic selection + perturbation** (`pool` minus `neutral`).
2. **Non-specific token insertion / conditioning variation** (`neutral` minus `plain`).
3. **End-to-end replication** (`pool` minus `plain`).

Keep the training-free reference completely unchanged (stored instruction-prefix rows, temperature `2.0`, probability gate `0.01`, iterative exclusion, `batch_size = 1`, open marked phrase, comma-appended, full contextual encoding). Do **not** apply greedy `k=0` or log-probability filtering.

## 2. Fresh Concepts (Independent Openness Screen)

36 unused non-reserved categories sampled deterministically (`order_seed = 20261228`, spread across 36 domains, excluding all 25 reserved categories and all categories used in prior image/choice tests). Screened by an independent openness rater ([breadth.jsonl](../../results/krea2-phrase-isolation/breadth.jsonl)). Six `open: true` concepts from six distinct domains (no domain overlap with `krea2-phrase-fresh`), balancing 3 straightforward and 3 relational placement scenes:

| Prompt | Phrase | Placement type | Pool positions (`s % 8`) |
|---|---|---|---|
| `p0` | a hair styling tool | straightforward (`on the counter`) | `1, 2, 3` |
| `p1` | a cargo or working ship | relational (`left of red buoy`) | `4, 5, 6` |
| `p2` | a baby animal | straightforward (`on the grass`) | `0, 1, 2` |
| `p3` | a holiday decoration | relational (`right of two white candles`) | `6, 7, 0` |
| `p4` | an old-fashioned toy | straightforward (`on the blue rug`) | `3, 4, 5` |
| `p5` | a coin-operated machine | relational (`left of wooden bench`) | `7, 0, 1` |

## 3. Arms and Variable Neutral Control

| Arm | Conditioning at marked `phrase` | Images |
|---|---|---:|
| `plain` | Unchanged prompt | 18 |
| `neutral` | `… phrase, <neutral>, …` using draw-specific disjoint state-neutral bank `NEUTRAL_BANK[draw]` matching `len(cand_ids)` as closely as possible (`|Δtok|` minimized) | 18 |
| `pool` | `… phrase, <candidate>, …` using exact unmodified `krea2-phrase-fresh` pool (`k = s % 8`) | 18 |

- `NEUTRAL_BANK` holds three disjoint families (draws 1, 2, 3; 24 entries each, with 4 distinct phrases per draw at lengths `2..5` tokens) with zero specificity, rarity, diversity, emphasis, identity, posture, or open/full-view cues (`"there"`, `"in view"`, `"as seen"`, `"which is right there"`, etc.), verified with the local Qwen3-VL tokenizer over lengths `1..8`.
- **Interpretation limit:** Neutral English text still carries mild contextual meaning (deixis, visibility, or proximity); it controls token insertion, spacing, punctuation, and draw-to-draw variation, not pure zero-meaning positional shifting.

## 4. Candidate Logging and Timing

- Retain all 48 candidates with token IDs, `token_log_probs`, `content_token_log_probs`, `log chance`, `strongest first token`, `excluded`, `duplicate_of_position`, `unfinished`, and `seconds`.
- Record `DualClock` (`monotonic_s`, `epoch_s`, `clock_gap_s`), per-image CUDA event `denoise_ms` and `decode_save_gpu_ms`, `records_append_ms`, WSL `host.txt`, and external Windows host timestamps in parallel to separate WSL vs Windows pauses from code overhead.
- Run reverse-order empty-memory `repeat.json` across **all 6 prompts** inside the `540 s` limit (17 s reserved inside `draw_images`).

## 5. Frozen Decision Rules (Scorer v3.0, Two Isolated Blind Raters)

- Primary endpoint per contrast (`pool−neutral`, `neutral−plain`, `pool−plain`), evaluated on complete matched triplets: distinct valid visual kinds per prompt with all 4 protected conditions kept.
- Contrast verdict `works`: `sum(diff) >= 3`, `prompts_up >= 3`, `prompts_down <= 1`, and `conditions_lost < 3` (relative to the baseline arm of that contrast). `partly`: `sum(diff) > 0` without full rule. `no gain`: `sum(diff) <= 0`.
- Mechanism classification: `semantic_selection_adds_beyond_neutral` (`pool_vs_neutral == works`), `neutral_accounts_for_joint_gain` (`pool_vs_plain == works` and `neutral_vs_plain == works`), `mixed_or_inconclusive_between_pool_and_neutral`, or `no_clear_joint_gain`.
- Selection (all 18 scheduled choices): `>= 12` valid and `>= 12` distinct valid visual kinds within prompts.
- Rendering: exact `Fraction(2, 3)` (pass `>= 2/3`, fail `< 1/2`, unclear between).
- All blind labels (2 isolated image raters, 2 isolated position-blind candidate raters, Pass 1 before Pass 2, shuffled 54-image archive) committed and hashed to PR #5 before opening `key.json`.
- Missing non-fallback samples stay explicit and bounded (`bounds_if_incomplete`), never silently skipped.

## Added after the result

Section 3 states that the neutral bank holds no cues such as "there" or "in view". The bank does contain "there", "in view", "in sight", "as seen" and "right here". The protocol also gives no rule for taking six of the open concepts. Both points are assessed in the [review](../reviews/phrase-tests-review.md).
