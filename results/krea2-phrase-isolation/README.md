# krea2-phrase-isolation artifacts

Run: `krea2-phrase-isolation.turbo` (exact commit `1071fdcd407479ba83d13f05d3b4ff1d0a21c3c8`, `code_dirty: false`, contract `2.9`, Krea 2 Turbo only, **54/54 images**, `395.6 s` WSL wall / `395.5 s` Windows host wall, peak `41.85 GB`, `repeat.json`: `6/6 True`).
Report: [`docs/results/krea2-phrase-isolation.md`](../../docs/results/krea2-phrase-isolation.md).
ComfyUI integration reference: `semantic_expansion/comfyui_ref/` (`tests/test_comfyui_ref.py`) and [`docs/architecture/comfyui-integration-design.md`](../../docs/architecture/comfyui-integration-design.md).

## Contents

- Pre-run concept selection & openness screen: `concepts.jsonl`, `breadth.jsonl`
- Locked blind labels (pushed before opening `key.json`): `blind-answers.jsonl` (`1ee15dd`), `answer-labels-{a,b}.jsonl` (`1ee15dd`), `rater-{a,b}-pass-1.jsonl` (`1ee15dd`), `rater-{a,b}-pass-2.jsonl` (`28382ed`)
- Run records (no bulk PNGs): `manifest.json`, `images.jsonl`, `choices.json`, `key.json`, `key.sha256`, `timing.json`, `phases.json`, `memory.json`, `repeat.json`
- Clock investigation logs: `host.txt` (WSL `0.5 s` poll), `win_host.txt` (Windows host `0.5 s` poll outside WSL)
- Scorer v3.0 outputs & visual sheet: `score-a.json`, `score-b.json`, `sheet.jpg`

## Verification hashes & cumulative GPU ledger

- `key.sha256`: `24e475592ab0579ee83fbd565f2574e70de6892d4b03050c5f6fe40b96cf6e86`
- Blind export zip (`export/krea2-phrase-isolation-blind.zip`, sha256): `874917e4f912accb9c04acdadb4d6469f0629995ef9ddf1ae257dff81ffa649b`
- WSL run dir (54 original PNGs + logs): `/home/toor/semantic-expansion-runs/phrase-isolation/runs/krea2-phrase-isolation.turbo`
- WSL clean checkout used for exact `code_commit`: `/home/toor/semantic-expansion-runs/phrase-isolation/checkout`
- Attempt 1 (PowerShell locale comma in `--started`, `argparse` exit 2 before `torch` import): `0.0 s` GPU (`3.6 s` host wall)
- Attempt 2 (`gitdir:` Windows path inside WSL failed `manifest()` after model load; archived at `/home/toor/semantic-expansion-runs/phrase-isolation/attempt1-gitdir-error`): `25.4 s` WSL wall (`25.2 s` Windows wall)
- Attempt 3 (completed `54/54` images): `395.6 s` WSL wall (`395.5 s` Windows wall)
- **Cumulative GPU wall-clock:** **`421.0 s` / `600 s` authorized** (`179.0 s` remaining unused; no Raw GPU work executed).

## Concise handoff for Claude

- Headline: `pool` vs `plain` **`works` (+8/+8)**; `neutral` vs `plain` **`partly` (+2/+3)** with **`+8/-0` `place` rescue (`p = 0.0039`)** and **0 diversity gain (`13/18` identical to `plain`)**; `pool` vs `neutral` **`works` (+6 A) / `partly` (+5 B)** (`+8/+7` conditions-ignored, `5/6` prompts up), with **`8/9` A / `9/9` B direct `V+transmitted`**.
- New defects uncovered: `4/48` soft-exclusion repeats (`Bulk carrier` ×3, `Coin-operated laundry chute` ×2) and `1/48` `<unfinished>` (`'Baby badger (but you said not to'`). Per-token `min_token_lp` (`0.771/0.779`) and `sum_lp` (`0.756/0.819`) beat `first_token_lp` (`0.518/0.573`), but still overlap valid/invalid entries; opt-in `reject_duplicates=True` is implemented in `semantic_expansion/comfyui_ref/resolver.py`.
- Timing resolved: WSL2 `CLOCK_MONOTONIC` ticks **`2.87%` slow** vs Windows host (`0` jumps) and GPU CUDA events (`343.63 s` vs `CLOCK_REALTIME` `343.77 s` vs `CLOCK_MONOTONIC` `334.06 s`).
- Production target is **Krea 2 Turbo only**; Raw testing is removed from active roadmap. Production `~/ComfyUI` was NOT modified.
- Note on locked labels: `img027`, `img053` (A) and `img040` (B) contain string `"null"` on `valid: false` `p2` hybrid rows; zero scoring impact.
