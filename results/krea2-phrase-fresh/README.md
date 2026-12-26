# krea2-phrase-fresh artifacts

Run: `krea2-phrase-fresh.turbo` (commit `70f8348cd323f0b795c255fd62043d57f65e5fb8`, `code_dirty: false`, 35/36 images, `257.3 s` / `262 s`, peak `41.25 GB`).
Report: [`docs/results/krea2-phrase-fresh.md`](../../docs/results/krea2-phrase-fresh.md).
Mechanism, filtering & timing audit: [`docs/results/krea2-phrase-fresh-mechanism-audit.md`](../../docs/results/krea2-phrase-fresh-mechanism-audit.md).
ComfyUI paper design (revised): [`docs/architecture/comfyui-integration-design.md`](../../docs/architecture/comfyui-integration-design.md).
Next proposed experiment (not run): [`docs/experiments/krea2-phrase-isolation.md`](../../docs/experiments/krea2-phrase-isolation.md).

## Contents

- Pre-run selection: `breadth.jsonl`, `concepts.jsonl`
- Locked blind labels (committed before opening `key.json`): `blind-answers.jsonl` (`20c4daf`), `answer-labels-{a,b}.jsonl` (`20c4daf`), `rater-{a,b}-pass-1.jsonl` (`20c4daf`), `rater-{a,b}-pass-2.jsonl` (`a0544a9`)
- Run records (no bulk PNGs): `manifest.json`, `images.jsonl`, `choices.json`, `key.json`, `key.sha256`, `timing.json`, `memory.json`, `repeat.json`
- Scoring & audit: `score.json`, `score-second.json` (unmodified `phrase_fresh.score`), `sensitivity.py`, `sensitivity-{a,b}.json` (all-18 selection, 17 matched pairs, missing-image bounds, threshold diagnostics), `sheet.jpg`

## Continuation notes

- Local WSL run dir (35 original PNGs + logs): `/home/toor/semantic-expansion-runs/phrase-fresh/runs/krea2-phrase-fresh.turbo`
- Local Windows blind export zip (`sha256: 120b9de1acd031f00b40241770d35827bb372ee9efe2dedc17585d47f69040c3`): `export/krea2-phrase-fresh-blind.zip`
- No missing image was generated (GPU approval exhausted); `p5.pool3` is verified as a genuine timeout stop (`0/18` fallbacks).
- Frozen `experiments/phrase-fresh.json` and `semantic_expansion/slots/phrase_fresh.py` are unmodified.
- Next experiment (Turbo-only; Raw parity removed from active roadmap): [`docs/experiments/krea2-phrase-isolation.md`](../../docs/experiments/krea2-phrase-isolation.md) isolates `plain` vs variable length-matched `neutral` insertion vs unmodified `pool` of 8 across six fresh open concepts, with `token_log_probs`, `DualClock`/host timing, and full `repeat.json` verification. Candidate filtering (`greedy k=0` / token-level scores) is deferred to a separate test.
