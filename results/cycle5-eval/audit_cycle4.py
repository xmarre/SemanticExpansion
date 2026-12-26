"""Replay the published Cycle 4 candidate decisions without a model or image generation."""
import json
from pathlib import Path


def select(attempts, field):
    return next((a for a in attempts if a[field] >= 0),
                max(attempts, key=lambda a: a[field]))


def main():
    source = Path(__file__).resolve().parents[1] / "cycle4-eval" / "stage1_raw.jsonl"
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = {(r["pid"], r["seed"]) for r in rows}
    assert len(rows) == len(keys) == 160
    assert keys == {(p, s) for p in range(10) for s in range(16)}
    changes = []
    first = {}
    flips = []
    for row in sorted(rows, key=lambda r: (r["pid"], r["seed"])):
        p, s = row["pid"], row["seed"]
        attempts = row["fam_t2"]
        selected = select(attempts, "cm_cached")
        if selected["text"] != attempts[0]["text"]:
            changes.append((p, s))
            if s < 8:
                first.setdefault(p, s)
        # Later cm values copy cm_cached. Only count observed sign differences.
        for a in attempts:
            if (a["cm"] >= 0) != (a["cm_cached"] >= 0):
                flips.append((p, s, a["text"], a["cm_cached"], a["cm"]))
    exposed = [(p, s) for p, s in keys if s % 8 > first.get(p, 8)]
    print("Cached-policy changes, seeds 0-7 / 0-15:", sum(s < 8 for _, s in changes), len(changes))
    print("Observed score sign differences (prompt, seed, answer, cached, full):", flips)
    print("First changed pool slots:", first)
    print("Later positions exposed to changed exclusions, seeds 0-7 / 0-15:",
          sum(s < 8 for _, s in exposed), len(exposed))


if __name__ == "__main__":
    main()
