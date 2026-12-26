"""Exploratory readings of the stored rows test, made after the labels were open. Run from the repository root with ``PYTHONPATH=.``."""

import json
from pathlib import Path

import numpy as np

from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import preference_shift as shift
from semantic_expansion.slots import stored_rows as m

HERE = Path(__file__).parent
load = lambda n: json.loads((HERE / n).read_text("utf-8"))
lines = lambda n: [json.loads(x) for x in (HERE / n).read_text("utf-8").splitlines() if x.strip()]
got, score = load("answers.json"), load("score.json")
label, second = last.read_labels(lines("labels.jsonl"), lines("blind.jsonl")), last.read_labels(lines("labels-second.jsonl"), lines("blind-second.jsonl"))


def value(k: str, arm: str, own=None) -> dict:
    a, joined = got[k]["arms"], {m.HALF: (m.PLAIN, m.NOT), m.ROWS_HALF: (m.ROWS, m.ROWS_NOT)}
    rows = a[joined[arm][0]][:8] + a[joined[arm][1]][8:] if arm in joined else a[arm]
    return shift.read(rows, got[k]["default"], own or label[k], set(), 0.01)


def gap(a: str, b: str, keys, what: str = last.MAIN, own=None) -> list[float]:
    return sites.interval([value(k, a, own and own[k])[what] - value(k, b, own and own[k])[what] for k in keys])


groups = {p: [k for k, r in got.items() if r["part"] == p] for p in m.PARTS}
narrow = [k for k in groups[m.OPEN] if value(k, m.SECOND)[last.MAIN] <= 1.5]
groups |= {"open, narrow": narrow, "open, not narrow": [k for k in groups[m.OPEN] if k not in narrow]}
both = [(second[k][t], label[k][t]) for k in second for t in second[k]]
sample = [k for k in second if got[k]["part"] == m.OPEN]
pairs = ((m.ROWS, m.PLAIN), (m.ROWS, m.WIDE_HOT), (m.ROWS, m.HOT), (m.ROWS_HALF, m.WIDE_HOT), (m.ROWS_HALF, m.HOT), (m.ROWS_HALF, m.HALF), (m.HALF, m.WIDE_HOT))
out = {
    "pairs, kinds and valid": {f"{a} | {b}": {g: [gap(a, b, v), gap(a, b, v, "valid")] for g, v in groups.items()} for a, b in pairs},
    "means, not narrow, kinds and valid": {a: [round(float(np.mean([value(k, a)[x] for k in groups["open, not narrow"]])), 3) for x in (last.MAIN, "valid")] for a in (m.PLAIN, m.HOT, m.WIDE_HOT, m.ROWS, m.HALF, m.ROWS_HALF)},
    "second rater": {"answers": len(both), "same letter": round(float(np.mean([a[0] == b[0] for a, b in both])), 3), "valid or not": round(float(np.mean([(a[0] == "V") == (b[0] == "V") for a, b in both])), 3), "open categories": len(sample), "kinds and valid, first and second labels": {f"{a} | {b}": [[gap(a, b, sample, x, own) for x in (last.MAIN, "valid")] for own in (label, second)] for a, b in ((m.ROWS, m.PLAIN), (m.ROWS, m.WIDE_HOT), (m.ROWS_HALF, m.HALF), (m.ROWS_HALF, m.PLAIN))}},
    "where another kind dominates with the rows": [[got[k]["prompt"], got[k]["default"], max({a["text"] for a in got[k]["arms"][m.ROWS]}, key=[a["text"] for a in got[k]["arms"][m.ROWS]].count)] for k in groups[m.OPEN] if value(k, m.ROWS)["another kind dominates"]],
}
(HERE / "limits.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", "utf-8")
