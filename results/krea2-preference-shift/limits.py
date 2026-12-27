"""Exploratory readings of the preference shift test, made after the labels were open. Run from the repository root with ``PYTHONPATH=.``."""

import json
from pathlib import Path

import numpy as np

from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import enumeration, relations
from semantic_expansion.slots import every_token as single
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import preference_shift as m

HERE = Path(__file__).parent
load = lambda p: json.loads(p.read_text("utf-8"))
lines = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()]
got, score, entries = load(HERE / "answers.json"), load(HERE / "score.json"), relations.load(relations.ENTRIES)
labels = lambda f, a, b: last.read_labels(lines(f / a), lines(f / b))
known = [labels(single.FOLDER, "labels-evaluation.jsonl", "blind-evaluation.jsonl"), labels(enumeration.FOLDER, "labels.jsonl", "blind.jsonl"), labels(HERE, "labels.jsonl", "blind.jsonl")]
second = labels(HERE, "labels-second.jsonl", "blind-second.jsonl")
label = {k: known[0][k] | known[1][k] | known[2][k] for k in known[0] if k in got}
unseen = [k for k in label if got[k]["part"] == single.UNSEEN]
narrow = [k for k in unseen if score["by category"][k]["narrow"]]
S, R, O = (f"{x}, after block 23" for x in (m.SHARED, m.RANDOM, m.OWN))
END = f"{m.OWN}, after the last block"


def value(k: str, arm: str, own=None, what: str = last.MAIN) -> float:
    return m.read(got[k]["arms"][arm], got[k]["default"], own or label[k], set(), 0.01)[what]


kinds = {k: {a: value(k, a) for a in (*m.CELLS, S, R, O, END)} for k in unseen}
gap = lambda a, b, keys: sites.interval([kinds[k][a] - kinds[k][b] for k in keys])


def by_domain(a: str, b: str, keys) -> list[float]:
    """Whole domains are drawn, because categories of one domain are related."""
    groups: dict = {}
    for k in keys:
        groups.setdefault(entries[int(k)]["domain"], []).append(kinds[k][a] - kinds[k][b])
    v, g = list(groups.values()), np.random.default_rng(0)
    means = [np.mean(np.concatenate([v[i] for i in g.integers(0, len(v), len(v))])) for _ in range(4000)]
    return [round(float(x), 3) for x in (np.mean(np.concatenate(v)), *np.quantile(means, (0.025, 0.975)))]


order = sorted(unseen, key=lambda k: kinds[k][m.PLAIN] - kinds[k][S])
both = [(k, second[k][t][0], known[2][k][t][0]) for k in second for t in second[k]]
inside = {k: got[k]["default"].lower() in got[k]["prompt"].lower() or last.words(got[k]["default"]) in last.words(got[k]["prompt"]) for k in label}
shared_seen = [k for k in second if k in unseen]
swap = {k: label[k] | second[k] for k in shared_seen}
out = {
    "pairs": {g: {f"{a} - {b}": {"categories drawn": gap(a, b, v), "domains drawn": by_domain(a, b, v)} for a, b in ((m.WIDE, m.PLAIN), (S, m.PLAIN), (S, R), (O, m.PLAIN), (O, S), (END, m.PLAIN), (m.BOTH, m.PLAIN), (m.WIDE, S), (m.BOTH, m.WIDE), (m.OTHER, m.WIDE), (m.BOTH, m.OTHER), (m.BOTH, O), (m.BOTH, END))} for g, v in (("all", unseen), ("narrow", narrow))},
    "default named in the prompt": {"prompts": [got[k]["prompt"] for k in inside if inside[k]], "without them, complete request and shared change against ordinary": [gap(x, m.PLAIN, [k for k in unseen if not inside[k]]) for x in (m.BOTH, S)]},
    "second rater": {"answers": len(both), "same letter": round(float(np.mean([x[1] == x[2] for x in both])), 3), "both valid or both not": round(float(np.mean([(x[1] == "V") == (x[2] == "V") for x in both])), 3), "categories": len(shared_seen), "shared change against ordinary, first and second labels": [sites.interval([value(k, S, own[k]) - value(k, m.PLAIN, own[k]) for k in shared_seen]) for own in (label, swap)], "against random": [sites.interval([value(k, S, own[k]) - value(k, R, own[k]) for k in shared_seen]) for own in (label, swap)]},
    "half and half, effective kinds and valid": {g: [round(float(np.mean([m.read(got[k]["arms"][m.WIDE][:8] + got[k]["arms"][m.BOTH][:8], got[k]["default"], label[k], set(), 0.01)[x] for k in v])), 3) for x in (last.MAIN, "valid")] for g, v in (("all", unseen), ("narrow", narrow))},
    "requests with the default written in them, share of answers that name it anyway": {c: round(float(np.mean([last.words(a["text"]) == last.words(got[k]["default"]) for k in unseen for a in got[k]["arms"][c]])), 3) for c in m.CELLS},
    "largest gains and losses of the shared change": [[got[k]["prompt"], round(kinds[k][m.PLAIN], 2), round(kinds[k][S], 2), round(kinds[k][R], 2)] for k in [*order[:6], *order[-6:]]],
}
(HERE / "limits.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", "utf-8")
