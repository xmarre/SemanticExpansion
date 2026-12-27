"""Exploratory, after the verdict: what limits the first token, and how far the labels agree. Saved files only.

Run: PYTHONPATH=. python results/krea2-first-choice/reach.py
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import first_choice as m

HERE = Path(__file__).parent
load = lambda n: json.loads((HERE / n).read_text("utf-8"))
lines = lambda n: [json.loads(x) for x in (HERE / n).read_text("utf-8").splitlines()]
got, first, plan = load("answers.json"), np.load(HERE / "first.npz"), json.loads(m.PLAN.read_text())
label = m.read_labels(lines("labels.jsonl"), lines("blind.jsonl"))
unseen = [k for k, r in got.items() if r["part"] == m.UNSEEN]
out: dict = {}

# The two raters
second = m.read_labels(lines("labels-second.jsonl"), lines("blind-second.jsonl"))
same, valid, pairs = [], [], []
for k, own in second.items():
    mine = label[k]
    same += [own[a][0] == mine[a][0] for a in own]
    valid += [(own[a][0] == "V") == (mine[a][0] == "V") for a in own]
    both = [a for a in own if own[a][0] == mine[a][0] == "V"]
    pairs += [(own[a][2] == own[b][2]) == (mine[a][2] == mine[b][2]) for i, a in enumerate(both) for b in both[:i]]
out["raters"] = {"prompts": len(second), "answers": len(same), "same letter": round(np.mean(same), 3), "same on valid or not": round(np.mean(valid), 3), "same on whether two valid answers look alike": round(np.mean(pairs), 3)}
part = [k for k in second if got[k]["part"] in (m.UNSEEN, m.DEVELOPMENT)]
arms = list(plan["arms"])
out["both raters on the same categories"] = {"categories": len(part)} | {a: {n: [round(np.mean([m.values(got[k]["arms"][a]["answers"], got[k]["default"], x[k], got[k]["arms"][a]["rank"])[q] for k in part]), 3) for q in (m.MAIN, "valid")] for n, x in (("first", label), ("second", second))} for a in arms}

# The gate, and the exact distribution of sampling where completions are known
rows, table = defaultdict(list), defaultdict(lambda: defaultdict(list))
for k in unseen:
    r, log, token = got[k], first[f"{k}/log"], first[f"{k}/token"]
    known = {}
    for a, v in r["arms"].items():
        known |= {t: m.words(x) for t, x in zip(v["first"], v.get("behind the unchanged request", v["answers"]))}
    inside = log >= log[0] + np.log(plan["gate"])
    log, token = log[inside], token[inside]
    has = np.array([t in known and known[t] in label[k] for t in token.tolist()])
    p = np.exp(log)
    rows["tokens inside the gate"].append(int(inside.sum()))
    rows["share of the probability inside the gate with a labeled completion"].append(p[has].sum() / p.sum())
    rows["probability of the strongest token"].append(p[0])
    kinds = defaultdict(set)
    for v in r["arms"].values():
        for a, t in zip(v["answers"], v["first"]):
            x = label[k].get(m.words(a))
            if x and x[0] == "V":
                kinds[x[2]].add(t)
    rows["different valid visual kinds in all arms together"].append(len(kinds))
    behind = defaultdict(set)
    for x, ts in kinds.items():
        for t in ts:
            behind[t].add(x)
    rows["of these, kinds that share a first token with another kind"].append(sum(any(len(behind[t]) > 1 for t in ts) for ts in kinds.values()) / max(len(kinds), 1))
    lone = {label[k][known[t]][2] for t in token[has].tolist() if label[k][known[t]][0] == "V"}
    rows["of these, reached by a gated first token and the unchanged completion"].append(len(lone & set(kinds)) / max(len(kinds), 1))
    for name, heat in (("T 1", 1), ("T 1.5", 1.5), ("T 2", 2), ("T 3", 3), ("all gated tokens alike", 1e6)):
        q = np.exp((log[has] - log[0]) / heat)
        q /= q.sum()
        mass = defaultdict(float)
        for t, v in zip(token[has].tolist(), q):
            x = label[k][known[t]]
            if x[0] == "V":
                mass[x[2]] += v
        total = sum(mass.values())
        w = np.array(list(mass.values())) / total if total else np.array([1.0])
        table[name]["effective valid visual kinds, no limit of seeds"].append(float(np.exp(-(w * np.log(w)).sum())) if total else 0.0)
        table[name]["valid"].append(total)
        table[name]["expected different valid visual kinds in 16 seeds"].append(sum(1 - (1 - v) ** 16 for v in mass.values()))
        # Seeds that divide the distribution evenly, instead of independent ones
        table[name]["the same with 16 evenly spread seeds"].append(float(np.mean([len({label[k][known[t]][2] for t in token[has][np.minimum(np.searchsorted(np.cumsum(q), (np.arange(16) + u) / 16), has.sum() - 1)].tolist() if label[k][known[t]][0] == "V"}) for u in (np.arange(20) + 0.5) / 20])))
out["unseen categories, means"] = {k: sites.interval(v) for k, v in rows.items()}
out["unseen categories, medians"] = {k: round(float(np.median(v)), 3) for k, v in rows.items()}
out["exact sampling inside the gate, labeled completions only"] = {k: {n: sites.interval(v) for n, v in x.items()} for k, x in table.items()}
(HERE / "reach.json").write_text(json.dumps(out, indent=1) + "\n", "utf-8")
print(json.dumps(out, indent=1))
