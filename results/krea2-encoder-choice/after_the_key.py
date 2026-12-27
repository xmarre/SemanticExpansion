"""Exploratory values after the fixed evaluation. Writes ``after-the-key.json`` beside this file. CPU."""

import json
import statistics
from collections import Counter, defaultdict

import numpy as np

from semantic_expansion.slots import encoder_choice as choice
from semantic_expansion.slots import relations

F, plan, entries = choice.FOLDER, json.loads(choice.PLAN.read_text()), relations.load(relations.ENTRIES)
notes, data = json.loads((F / "answers.json").read_text()), np.load(F / "scores.npz")
label = choice.read_labels((F / "blind.txt").read_text().splitlines(), (F / "letters.txt").read_text().splitlines(), entries)
kind_of = {c: i for i, c in ((n, c) for n, part in plan["types"].items() for c in part)}
rows, g = defaultdict(lambda: defaultdict(list)), np.random.default_rng(0)
seen_other = {a: Counter() for a in choice.ARMS}


def drawn(counts, own, size=64):
    """Valid share and different valid kinds in 64 real draws, without the cap on scored answers."""
    all_ = [own.get(choice.plain(t), ("U", t)) if t != "<unfinished>" else ("U", t) for t, n in counts.items() for _ in range(n)]
    many = [len({all_[i] for i in g.permutation(len(all_))[:size] if all_[i][0] == "V"}) for _ in range(200)]
    return statistics.fmean(x[0] == "V" for x in all_), statistics.fmean(many)


for k, r in enumerate(notes):
    if r["level"] != 0.25:
        continue
    c, own = r["category"], label[r["category"]]
    p, kinds = choice.gathered(r, data[f"{k}.log"], label)
    q, _ = choice.gathered(r, data[f"{k}.hot"], label)
    states, ok = np.array(r["states"]), np.array([x[0] == "V" for x in kinds])
    top, base = p[:, :-1].argmax(1), p[0]
    # Does a state taken from a request that names a kind lead to this kind?
    names = [own[choice.plain(n)] for n in entries[c]["names"][: plan["controls"]]]
    at = np.where(states == choice.CONTROL)[0]
    probability = [p[i, kinds.index(n)] if n in kinds else 0.0 for i, n in zip(at, names)]
    before = [base[kinds.index(n)] if n in kinds else 0.0 for n in names]
    v = rows["known answer"]
    v["probability of the named kind"].append(statistics.fmean(probability))
    v["probability of the same kind, unchanged"].append(statistics.fmean(before))
    v["named kind is the highest answer"].append(statistics.fmean(kinds[top[i]] == n for i, n in zip(at, names)))
    v["named kind has at least one half"].append(statistics.fmean(x >= plan["committed"] for x in probability))
    second = np.argsort(base[:-1])[::-1]
    for a in choice.ARMS:
        i = np.where(states == a)[0]
        other = [j for j in top[i] if j != top[0]]
        new = [j for j in other if ok[j]]
        v = rows[a]
        v["valid other highest answers, probability in the unchanged encoder"] += [float(base[j]) for j in new]
        v["valid other highest answers, second or third in the unchanged encoder"] += [bool(j in second[1:3]) for j in new]
        v["valid other highest answers, below 1 in 32 in the unchanged encoder"] += [bool(base[j] < 1 / 32) for j in new]
        v["other highest answer, margin of the unchanged encoder below 0.5"] += [len(other) / len(i)] if base[second[0]] - base[second[1]] < 0.5 else []
        v["other highest answer, margin of the unchanged encoder at least 0.5"] += [len(other) / len(i)] if base[second[0]] - base[second[1]] >= 0.5 else []
        d = choice.described(p[i], kinds, int(top[0]), plan)
        rows[f"{a}, {kind_of[c]}"]["committed valid other answer"].append(d["committed valid other answer"])
        rows[f"{a}, {kind_of[c]}"]["valid share"].append(d["valid share"])
    for source, counts in r["drawn"].items():
        if source != choice.CONTROL:
            valid, many = drawn(counts, own)
            rows[f"drawn: {source}"]["valid share"].append(valid)
            rows[f"drawn: {source}"]["different valid kinds in 64 answers"].append(many)
    for j, h in enumerate(plan["heats"]):
        rows[f"scored at temperature {h}"]["not scored"].append(float(q[j, -1]))
        rows[f"scored at temperature {h}"]["valid share"].append(float(q[j, ok].sum()))
out = {a: {n: [round(statistics.fmean(x), 4), len(x)] for n, x in v.items()} for a, v in rows.items()}


def gap(a, b, n):
    """Mean paired difference over categories with its 95% interval."""
    d = np.subtract(rows[a][n], rows[b][n])
    return [round(float(x), 3) for x in (d.mean(), *np.quantile(d[g.integers(0, len(d), (4000, len(d)))].mean(1), (0.025, 0.975)))]


hot = [f"drawn: {choice.PLAIN}, temperature {t}" for t in plan["hot_draws"]]
out["paired differences of drawn answers"] = {f"{a} - {b}": {n: gap(f"drawn: {a}", b, n) for n in ("valid share", "different valid kinds in 64 answers")} for a in choice.ARMS for b in (f"drawn: {choice.PLAIN}", *hot)}
(F / "after-the-key.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=0).replace("\n", " ").replace("}, ", "}\n"))
