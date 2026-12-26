"""Exploratory: which categories change their answer under a seeded change? Uses saved scores only. Writes ``susceptibility.json``. CPU."""

import json

import numpy as np

from semantic_expansion.slots import encoder_choice as choice
from semantic_expansion.slots import relations, whole_name

F, plan, entries = choice.FOLDER, json.loads(choice.PLAN.read_text()), relations.load(relations.ENTRIES)
notes, data = json.loads((F / "answers.json").read_text()), np.load(F / "scores.npz")
label = choice.read_labels((F / "blind.txt").read_text().splitlines(), (F / "letters.txt").read_text().splitlines(), entries)
kind_of = {c: n for n, part in plan["types"].items() for c in part}
rows = []
for k, r in enumerate(notes):
    if r["level"] != 0.25:
        continue
    p, kinds = choice.gathered(r, data[f"{k}.log"], label)
    ok, base, states = np.array([x[0] == "V" for x in kinds]), p[0], np.array(r["states"])
    order, top = np.sort(base[:-1])[::-1], int(base[:-1].argmax())
    row = {"category": entries[r["category"]]["prompt"], "type": kind_of[r["category"]], "margin": order[0] - order[1], "entropy": float(choice.entropy(base)), "plausible valid alternatives": int((ok & (base >= 0.03) & (np.arange(len(base)) != top)).sum()), "valid share": float(base[ok].sum())}
    each = [choice.described(p[states == a], kinds, top, plan) for a in choice.ARMS]
    for n in ("other highest answer", "valid other highest answer", "committed valid other answer", "different committed valid answers"):
        row[n] = float(np.mean([e[n] for e in each]))
    row["valid share lost"] = row["valid share"] - float(np.mean([e["valid share"] for e in each]))
    row |= {f"strength for 0.25 bits, {a}": r["factor"][a] for a in choice.ARMS}
    # Within a category: does a larger displacement of one seed go with another answer?
    far = np.array(r["first token"]["divergence"])
    changed = np.concatenate([p[states == a][:, :-1].argmax(1) != top for a in choice.ARMS])
    size = np.concatenate([far[states == a] for a in choice.ARMS])
    row["divergence of seeds with another answer"] = float(size[changed].mean()) if changed.any() else None
    row["divergence of seeds with the same answer"] = float(size[~changed].mean()) if (~changed).any() else None
    rows.append(row)
rank = lambda n: whole_name.ranks([x[n] for x in rows])  # noqa: E731
causes = ("margin", "entropy", "plausible valid alternatives", "valid share")
effects = ("other highest answer", "valid other highest answer", "committed valid other answer", "different committed valid answers", "valid share lost", *(f"strength for 0.25 bits, {a}" for a in choice.ARMS))
g = np.random.default_rng(0)


def correlation(a, b):
    x, y = np.array(rank(a)), np.array(rank(b))
    many = [np.corrcoef(x[i], y[i])[0, 1] for i in g.integers(0, len(x), (4000, len(x)))]
    return [round(float(v), 2) for v in (np.corrcoef(x, y)[0, 1], *np.nanquantile(many, (0.025, 0.975)))]


out = {
    "rank correlation over 24 categories": {e: {c: correlation(c, e) for c in causes} for e in effects},
    "by type": {t: {n: round(float(np.mean([x[n] for x in rows if x["type"] == t])), 3) for n in (*causes, *effects)} for t in plan["types"]},
    "strength for 0.25 bits, lowest and highest category": {a: [min(x[f"strength for 0.25 bits, {a}"] for x in rows), max(x[f"strength for 0.25 bits, {a}"] for x in rows)] for a in choice.ARMS},
    "divergence of seeds with another and with the same answer": [round(float(np.mean([x[n] for x in rows if None not in (x["divergence of seeds with another answer"], x["divergence of seeds with the same answer"])])), 3) for n in ("divergence of seeds with another answer", "divergence of seeds with the same answer")],
    "categories": rows,
}
(F / "susceptibility.json").write_text(json.dumps(out, indent=1) + "\n")
del out["categories"]
print(json.dumps(out, indent=0).replace("\n", " ").replace("}, ", "}\n"))
