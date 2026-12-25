"""Exploratory: are the values of mixed rows better than the encoder's strongest-token loop on the same seeds? Run: PYTHONPATH=. python results/krea2-encoder-recurrence/mixing.py"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from semantic_expansion.slots import encoder_recurrence as m
from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import relations

HERE = Path(__file__).parent
load = lambda folder, n: json.loads((folder / n).read_text("utf-8"))  # noqa: E731
codes, lengths, said = load(HERE, "read.json"), load(HERE, "lengths.json"), load(HERE, "said.json")
names, by = load(m.before.FOLDER, "kinds.json"), {r["category"]: r for r in load(m.before.FOLDER, "seeded.json")}
valid, size = m.label_of(HERE, relations.load(relations.ENTRIES)), 33
out = {}
for form in ("T = 1", "T = 1.5"):
    arms = [m.EXACT, f"{m.HARD}, {m.OWN}", f"{form}, only its strongest tokens, {m.OWN}", f"{form}, {m.OWN}"]
    got = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for n, c in enumerate(sorted(map(int, codes))):
        r, e = by[c], codes[str(c)]
        kind = [valid(c, a, k) for (a, _), k in zip(r["answers"], r["kinds"])]
        for i in range(1, size):
            spot = n * size + i
            mix = lengths["effective tokens of the first row"][form][spot]
            same = m.choice.plain(said[form][spot]) == m.choice.plain(said[m.HARD][spot])
            sets = ["all seeds", "first row mixes " + ("under 4" if mix < 4 else "4 to 20" if mix < 20 else "over 20"), "strongest tokens " + ("equal the written answer" if same else "differ from the written answer")]
            sure = r["answers"][i][1] >= 0.5 and m.choice.plain(r["answers"][i][0]) != m.choice.plain(r["answers"][0][0])
            if sure:
                sets.append("changed confident, first row mixes " + ("under 4" if mix < 4 else "4 or more"))
            for a in arms:
                near, clear = e[a]["nearest"][i], e[a]["ratio"][i] <= 0.75
                good = valid(c, names[near], near)[0] == "V"
                own = kind[i][0] == "V" and kind[i][1] is not None
                for g in sets:
                    got[g][a][c].append((good, good and clear, near == kind[i][1] if own else None, near == kind[i][1] and clear if own else None))
    out[form] = {}
    for g, d in got.items():
        out[form][g] = {}
        for a, v in d.items():
            f = lambda j: sites.interval([float(np.mean(x)) for x in ([y[j] for y in rows if y[j] is not None] for rows in v.values()) if x])  # noqa: B023, E731
            out[form][g][a] = {"nearest kind valid": f(0), "valid and clear": f(1), "exact": f(2), "exact and clear": f(3), "seeds": sum(map(len, v.values()))}
(HERE / "mixing.json").write_text(json.dumps(out, indent=1) + "\n", "utf-8")
for t, d in out.items():
    for g, x in d.items():
        print(t, "|", g)
        for a, y in x.items():
            print("   ", a.ljust(50), *(f"{k}: " + " ".join(f"{z:.2f}" for z in v[:3]) + f" ({v[-1]})" if isinstance(v, (list, tuple)) else f"{k} {v}" for k, v in y.items()))

# Paired over categories, not tied to the written answer: valid nearest kinds and their variety over 32 seeds, and the soft row against its own strongest tokens where these differ from the written answer.
pairs = {}
for form in ("T = 0.25", "T = 1", "T = 1.5"):
    soft, top, hard = f"{form}, {m.OWN}", f"{form}, only its strongest tokens, {m.OWN}", f"{m.HARD}, {m.OWN}"
    gain = defaultdict(list)
    for n, c in enumerate(sorted(map(int, codes))):
        e = codes[str(c)]
        good = {a: [valid(c, names[k], k)[0] == "V" for k in e[a]["nearest"]] for a in (soft, top, hard)}
        kinds = {a: {valid(c, names[k], k)[1] for k, g in zip(e[a]["nearest"][1:], good[a][1:]) if g} for a in good}
        clear = {a: {valid(c, names[k], k)[1] for k, g, q in zip(e[a]["nearest"][1:], good[a][1:], e[a]["ratio"][1:]) if g and q <= 0.75} for a in good}
        other = [i for i in range(1, size) if m.choice.plain(said[form][n * size + i]) != m.choice.plain(said[m.HARD][n * size + i])]
        gain["valid share minus strongest-token loop"].append(np.mean(good[soft][1:]) - np.mean(good[hard][1:]))
        gain["different valid kinds minus strongest-token loop"].append(len(kinds[soft]) - len(kinds[hard]))
        gain["different valid and clear kinds minus strongest-token loop"].append(len(clear[soft]) - len(clear[hard]))
        gain["different valid kinds that the strongest-token loop never gives"].append(len(kinds[soft] - kinds[hard]))
        gain["valid share minus its own strongest tokens"].append(np.mean(good[soft][1:]) - np.mean(good[top][1:]))
        if other:
            gain["valid share minus its own strongest tokens, where these differ from the written answer"].append(np.mean([good[soft][i] for i in other]) - np.mean([good[top][i] for i in other]))
    pairs[form] = {k: sites.interval([float(x) for x in v]) for k, v in gain.items()}
out["paired over categories"] = pairs
(HERE / "mixing.json").write_text(json.dumps(out, indent=1) + "\n", "utf-8")
print(json.dumps(pairs, indent=1))
