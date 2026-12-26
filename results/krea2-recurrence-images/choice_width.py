"""Exploratory: how wide is the encoder's seeded choice over all 132 unseen categories? Saved answers only. Run: PYTHONPATH=. python results/krea2-recurrence-images/choice_width.py"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from semantic_expansion.slots import encoder_recurrence as m
from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import relations

load = lambda folder, n: json.loads((folder / n).read_text("utf-8"))
codes, by = load(m.FOLDER, "read.json"), {r["category"]: r for r in load(m.before.FOLDER, "seeded.json")}
valid, got = m.label_of(m.FOLDER, relations.load(relations.ENTRIES)), {k: [] for k in ("seeds that repeat the unchanged answer", "seeds with a valid answer", "seeds with a valid answer that is not the unchanged one", "different valid answers in 32 seeds", "effective number of valid answers", "two seeds give two different valid answers")}
for c in sorted(map(int, codes)):
    r = by[c]
    said = [(m.choice.plain(a), valid(c, a, k)[0]) for (a, _), k in zip(r["answers"], r["kinds"])]
    base, rest = said[0][0], said[1:]
    good = Counter(a for a, v in rest if v == "V")
    share = np.array(list(good.values())) / max(sum(good.values()), 1)
    n = len(rest)
    pairs = [rest[i][0] != rest[j][0] and rest[i][1] == rest[j][1] == "V" for i in range(n) for j in range(i)]
    for k, v in zip(got, (np.mean([a == base for a, _ in rest]), np.mean([v == "V" for _, v in rest]), np.mean([v == "V" and a != base for a, v in rest]), len(good), float(np.exp(-(share * np.log(share)).sum())) if len(share) else 0.0, np.mean(pairs))):
        got[k].append(float(v))
out = {k: sites.interval(v) for k, v in got.items()}
(Path(__file__).parent / "choice-width.json").write_text(json.dumps(out, indent=1) + "\n", "utf-8")
print(json.dumps(out, indent=1))
