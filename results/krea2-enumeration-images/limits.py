"""Exploratory readings of the list image test, made after the key was open. Run from the repository root."""

import json
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).parent
SAME = {"non-stick frying pan": "frying pan"}  # one visual kind by the labels of the encoder test
out = {}
for rater, name in (("a", "score.json"), ("b", "score-second.json")):
    got = json.loads((HERE / name).read_text("utf-8"))
    cats: dict = {}
    for r in got["requests"].values():
        kind = SAME.get(r["answer"].lower(), r["answer"].lower()) if r["letter"] == "V" and r["recognizable"] == "yes" else None
        cats.setdefault(r["category"], {"single": [], "list": []})[r["arm"]].append(kind)
    pairs = {c: [len(set(v["single"]) - {None}), sum(len(set(p) - {None}) for p in combinations(v["list"], 2)) / 3] for c, v in cats.items()}
    fixed = {c: [v["two single answers"], v["two list draws, exact mean of all pairs"]] for c, v in got["categories"].items()}
    mean = lambda v: [round(sum(x[i] for x in v) / len(v), 3) for i in (0, 1)]
    out[rater] = {
        "encoder-valid and recognizable, different answers in two draws: single, list": {**{c: [round(x, 3) for x in v] for c, v in pairs.items()}, "mean": mean(list(pairs.values()))},
        "fixed coverage without a running bird": mean([v for c, v in fixed.items() if c != "35"]),
        "wrong choices drawn anyway": [r["answer"] for r in got["requests"].values() if r["letter"] == "C" and r["recognizable"] == "yes"],
    }
rows = [[json.loads(x) for x in (HERE / f"rater-{r}-pass-{k}.jsonl").read_text("utf-8").splitlines()] for k in (1, 2, 3) for r in "ab"]
at = lambda k, *f: {tuple(x[y] for y in f): x for x in k}
share = lambda a, b, field, *f: [sum(at(a, *f)[k][field] == at(b, *f)[k][field] for k in at(a, *f)), len(at(a, *f))]
out["agreement"] = {"valid": share(rows[0], rows[1], "valid", "image_id"), "form": share(rows[0], rows[1], "morphology", "image_id"), "recognizable, all names": share(rows[2], rows[3], "recognizable", "image_id", "name"), "main object against generic": share(rows[4], rows[5], "main_object", "image_id")}
(HERE / "limits.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", "utf-8")
