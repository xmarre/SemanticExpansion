"""Exploratory: pairs in which both paths made the same choice for the same diffusion seed, so that only the closed phrase differs. Run: ``python results/krea2-phrase-ladder/pairs.py``."""

import json
from pathlib import Path

HERE = Path(__file__).parent
load = lambda p: json.loads(p.read_text("utf-8"))

old, new, out = load(HERE.parent / "krea2-phrase-images" / "choices.json")["prompts"], load(HERE / "choices.json")["prompts"], {}
for rater, name in (("first", "score.json"), ("second", "score-second.json")):
    got, rows = load(HERE / name), []
    for p in new:
        for i, (a, b) in enumerate(zip(old[p]["draws"], new[p]["draws"]), 1):
            if a["ids"] == b["ids"]:
                x, y = got["appended"]["images"][f"p{p}.appended{i}"], got["ladder"]["images"][f"p{p}.ladder{i}"]
                rows.append({"prompt": p, "draw": i, "choice": b["answer"], **{f"{arm}, {k}": v[k] for arm, v in (("phrase open", x), ("phrase closed", y)) for k in ("kind", "in_category", "answer recognizable", "conditions kept")}})
    out[f"{rater} rater"] = rows
(HERE / "pairs.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", "utf-8")
if __name__ == "__main__":
    for r, rows in out.items():
        for x in rows:
            print(r, *x.values(), sep=" | ")
