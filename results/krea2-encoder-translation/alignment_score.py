"""Values of the exploratory fits of ``alignment.py`` with the letters and rules of the fixed judgment. CPU."""

import json
from pathlib import Path

import numpy as np

from semantic_expansion.slots import encoder_translation as t
from semantic_expansion.slots import relations

HERE = Path(__file__).parent
KEEP = ("two choices, both followed", "alternative, exact kind", "alternative, among the first five", "alternative, nearer to it than to the original", "original kept, exact kind", "all seeds, nearest kind valid", "all seeds, different valid nearest kinds", "different valid answers translated")


def main() -> None:
    plan, entries = json.loads(t.PLAN.read_text("utf-8")), relations.load(relations.ENTRIES)
    notes, extra = (json.loads((HERE / n).read_text("utf-8")) for n in ("seeded.json", "alignment.json"))
    near = dict(np.load(HERE / "near.npz")) | dict(np.load(HERE / "alignment.npz"))
    valid, names, out = t.reader_of(HERE, entries), json.loads((HERE / "kinds.json").read_text("utf-8")), {}
    notes = [r for r in notes if r["part"] == t.UNSEEN]
    arms = list(extra["about"]["fits"])
    for r in notes:
        r["codes"] |= extra["codes"][str(r["category"])]
    for a in arms:
        found = t.judge_seeded(notes, near, names, plan, a, valid)
        value, gap = found["values, last number: categories"], found["differences of the main fit"]
        out[a] = {"values": {n: value[a][n] for n in KEEP}, "random pairing": value["shuffled"][KEEP[0]], "above random pairing": gap["shuffled"][KEEP[0]], "alternative, exact kind, above the unchanged answer": gap["unchanged answer"][KEEP[1]]}
    (HERE / "alignment-score.json").write_text(json.dumps(out, indent=1) + "\n", "utf-8")
    for a, v in out.items():
        print(a, json.dumps(v))


if __name__ == "__main__":
    main()
