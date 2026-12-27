"""Values of the exploratory codes of ``sharpen.py``, with the functions of the fixed judgment. The gain is chosen on training categories outside the fit."""

import json

import numpy as np

from semantic_expansion.slots import encoder_decisions as decisions
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots import relations

HERE = decisions.FOLDER
NAMES = ("two choices, both followed", "alternative, exact kind", "alternative, among the first five", "all seeds, nearest kind valid", "different valid answers translated", "all seeds, valid and clear")


def main():
    load = lambda folder, n: json.loads((folder / n).read_text("utf-8"))  # noqa: E731
    entries, names, old, new = relations.load(relations.ENTRIES), load(before.FOLDER, "kinds.json"), load(before.FOLDER, "seeded.json"), load(HERE, "sharpen-codes.json")
    old_plan, near, valid, out = json.loads(before.PLAN.read_text("utf-8")), dict(np.load(before.FOLDER / "near.npz")) | dict(np.load(HERE / "sharpen.npz")), decisions.label_of(HERE, entries), {}
    notes = [{**r, "codes": {a: r["codes"][a] for a in (*decisions.OLD, before.ANCHOR)} | new[str(r["category"])]} for r in old if str(r["category"]) in new]
    arms = list(next(iter(new.values())))
    for part in (before.HELD, before.UNSEEN):
        own = [r for r in notes if r["part"] == part]
        found = before.judge_seeded(own, near, names, old_plan, arms[0], valid)["values, last number: categories"]
        extra = decisions.detail(own, near, {}, valid, set(), names, old_plan)["values, last number: categories"]
        out[part] = {a: {n: found[a][n] for n in NAMES if n in found[a]} | {"direction between two choices": extra[a]["direction between two choices"], "nearest kinds without a letter": round(float(np.mean([valid(r["category"], names[k], k)[0] == "?" for r in own for k in new[str(r["category"])][a]["nearest"]])), 3)} for a in arms}
    (HERE / "sharpen-score.json").write_text(json.dumps(out, indent=1) + "\n", "utf-8")
    for part, v in out.items():
        print(part)
        for a, x in v.items():
            print(f"  {a:62s}", *(f"{z[0]:.2f}" if isinstance(z, list) else z for z in x.values()))


main()
