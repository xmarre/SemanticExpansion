"""Values of the codes of ``variety.py``, with the functions of the judgment."""

import json

import numpy as np

from semantic_expansion.slots import encoder_competition as competition
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots import relations

HERE = competition.FOLDER


def main():
    load = lambda folder, n: json.loads((folder / n).read_text("utf-8"))  # noqa: E731
    entries, names, old, new, seen = relations.load(relations.ENTRIES), load(before.FOLDER, "kinds.json"), load(before.FOLDER, "seeded.json"), load(HERE, "variety-codes.json"), load(HERE, "seen.json")
    # A kind is new here if neither training nor development of the trained arms held it, so it is new for every share
    trained = {tuple(x.split(" ")) for v in seen.values() for x in v}
    notes = [{**r, "codes": new[str(r["category"])]} for r in old if str(r["category"]) in new and r["part"] == before.UNSEEN]
    found = competition.strata(notes, dict(np.load(HERE / "variety.npz")), competition.label_of(HERE, entries), trained, set(), names, load(before.PLAN.parent, before.PLAN.name))
    found.pop("gap")
    (HERE / "variety-score.json").write_text(json.dumps(found, indent=1) + "\n", "utf-8")
    for a, v in found["values, last number: categories"].items():
        print(f"{a:75s}", *(f"{n} {v[n][0]:.3f}" for n in ("both followed, all", "exact, all", "exact, trained", "exact, new", "both followed, new", "direction, new")))


main()
