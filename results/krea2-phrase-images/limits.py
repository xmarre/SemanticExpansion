"""Exploratory values beside the fixed ones: where the choices are lost, the answers of 16 seeds, and the cost. Writes ``limits.json``."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from semantic_expansion.slots import first_choice as last

HERE = Path(__file__).parent
load = lambda n: json.loads((HERE / n).read_text("utf-8"))
lines = lambda n: [json.loads(x) for x in (HERE / n).read_text("utf-8").splitlines()]

choices, cost, out = load("choices.json"), load("cost.json"), {}
for rater, name in (("first", "score.json"), ("second", "score-second.json")):
    rows = {k: x for k, x in load(name)["images"].items() if ".expanded" in k}
    valid = {k: x for k, x in rows.items() if x["letter"] == "V"}
    new = {k: x for k, x in valid.items() if x["answer recognizable in the plain image"] != "yes"}
    drawn = {k: x for k, x in new.items() if x["answer recognizable"] == "yes"}
    out[f"choices, {rater} image rater"] = {"all": len(rows), "valid": len(valid), "of them not in the paired plain image": [x["answer"] for x in new.values()], "of them recognizable": [x["answer"] for x in drawn.values()], "of them a clean kind with all conditions": [x["answer"] for x in drawn.values() if x["counts"]]}
for rater, name in (("first", "answer-labels.jsonl"), ("second", "answer-labels-second.jsonl")):
    label, table = last.read_labels(lines(name), lines("blind-answers.jsonl")), {}
    for p, r in choices["prompts"].items():
        for arm, texts in r["all seeds"].items():
            kinds = Counter(x[2] for x in (label[p][last.words(t)] for t in texts if t != last.UNFINISHED) if x[0] == "V")
            table.setdefault(arm, {})[r["phrase"]] = {"valid of 16": sum(kinds.values()), "visual kinds": dict(kinds.most_common())}
    out[f"16 seeds, {rater} answer rater"] = {arm: {"mean valid of 16": float(np.mean([x["valid of 16"] for x in v.values()])), "mean different valid visual kinds": float(np.mean([len(x["visual kinds"]) for x in v.values()])), **v} for arm, v in table.items()}
out["median seconds"] = {k: round(float(np.median(v)), 3) for k, v in cost.items()}
(HERE / "limits.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", "utf-8")
