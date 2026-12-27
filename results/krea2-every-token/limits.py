"""Exploratory, after the verdict: agreement of the raters, where the choice stays narrow, other signals for an open prompt. Saved files only.

Run: PYTHONPATH=. python results/krea2-every-token/limits.py
"""

import json
from pathlib import Path

import numpy as np

from semantic_expansion.slots import every_token as m
from semantic_expansion.slots import first_choice as last

HERE = Path(__file__).parent
load = lambda n: json.loads((HERE / n).read_text("utf-8"))
lines = lambda n: [json.loads(x) for x in (HERE / n).read_text("utf-8").splitlines()]
got, plan, score = load("answers.json"), json.loads(m.PLAN.read_text()), load("score.json")
label = last.read_labels(lines("labels-evaluation.jsonl"), lines("blind-evaluation.jsonl"))
second = last.read_labels(lines("labels-second.jsonl"), lines("blind-second.jsonl"))
out: dict = {}

same, valid, pairs = [], [], []
for k, own in second.items():
    mine = label[k]
    same += [own[a][0] == mine[a][0] for a in own]
    valid += [(own[a][0] == "V") == (mine[a][0] == "V") for a in own]
    both = [a for a in own if own[a][0] == mine[a][0] == "V"]
    pairs += [(own[a][2] == own[b][2]) == (mine[a][2] == mine[b][2]) for i, a in enumerate(both) for b in both[:i]]
part = [k for k in second if got[k]["part"] == m.UNSEEN]
view = lambda x, a: [round(float(np.mean([m.read_of(got[k], x[k], got[k]["arms"][a][:16], m.text(got[k], got[k]["arms"][m.STRONGEST][0]))[q] for k in part])), 3) for q in (last.MAIN, "valid")]
out["raters"] = {"prompts": len(second), "answers": len(same), "same letter": round(np.mean(same), 3), "same on valid or not": round(np.mean(valid), 3), "same on whether two valid answers look alike": round(np.mean(pairs), 3), "categories": len(part), "kinds and validity, first and second rater": {a: [view(label, a), view(second, a)] for a in plan["arms"]}}

arm = "every token, T 2"
wide = {k: score["by category"][k][arm][last.MAIN] for k in score["by category"]}
out["effective kinds by category"] = {"at most 1.5": sum(v <= 1.5 for v in wide.values()), "1.5 to 3": sum(1.5 < v <= 3 for v in wide.values()), "3 to 5": sum(3 < v <= 5 for v in wide.values()), "over 5": sum(v > 5 for v in wide.values())}

# How probable is the default, and does that tell open from fixed prompts?
top = {k: r["answers"][r["arms"][m.STRONGEST][0]]["log chance"] if r["arms"][m.STRONGEST][0] >= 0 else -9.0 for k, r in got.items()}
narrow = [k for k in wide if wide[k] <= 1.5]
out["probability of the strongest answer, median"] = {"narrow categories": round(float(np.exp(np.median([top[k] for k in narrow]))), 3), "other categories": round(float(np.exp(np.median([top[k] for k in wide if k not in narrow]))), 3), "fixed prompts": round(float(np.exp(np.median([top[k] for k, r in got.items() if r["part"] == m.FIXED]))), 3)}
open_, fixed = ([k for k, r in got.items() if r["part"] in p] for p in ((m.UNSEEN, m.OPEN), (m.FIXED,)))
inside = lambda k: any(set(last.words(got[k]["prompt"]).split()) & set(last.words(got[k]["answers"][j]["text"]).split()) for j in got[k]["arms"][m.STRONGEST] if j >= 0)
out["separation of open and fixed prompts"] = {"question": m.separation([got[k]["expandable"] for k in open_], [got[k]["expandable"] for k in fixed]), "low probability of the strongest answer": m.separation([-top[k] for k in open_], [-top[k] for k in fixed]), "strongest answer repeats a word of the prompt, fixed and open": [round(float(np.mean([inside(k) for k in p])), 3) for p in (fixed, open_)]}
out["mean of the question about openness"] = {p: round(float(np.mean([r["expandable"] for r in got.values() if r["part"] == p])), 2) for p in m.PARTS}
(HERE / "limits.json").write_text(json.dumps(out, indent=1) + "\n", "utf-8")
print(json.dumps(out))
