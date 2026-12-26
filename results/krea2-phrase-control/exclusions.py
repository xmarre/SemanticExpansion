"""Compares rules of exclusion for the marked phrases: 16 seeds each, text only. Run: ``PYTHONPATH=. python results/krea2-phrase-control/exclusions.py``."""

import json
from collections import Counter
from pathlib import Path

from semantic_expansion.slots import first_choice as last

HERE = Path(__file__).parent
BEFORE = HERE.parent / "krea2-phrase-images"
load = lambda p: json.loads(p.read_text("utf-8"))
lines = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines()]
# Kinds of the plain images: visual strings of the answer labels that mean the same look
IMAGE = {"0": ("lantern", "camping lantern"), "1": ("cannon", "field cannon"), "2": ("messenger bag", "briefcase", "laptop bag"), "3": ("wolf spider",), "4": ()}

new, old = load(HERE / "answers.json")["exclusions"], load(BEFORE / "choices.json")["prompts"]


def compare(name: str) -> dict:
    labels, out = {i: dict(v) for i, v in last.read_labels(lines(BEFORE / name), lines(BEFORE / "blind-answers.jsonl")).items()}, {}
    for i, v in last.read_labels(lines(HERE / name), lines(HERE / "blind-answers.jsonl")).items():
        labels[i].update(v)
    for i, p in old.items():
        x, saved = new[p["phrase"]], p["all seeds"]
        depth = x["answers with the ladder"]
        rules = {
            "ordinary request": saved["ordinary, with the picture"],
            "stored rows, nothing excluded": depth["0"],
            "before: ordinary default, odd seeds": saved["this path"],
            "own favorite, odd seeds": [depth[str(s % 2)][s] for s in range(16)],
            "ladder, s mod 4": [depth[str(s % 4)][s] for s in range(16)],
            "earlier answers": x["answers without earlier ones"],
        }
        out[p["phrase"]] = {}
        for rule, answers in rules.items():
            got = [labels[i].get(last.words(a), ("U", "", "", False)) if a != last.UNFINISHED else ("U", "", "", False) for a in answers]
            kinds = Counter(v[2] for v in got if v[0] == "V")
            out[p["phrase"]][rule] = {"valid of 16": sum(kinds.values()), "different valid visual kinds": len(kinds), "different kinds that the plain images do not show": len([k for k in kinds if k not in IMAGE[i]]), "letters": Counter(v[0] for v in got), "kinds": kinds.most_common()}
    rules = list(next(iter(out.values())))
    fields = ["valid of 16", "different valid visual kinds", "different kinds that the plain images do not show"]
    out["mean of the five prompts"] = {r: {f: round(sum(out[p][r][f] for p in new) / len(new), 2) for f in fields} for r in rules}
    return out


if __name__ == "__main__":
    result = {"first answer rater": compare("answer-labels.jsonl"), "second answer rater": compare("answer-labels-second.jsonl")}
    (HERE / "exclusions.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", "utf-8")
    for rater, table in result.items():
        for rule, x in table["mean of the five prompts"].items():
            print(rater, "|", rule, "|", *x.values())
