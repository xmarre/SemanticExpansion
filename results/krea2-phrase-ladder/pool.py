"""A bounded pool of candidates against the other rules, from saved text answers alone. Run: ``PYTHONPATH=. python results/krea2-phrase-ladder/pool.py``.

Pool of size n: the first n answers of the rule "earlier answers excluded", a function of the prompt alone. The seed picks one of them, evenly.
"""

import json
from collections import Counter
from math import comb
from pathlib import Path

from semantic_expansion.slots import first_choice as last

HERE, ROOT = Path(__file__).parent, Path(__file__).parent.parent
CONTROL, BEFORE, DRAWS = ROOT / "krea2-phrase-control", ROOT / "krea2-phrase-images", 3
load = lambda p: json.loads(p.read_text("utf-8"))
lines = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines()]


def expected(kinds: list, draws: int = DRAWS) -> float:
    """Mean number of different valid kinds in ``draws`` of the answers, without repetition of an answer."""
    n = len(kinds)
    return sum(1 - comb(n - c, draws) / comb(n, draws) for k, c in Counter(kinds).items() if k)


def table(name: str) -> dict:
    label: dict = {}
    for folder in (BEFORE, CONTROL):
        for i, v in last.read_labels(lines(folder / name), lines(folder / "blind-answers.jsonl")).items():
            label.setdefault(i, {}).update(v)
    new, out = load(CONTROL / "answers.json")["exclusions"], {}
    for i, p in load(BEFORE / "choices.json")["prompts"].items():
        x = new[p["phrase"]]
        kind = lambda a, i=i: (lambda v: v[2] if v[0] == "V" else None)(label[i].get(last.words(a), ("U", "", "")) if a != last.UNFINISHED else ("U", "", ""))
        chain = [kind(a) for a in x["answers without earlier ones"]]
        ladder = [kind(x["answers with the ladder"][str(s % 4)][s]) for s in range(16)]
        rules = {"nothing excluded": [kind(a) for a in x["answers with the ladder"]["0"]], "ladder": ladder, **{f"pool of {n}": chain[:n] for n in (4, 8, 16)}}
        out[p["phrase"]] = {r: {"valid share": sum(k is not None for k in v) / len(v), "different valid kinds": len(set(v) - {None}), f"expected in {DRAWS} draws": expected(v)} for r, v in rules.items()}
    rules, fields = list(next(iter(out.values()))), list(next(iter(next(iter(out.values())).values())))
    out["mean of the five prompts"] = {r: {f: round(sum(out[p][r][f] for p in new) / len(new), 3) for f in fields} for r in rules}
    return out


if __name__ == "__main__":
    result = {"first answer rater": table("answer-labels.jsonl"), "second answer rater": table("answer-labels-second.jsonl")}
    (HERE / "pool.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", "utf-8")
    for rater, t in result.items():
        for p, v in t.items():
            for r, x in v.items():
                print(rater[:6], "|", p[:18], "|", r, "|", *[round(y, 2) for y in x.values()])
