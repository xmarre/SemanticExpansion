"""Pools of 4 and 8 candidates by the number of draws, from saved text answers alone. Run: ``PYTHONPATH=. python results/krea2-phrase-open/pools.py``.

``any seeds``: independent seeds, each picks an entry of the pool evenly. ``seeds in a row``: seed s takes entry s mod n, in the order of the pool.
"""

import json
from collections import Counter
from pathlib import Path

from semantic_expansion.slots import first_choice as last

HERE, ROOT = Path(__file__).parent, Path(__file__).parent.parent
CONTROL, BEFORE = ROOT / "krea2-phrase-control", ROOT / "krea2-phrase-images"
load = lambda p: json.loads(p.read_text("utf-8"))
lines = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines()]


def chains(name: str) -> dict[str, list]:
    """The kinds of the first answers of each phrase, None for an answer that is not valid."""
    label: dict = {}
    for folder in (BEFORE, CONTROL):
        for i, v in last.read_labels(lines(folder / name), lines(folder / "blind-answers.jsonl")).items():
            label.setdefault(i, {}).update(v)
    new, out = load(CONTROL / "answers.json")["exclusions"], {}
    for i, p in load(BEFORE / "choices.json")["prompts"].items():
        found = [label[i].get(last.words(a), ("U", "", "")) if a != last.UNFINISHED else ("U", "", "") for a in new[p["phrase"]]["answers without earlier ones"]]
        out[p["phrase"]] = [v[2] if v[0] == "V" else None for v in found]
    return out


def any_seeds(pool: list, draws: int) -> float:
    return sum(1 - (1 - c / len(pool)) ** draws for k, c in Counter(pool).items() if k)


if __name__ == "__main__":
    result = {}
    for rater, name in (("first answer rater", "answer-labels.jsonl"), ("second answer rater", "answer-labels-second.jsonl")):
        c = chains(name)
        mean = lambda f: round(sum(map(f, c.values())) / len(c), 2)
        result[rater] = {
            "valid share by place in the pool": [round(sum(v[k] is not None for v in c.values()) / len(c), 2) for k in range(16)],
            **{f"pool of {n}": {"valid share": mean(lambda v: sum(x is not None for x in v[:n]) / n), "different valid kinds, all entries": mean(lambda v: len(set(v[:n]) - {None})),
                                "any seeds": {d: mean(lambda v: any_seeds(v[:n], d)) for d in (1, 2, 3, 4, 6, 8, 16)}, "seeds in a row": {d: mean(lambda v: len({v[s % n] for s in range(d)} - {None})) for d in (1, 2, 3, 4, 6, 8, 16)}} for n in (4, 8)},
        }  # fmt: skip
        result[rater]["by prompt"] = {k: {f"pool of {n}": [sum(x is not None for x in v[:n]), len(set(v[:n]) - {None})] for n in (4, 8)} for k, v in c.items()}
    (HERE / "pools.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", "utf-8")
    for r, v in result.items():
        for k, x in v.items():
            print(r[:6], k, x)
