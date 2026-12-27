"""Which signal would find the wrong names of a teacher text? CPU only, on saved text and a reading of its samples.

``python -m semantic_expansion.slots.text_review --out <folder of the lists>`` writes ``review.json`` there.
The reading is in ``results/krea2-learned-feedback``. A filter that is chosen here needs a new sample for its acceptance.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

from semantic_expansion import contract
from semantic_expansion.slots import teacher

READING = contract.ROOT / "results" / "krea2-learned-feedback"


def new_words(name: str, category: str) -> list[str]:
    known = set(teacher.key(category).split())
    return [w for w in teacher.key(name).split() if w not in known]


def echo(name: str, category: str, request: str) -> bool:
    """The name repeats the request: a word that the category does not have stands in both. Four letters decide."""
    said = {w[:4] for w in teacher.key(request).split()}
    new = new_words(name, category)
    return not new or any(w[:4] in said for w in new)


def order(right: Sequence[float], wrong: Sequence[float]) -> float | None:
    """Probability that a right name has the higher value. Equal values count half."""
    if not right or not wrong:
        return None
    return round(sum((a > b) + 0.5 * (a == b) for a in right for b in wrong) / (len(right) * len(wrong)), 3)


def signals(raw: dict, choices: dict, belongs: dict) -> dict[str, Callable[[str, str], float]]:
    """Values of (category, name). A higher value should mean a real member."""
    places, inside = defaultdict(set), defaultdict(int)
    for found in raw.values():
        for p, names in found.items():
            for n in names:
                places[teacher.key(n)].add(p)
    for p, found in choices.items():
        for names in found.values():
            for k in {teacher.key(n) for n in names}:
                places[k].add(p)
                inside[p, k] += 1
    return {
        "membership score": lambda p, n: belongs.get((p, n), float("-inf")),
        "requests of the category that gave the name": lambda p, n: inside[p, teacher.key(n)],
        "other categories that hold the name": lambda p, n: len(places[teacher.key(n)] - {p}),
    }


def review(out: Path, reading: Path = READING) -> dict:
    load = lambda name: json.loads((out / name).read_text())  # noqa: E731
    raw, choices, entries = load("raw.json"), load("choices.json"), teacher.load(load("entries.json"))
    belongs = {}
    for p, n, s in load("belongs.json"):
        belongs[p, n] = belongs[p, n.lower()] = s
    wrong = {}
    for line in (reading / "wrong-names.txt").read_text("utf-8").splitlines():
        p, names = line.split(": ")
        wrong[p] = {teacher.key(n) for n in names.split(",")}
    rows = []
    for line in (out / "sample.txt").read_text("utf-8").splitlines():
        split, p, names = (x.strip() for x in line.split("|"))
        rows += [(split, p, n.strip(), teacher.key(n) in wrong.get(p, ())) for n in names.split(",")]
    missing = {p: sorted(k - {teacher.key(n) for _, q, n, _ in rows if q == p}) for p, k in wrong.items()}
    result: dict = {"names": len(rows), "wrong": sum(w for *_, w in rows), "read but not found": {p: k for p, k in missing.items() if k}, "signals": {}}
    for title, value in signals(raw, choices, belongs).items():
        by = {}
        for part in ("all", "train"):
            chosen = [(value(p, n), w) for split, p, n, w in rows if part in ("all", split)]
            right, bad = [v for v, w in chosen if not w], [v for v, w in chosen if w]
            limits = sorted({v for v, _ in chosen})
            cuts = limits if len(limits) < 12 else [limits[len(limits) * k // 12] for k in range(12)]
            by[part] = {"right above wrong": order(right, bad), "limits": [{"at least": c, "keeps right": round(sum(v >= c for v in right) / len(right), 3), "keeps wrong": round(sum(v >= c for v in bad) / len(bad), 3),
                        "wrong share of the rest": round(sum(v >= c for v in bad) / max(sum(v >= c for v, _ in chosen), 1), 3)} for c in cuts]}  # fmt: skip
        result["signals"][title] = by
    # Whole text: how many answers repeat their request, and what stays without them?
    answers = [(e, text, n) for e in entries if e.split == "train" for text, names in e.requests for n in names]
    repeat = [echo(n, e.prompt, text) for e, text, n in answers]
    kept, requests = defaultdict(set), defaultdict(set)
    for (e, text, n), r in zip(answers, repeat):
        if not r:
            kept[e.prompt].add(teacher.key(n))
            requests[e.prompt].add(text)
    result["answers"] = {
        "all": len(answers), "repeat their request": round(sum(repeat) / max(len(answers), 1), 4),
        "requests": sum(len(e.requests) for e in entries if e.split == "train"), "requests that keep an answer": sum(map(len, requests.values())),
        "categories with at least 3 requests and 4 kinds left": sum(len(requests[p]) >= 3 and len(kept[p]) >= 4 for p in kept),
    }  # fmt: skip
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    found = review(args.out)
    (args.out / "review.json").write_text(json.dumps(found, indent=1))
    print(json.dumps(found))
    return 0


if __name__ == "__main__":
    sys.exit(main())
