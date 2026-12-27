"""Read which relation the answers of a selector have to their category. Works on committed results only.

``draw`` writes pairs of a category and a kind without the arm that gave them. A reader gives each pair one letter.
``score`` joins the letters with the arms.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from semantic_expansion.slots import inventory, teacher

ANSWERS = inventory.ROOT / "results" / "krea2-selector-comparison" / "answers.json.gz"
ENTRIES = inventory.ROOT / "training" / "replacement" / "amendment-1" / "entries.json"
SCORES = inventory.ROOT / "results" / "krea2-learned-feedback-training" / "scores.json.gz"
FOLDER = inventory.ROOT / "results" / "krea2-relation-reading"
RELATIONS = {
    "V": "valid subordinate kind",
    "S": "sibling or similar object of another category",
    "X": "right general class, contradicts an explicit word of the category",
    "P": "component",
    "A": "accessory, tool or thing that goes with it",
    "O": "occupant or user",
    "E": "typical environment",
    "T": "attribute, material or technique",
    "U": "unrelated",
}
ASSOCIATED = "PAOET"
LINEAR = "linear map, no choice"


def load(path: Path):
    return json.load(gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8"))


def draw(answers: Sequence[Mapping], entries: Sequence[Mapping], seed: int, categories: int = 50) -> tuple[list[dict], list[str]]:
    g, found = random.Random(seed), {}
    for r in answers:
        if r["split"] in ("near", "far") and (r["reading"] != "closed-form rule" or r["arm"] == LINEAR):
            found[r["arm"], r["prompt"], r["category"], r["seed"]] = r
    rows = []
    for split in ("near", "far"):
        for c in sorted(g.sample(sorted({r["category"] for r in found.values() if r["split"] == split}), categories)):
            s = g.randrange(32)
            flow, linear = found["B flow", "own prompt", c, s], found[LINEAR, "own prompt", c, 0]
            kinds = {
                "flow, state": flow["clean kind"],
                "flow, code": flow["code kind"],
                "linear, state": linear["clean kind"],
                "linear, code": linear["code kind"],
                "copy": found["copy", "own prompt", c, s]["clean kind"],
                "flow, other prompt": found["B flow", "other prompt", c, s]["clean kind"],
            }
            if g.random() < 0.4:
                kinds["listed"] = found["perfect choice", "own prompt", c, s]["kind"]
            rows += [{"split": split, "category": c, "prompt": entries[c]["prompt"], "seed": s, "arm": a, "kind": k} for a, k in kinds.items()]
    groups: dict[tuple[int, str], set[str]] = {}
    for r in rows:
        groups.setdefault((r["category"], r["prompt"]), set()).add(r["kind"])
    order, lines = list(groups.items()), []
    g.shuffle(order)
    for (c, prompt), kinds in order:
        shown = sorted(kinds)
        g.shuffle(shown)
        lines.append(f"{c} {prompt}: " + " | ".join(shown))
    return rows, lines


def join(lines: Sequence[str], letters: Sequence[str]) -> dict[tuple[int, str], str]:
    out = {}
    for line, given in zip(lines, letters, strict=True):
        head, kinds = line.split(": ", 1)
        category, *values = given.split()
        if category != head.split()[0] or not set(values) <= set(RELATIONS):
            raise ValueError(f"letters do not fit: {line!r}, {given!r}")
        out |= {(int(category), k): v for k, v in zip(kinds.split(" | "), values, strict=True)}
    return out


def interval(values: Sequence[float], seed: int = 0, draws: int = 4000) -> list[float]:
    g = random.Random(seed)
    means = sorted(sum(g.choices(values, k=len(values))) / len(values) for _ in range(draws))
    return [round(x, 3) for x in (sum(values) / len(values), means[draws // 40], means[-draws // 40])]


def above(a: Sequence[float], b: Sequence[float]) -> dict:
    wins = sum((x > y) + 0.5 * (x == y) for x in a for y in b)
    return {"share": round(wins / max(len(a) * len(b), 1), 3), "counts": [len(a), len(b)]}


def score(rows: Sequence[Mapping], label: Mapping[tuple[int, str], str], entries: Sequence[Mapping], encoder: Sequence[Sequence]) -> dict:
    table: dict[str, Counter] = defaultdict(Counter)
    by_arm: dict[str, dict[int, str]] = defaultdict(dict)
    unlisted: dict[str, Counter] = defaultdict(Counter)
    listed = {c: {teacher.key(n) for n in entries[c]["names"]} for c in {r["category"] for r in rows}}
    for r in rows:
        x = label[r["category"], r["kind"]]
        for split in (r["split"], "all"):
            table[f"{r['arm']} | {split}"][x] += 1
        by_arm[r["arm"]][r["category"]] = x
        if teacher.key(r["kind"]) not in listed[r["category"]]:
            unlisted[r["arm"]][x] += 1

    def differs(a: str, b: str, wanted: str) -> list[float]:
        return interval([(x in wanted) - (by_arm[b][c] in wanted) for c, x in by_arm[a].items()])

    pairs = (("linear, code", "flow, code"), ("linear, state", "flow, state"), ("flow, code", "copy"), ("flow, state", "flow, code"))
    member = {(p, teacher.key(k)): v for p, k, v in encoder}
    scores: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (c, k), x in label.items():
        if (value := member.get((entries[c]["prompt"], teacher.key(k)))) is not None:
            scores[c][x].append(value)
    of = lambda wanted: [v for s in scores.values() for x in wanted for v in s[x]]
    inside = [(v, w) for s in scores.values() for v in s["V"] for x in "SX" + ASSOCIATED for w in s[x]]
    return {
        "relations": RELATIONS,
        "answers": {k: dict(v) for k, v in sorted(table.items())},
        "answers outside the list": {k: dict(v) for k, v in unlisted.items()},
        "difference, 95% interval": {f"{a} - {b}": {n: differs(a, b, w) for n, w in {"valid": "V", "sibling": "S", "associated": ASSOCIATED}.items()} for a, b in pairs},
        "encoder's member score, valid above": {n: above(of("V"), of(w)) for n, w in {"sibling": "S", "contradiction": "X", "associated": ASSOCIATED, "unrelated": "U"}.items()}
        | {"related but wrong, same category": {"share": round(sum(v > w for v, w in inside) / max(len(inside), 1), 3), "pairs": len(inside)}},
        "accepted by the encoder": {x: [sum(v > 0 for v in of(x)), len(of(x))] for x in RELATIONS if of(x)},
    }


def material(entries: Sequence[Mapping]) -> dict:
    """What the training text already holds as wrong answers."""
    known = [e for e in entries if e["split"] == "train"]
    free = [[n for n in e["names"] if n not in e["withheld"]] for e in known]
    homes = Counter(n for e in known for n in set(e["names"]))
    by_domain: dict[str, set[str]] = defaultdict(set)
    for e, names in zip(known, free, strict=True):
        by_domain[e["domain"]] |= set(names)
    return {
        "narrower requests": sum(len(e["requests"]) for e in known),
        "answers of these requests": sum(len(a) for e in known for _, a in e["requests"]),
        "kinds of the category that no list of the request holds": sum(n not in a for e, names in zip(known, free, strict=True) for _, a in e["requests"] for n in names),
        "kinds of the same domain that the category does not list": sum(len(by_domain[e["domain"]] - set(e["names"])) for e in known),
        "names": len(homes),
        "names in several categories": sum(v > 1 for v in homes.values()),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("draw", "score"))
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--seed", type=int, default=20251225)
    args = parser.parse_args(argv)
    entries, pairs = load(ENTRIES), args.folder / "blind.txt"
    if args.task == "draw":
        rows, lines = draw(load(ANSWERS), entries, args.seed)
        args.folder.mkdir(parents=True, exist_ok=True)
        pairs.write_text("\n".join(lines) + "\n", "utf-8")
        (args.folder / "key.json").write_text(json.dumps(rows, indent=0) + "\n", "utf-8")
        return 0
    label = join(pairs.read_text("utf-8").splitlines(), (args.folder / "letters.txt").read_text("utf-8").splitlines())
    result = score(load(args.folder / "key.json"), label, entries, load(SCORES)) | {"training text": material(entries)}
    (args.folder / "score.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
