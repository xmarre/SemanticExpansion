"""What repeats when one semantic code is drawn under two image seeds? Exploratory parts of one fixed statistic.

The fixed test counts codes whose two pictures show the same valid kind. It joins two questions: is an output valid both
times, and is it the same kind both times. This module separates them, with the same shuffling inside each category.

``python -m semantic_expansion.slots.agreement results/krea2-flow-images``
"""

from __future__ import annotations

import itertools
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path


def shuffled(pairs: Mapping[str, Sequence[tuple]], same: Callable = lambda a, b: a is not None and a == b) -> dict:
    """``pairs``: for each category, both values of every code. The second values change places inside a category."""
    found, total = 0, Counter({0: 1})
    for own in pairs.values():
        first, second = [a for a, _ in own], [b for _, b in own]
        count = lambda order, first=first: sum(same(a, b) for a, b in zip(first, order))  # noqa: E731
        found += count(second)
        joined: Counter = Counter()
        for order in itertools.permutations(second):
            for k, n in total.items():
                joined[k + count(order)] += n
        total = joined
    n = sum(total.values())
    return {"same": found, "of": sum(map(len, pairs.values())), "expected": round(sum(k * v for k, v in total.items()) / n, 3), "p, one-sided": round(sum(v for k, v in total.items() if k >= found) / n, 4)}


def pictures(folder: Path) -> dict[str, list[tuple[dict, dict]]]:
    """Both labeled pictures of every flow code. ``kind`` is the valid kind that counts, or None."""
    key = json.loads((folder / "key.json").read_text("utf-8"))["images"]
    own: dict = defaultdict(lambda: defaultdict(dict))
    for line in (folder / "labels.jsonl").read_text("utf-8").splitlines():
        r = json.loads(line)
        category, _, arm = key[r["image_id"]]["prompt_id"].partition(".")
        good = r["level"] in ("confirmed", "probable") and r["valid"] and not r["hybrid"] and not r["invented"]
        if arm.startswith("flow"):
            own[category][arm][key[r["image_id"]]["seed"]] = r | {"kind": r["identity"] if good else None}
    return {c: [tuple(v[s] for s in sorted(v)) for _, v in sorted(arms.items())] for c, arms in own.items()}


def readings(own: Mapping[str, Sequence[tuple[Mapping, Mapping]]]) -> dict:
    take = lambda f, keep=lambda a, b: True, without=(): {c: [(f(a), f(b)) for a, b in v if keep(a, b)] for c, v in own.items() if c not in without}  # noqa: E731
    kind = lambda r: r["kind"]  # noqa: E731
    both = lambda a, b: a["kind"] is not None and b["kind"] is not None  # noqa: E731
    return {
        "fixed statistic: same valid kind": shuffled(take(kind)),
        "category fully right": shuffled(take(lambda r: r["kind"] if r["in_category"] == "yes" else None)),
        "without the puppets": shuffled(take(kind, without=("542",))),
        "confirmed kinds only": shuffled(take(lambda r: r["kind"] if r["level"] == "confirmed" else None)),
        "coarse look": shuffled(take(lambda r: r["look"])),
        "valid or not": shuffled(take(lambda r: r["kind"] is not None)),
        "kind, codes that are valid under both seeds": shuffled(take(kind, keep=both)),
    }


if __name__ == "__main__":
    print(json.dumps(readings(pictures(Path(sys.argv[1]))), indent=1))
