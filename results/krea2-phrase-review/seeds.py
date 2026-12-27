"""What the way of picking semantic seeds does to the number of kinds, from the saved candidates of 12 fresh prompts. Text only. Run: ``PYTHONPATH=. python results/krea2-phrase-review/seeds.py``."""

import json
from collections import Counter
from pathlib import Path

from semantic_expansion.slots import first_choice as last

ROOT = Path(__file__).parent.parent
load = lambda p: json.loads(p.read_text("utf-8"))
lines = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()]


def pools(rater: str) -> list[list]:
    """The visual kinds of the eight entries of each prompt, None for an entry that is not valid."""
    out = []
    for run in ("krea2-phrase-fresh", "krea2-phrase-isolation"):
        label = last.read_labels(lines(ROOT / run / f"answer-labels-{rater}.jsonl"), lines(ROOT / run / "blind-answers.jsonl"))
        for p, v in load(ROOT / run / "choices.json")["prompts"].items():
            found = [label[p].get(last.words(e["answer"]), ("U", "", "")) for e in v["pool"]]
            out.append([x[2] if x[0] == "V" else None for x in found])
    return out


if __name__ == "__main__":
    for rater in "ab":
        v = pools(rater)
        mean = lambda f: round(sum(map(f, v)) / len(v), 2)
        row = lambda d: mean(lambda p: sum(len({p[(s + i) % 8] for i in range(d)} - {None}) for s in range(8)) / 8)
        free = lambda d: mean(lambda p: sum(1 - (1 - c / 8) ** d for k, c in Counter(p).items() if k))
        print(rater, "valid share", mean(lambda p: sum(x is not None for x in p) / 8), "kinds in a pool", mean(lambda p: len(set(p) - {None})), "| seeds in a row", {d: row(d) for d in (1, 3, 8, 16)}, "| random seeds", {d: free(d) for d in (1, 3, 8, 16)})
