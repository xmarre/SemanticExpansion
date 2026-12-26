"""Validity with and without the temperature when earlier answers are excluded, from saved labels of the five old prompts. Run: ``PYTHONPATH=. python results/krea2-phrase-review/heat.py``.

The strongest answers of the ladder (temperature 0) against the first entries of the pool (temperature 2). Both exclude their own earlier answers.
"""

import json
from pathlib import Path

from semantic_expansion.slots import first_choice as last

ROOT = Path(__file__).parent.parent
CONTROL, BEFORE = ROOT / "krea2-phrase-control", ROOT / "krea2-phrase-images"
load = lambda p: json.loads(p.read_text("utf-8"))
lines = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()]

for name in ("answer-labels.jsonl", "answer-labels-second.jsonl"):
    label: dict = {}
    for folder in (BEFORE, CONTROL):
        for i, v in last.read_labels(lines(folder / name), lines(folder / "blind-answers.jsonl")).items():
            label.setdefault(i, {}).update(v)
    new = load(CONTROL / "answers.json")["exclusions"]
    print(name)
    for i, p in load(BEFORE / "choices.json")["prompts"].items():
        x = new[p["phrase"]]
        tell = lambda a, i=i: (lambda v: f"{a} ({v[0] + (': ' + v[2] if v[0] == 'V' else '')})" if v else f"{a} (no label)")(label[i].get(last.words(a)))
        print("  strongest", [tell(a) for a in x["ladder"]], "\n  pool     ", [tell(a) for a in x["answers without earlier ones"][: len(x["ladder"])]])
