"""Exploratory, after the verdict: raters, lists that stop early, cheap mixtures, signals for a fixed prompt. Saved files only.

Run: PYTHONPATH=. python results/krea2-enumeration/limits.py
"""

import json
from pathlib import Path

import numpy as np

from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import enumeration as m
from semantic_expansion.slots import every_token as single
from semantic_expansion.slots import first_choice as last

HERE = Path(__file__).parent
load = lambda p: json.loads(p.read_text("utf-8"))
lines = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines()]
got, saved, plan, score = load(HERE / "answers.json"), load(single.FOLDER / "answers.json"), load(m.PLAN), load(HERE / "score.json")
old = last.read_labels(lines(single.FOLDER / "labels-evaluation.jsonl"), lines(single.FOLDER / "blind-evaluation.jsonl"))
new = last.read_labels(lines(HERE / "labels.jsonl"), lines(HERE / "blind.jsonl"))
second = last.read_labels(lines(HERE / "labels-second.jsonl"), lines(HERE / "blind-second.jsonl"))
label = {k: {**old[k], **new[k]} for k in got}
out: dict = {}
number = lambda v: round(float(np.mean(v)), 3)
MAIN = last.MAIN

same, valid, pairs = [], [], []
for k, own in second.items():
    same += [own[a][0] == new[k][a][0] for a in own]
    valid += [(own[a][0] == "V") == (new[k][a][0] == "V") for a in own]
    both = [a for a in own if own[a][0] == new[k][a][0] == "V"]
    pairs += [(own[a][2] == own[b][2]) == (new[k][a][2] == new[k][b][2]) for i, a in enumerate(both) for b in both[:i]]
part = [k for k in second if got[k]["part"] == single.UNSEEN]


def value(k, name, book):
    s, r = saved[k], got[k]
    default, texts = single.text(s, s["arms"][single.STRONGEST][0]), [a["text"] for a in m.different(r["list"]["items"])]
    plain = [single.text(s, j) for j in s["arms"][plan["reference"]]][: plan["seeds"]]
    if name in (m.WHOLE, m.EIGHT):
        return m.drawn(texts[: 8 if name == m.EIGHT else 16], m.places(plan, k), {**plan, "picks": 30}, default, book)
    return m.read(plain if name == "every token" else plain[:8] + r.get(m.CONTEXT, plain[8:])[:8], default, book)


out["raters"] = {"prompts": len(second), "answers": len(same), "same letter": number(same), "same on valid or not": number(valid), "same on whether two valid answers look alike": number(pairs), "categories": len(part), "effective kinds and valid share, first and second rater": {a: [[number([value(k, a, {**old[k], **b[k]})[q] for k in part]) for q in (MAIN, "valid")] for b in (new, second)] for a in ("every token", m.WHOLE, m.EIGHT, m.HALF)}}

by = score["by category"]
unseen = [k for k in got if got[k]["part"] == single.UNSEEN]
short = [k for k in unseen if by[k]["names written"] < 4]
main = lambda k, a: by[k].get(a, by[k][plan["reference"]])[0]  # one category has no default to exclude
ref = plan["reference"]
out["lists with one name"] = {
    "share by part": {p: number([by[k]["names written"] == 1 for k in got if got[k]["part"] == p]) for p in m.PARTS}, "share of sampled lists": number([len(x["items"]) == 1 for k in unseen for x in got[k]["sampled lists"]]),
    "effective kinds in them: single answers, any place, own lists, half": [number([main(k, a) for k in short]) for a in (ref, m.WHOLE, m.OWN, m.HALF)], "in the complete lists": [number([main(k, a) for k in unseen if k not in short]) for a in (ref, m.WHOLE, m.OWN, m.HALF)], "valid share in the complete lists, single answers and any place": [number([by[k][a][1] for k in unseen if k not in short]) for a in (ref, m.WHOLE)],
}  # fmt: skip
narrow = [k for k in unseen if main(k, ref) <= 1.5]
out["narrow categories"] = {"count": len(narrow), "with one name": sum(k in short for k in narrow), "valid share of the list, median": number([np.median([by[k][m.WHOLE][1] for k in narrow])]), "effective kinds, half default excluded": number([main(k, m.HALF) for k in narrow]), "prompts, kinds in 48 single answers, kinds in the list": sorted([[got[k]["prompt"], by[k]["visual kinds in 48 single answers"], by[k]["valid visual kinds"]] for k in narrow], key=lambda x: x[2])}
mixed = {k: main(k, m.HALF if k in short else m.EIGHT) for k in unseen}
ok = {k: by[k].get(m.HALF if k in short else m.EIGHT, by[k][ref])[1] for k in unseen}
out["first 8 places, and half default excluded where the list has one name"] = {MAIN: number(list(mixed.values())), "valid": number(list(ok.values())), "against single answers": sites.interval([mixed[k] - main(k, ref) for k in unseen])}
grow = {n: [] for n in (1, 2, 4, 8, 16, 32, 48)}
for k in unseen:
    looks = [label[k].get(last.words(single.text(saved[k], j)), ("U", "", ""))[2] or None if j >= 0 else None for j in saved[k]["arms"][ref]]
    for n in grow:
        grow[n].append(len(set(looks[:n]) - {None}))
out["different valid visual kinds: single answers by draws"] = {n: number(x) for n, x in grow.items()}
out["list and 48 single answers together"] = number([by[k]["visual kinds in 48 single answers"] + by[k]["valid visual kinds"] - by[k]["of them in the list"] for k in unseen])
tokens = [a["tokens"] for k in unseen for a in got[k]["list"]["items"] if label[k].get(last.words(a["text"]), "U")[0] == "V"]
out["valid names of the lists longer than 4 and 8 tokens"] = [number([t > n for t in tokens]) for n in (4, 8)]
inside = {k: number([bool(set(last.words(got[k]["prompt"]).split()) & set(last.words(a["text"]).split())) for a in got[k]["list"]["items"]]) for k in got}
open_, fixed = ([k for k in got if (got[k]["part"] == single.FIXED) == f] for f in (False, True))
out["signals for a fixed prompt"] = {"share of names with a word of the prompt: open, fixed, separation": [number([inside[k] for k in open_]), number([inside[k] for k in fixed]), single.separation([inside[k] for k in fixed], [inside[k] for k in open_])], "one name only: open, fixed": [number([by[k]["names written"] == 1 for k in x]) for x in (open_, fixed)]}
known = [(k, a, label[k].get(last.words(a["text"]), ("U", "", "", 0))) for k in unseen for a in got[k]["list"]["items"]]
out["valid names of the lists under the ordinary request"] = {"first token outside the gate": number([a["ordinary request: log chance, first token against the strongest"][1] < np.log(plan["gate"]) for _, a, x in known if x[0] == "V"]), "median probability of the whole name": float(np.exp(np.median([a["ordinary request: log chance, first token against the strongest"][0] for _, a, x in known if x[0] == "V"])))}
(HERE / "limits.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", "utf-8")
print(json.dumps(out, indent=0, ensure_ascii=False))
