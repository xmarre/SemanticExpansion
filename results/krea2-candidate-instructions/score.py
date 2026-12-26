"""List for the raters and analysis of the instruction test.

    python score.py list      # names.jsonl from draws.jsonl
    python score.py score     # score.json from draws.jsonl, labels-a.jsonl and labels-b.jsonl
"""
import json
import statistics
import sys
from collections import Counter
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE.parents[1] / "experiments" / "candidate-instructions.json").read_text("utf-8"))
ARMS, PLACES, FREE = list(PLAN["arms"]), PLAN["places"], "base, nothing excluded"
LETTERS = "VGCWUF"
SECONDS = json.loads((HERE / "seconds.json").read_text("utf-8"))


def lines(name):
    return [json.loads(x) for x in (HERE / name).read_text("utf-8").splitlines()]


def key(name):
    return "".join(c for c in name.casefold() if c.isalnum())


def draws():
    """answers[prompt][arm][place] of every complete prompt."""
    out = {}
    for r in lines("draws.jsonl"):
        if r.get("kind", "instructions") == "instructions":
            out.setdefault(r["prompt"], {}).setdefault(r["arm"], {})[r["place"]] = r
    full = {a: PLACES - bool(PLAN["arms"][a].get("skip_first")) for a in ARMS}
    return {p: x for p, x in out.items() if all(len(x.get(a, {})) == n for a, n in full.items())}


def make_list():
    text = {p["id"]: p["text"] for p in PLAN["prompts"]}
    with (HERE / "names.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for p, arms in draws().items():
            names = {}
            for r in (r for a in ARMS for _, r in sorted(arms[a].items())):
                if not r["unfinished"]:
                    names.setdefault(key(r["answer"]), r["answer"])
            t = text[p]
            f.write(json.dumps({"id": p, "prompt": t.replace("[[", "").replace("]]", ""), "phrase": t[t.index("[[") + 2:t.index("]]")],
                                "names": sorted(names.values(), key=str.casefold)}, ensure_ascii=False) + "\n")


def flip(d):
    """Exact two-sided sign-flip test."""
    d = [x for x in d if abs(x) > 1e-12]
    goal = abs(sum(d)) - 1e-9
    return sum(abs(sum(s * x for s, x in zip(z, d))) >= goal for z in product((1, -1), repeat=len(d))) / 2 ** len(d)


def score():
    got, names, out = draws(), {n["id"]: n["names"] for n in lines("names.jsonl")}, {}
    out["complete prompts"] = len(got)
    for rater in "ab":
        lab = {}
        for l in lines(f"labels-{rater}.jsonl"):
            assert len(l["labels"]) == len(names[l["id"]]) and all(x[0] in LETTERS and bool(x[1]) == (x[0] == "V") for x in l["labels"]), l["id"]
            lab[l["id"]] = {key(n): (x[0], key(x[1])) for n, x in zip(names[l["id"]], l["labels"])}
        letter = lambda p, r: ("unfinished", "") if r["unfinished"] else lab[p][key(r["answer"])]
        res = {}
        for a in ARMS:
            cells = {p: [letter(p, r) for _, r in sorted(got[p][a].items())] for p in got}
            kinds = [len({k for l, k in c if l == "V"}) for c in cells.values()]
            flat = Counter(l for c in cells.values() for l, _ in c)
            res[a] = {"kinds by prompt": kinds, "kinds": round(statistics.mean(kinds), 3), "letters": dict(flat),
                      "valid": round(flat["V"] / sum(flat.values()), 4), "valid by prompt": [sum(l == "V" for l, _ in c) for c in cells.values()],
                      "median seconds": SECONDS[a]["median"],
                      "repeated names": sum(len(x) - len(set(x)) for p in got for x in [[key(r["answer"]) for r in got[p][a].values() if not r["unfinished"]]])}
        tests = [a for a in ARMS if a not in ("base", FREE)]
        p_values = {a: flip([x - y for x, y in zip(res[a]["kinds by prompt"], res["base"]["kinds by prompt"])]) for a in tests}
        worst = 0.0
        for i, a in enumerate(sorted(tests, key=p_values.get)):
            worst = max(worst, min(1.0, p_values[a] * (len(tests) - i)))
            res[a] |= {"gain": round(res[a]["kinds"] - res["base"]["kinds"], 3), "p": round(p_values[a], 5), "p corrected": round(worst, 5)}
        with_list = [sum(letter(p, got[p]["base"][k])[0] == "V" for k in range(1, PLACES)) for p in got]
        without = res[FREE]["valid by prompt"]
        d = [(x - y) / (PLACES - 1) for x, y in zip(with_list, without)]
        res["exclusions"] = {"valid with list": with_list, "valid without": without, "difference": round(statistics.mean(d), 4),
                             "standard error": round(statistics.stdev(d) / len(d) ** 0.5, 4), "p": round(flip(d), 5)}
        out[rater] = res
    a, b = out["a"], out["b"]
    out["clear improvement"] = {x: bool(
        len(got) >= 10 and a[x]["gain"] >= 0.75 and a[x]["p corrected"] < 0.05 and b[x]["gain"] >= 0.5
        and all(r[x]["valid"] >= r["base"]["valid"] for r in (a, b))
        and a[x]["letters"].get("unfinished", 0) <= a["base"]["letters"].get("unfinished", 0) + 2
        and a[x]["median seconds"] <= 1.25 * a["base"]["median seconds"]) for x in ARMS if x not in ("base", FREE)}
    (HERE / "score.json").write_text(json.dumps(out, indent=1) + "\n", "utf-8")
    print(json.dumps({"clear improvement": out["clear improvement"], **{r: {x: {k: v for k, v in y.items() if "by prompt" not in k} for x, y in out[r].items()} for r in "ab"}}, indent=1))


if __name__ == "__main__":
    {"list": make_list, "score": score}[sys.argv[1]]()
