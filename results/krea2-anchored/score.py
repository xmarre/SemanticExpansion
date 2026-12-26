"""Coverage of valid kinds over long seed sequences. Run: ``python score.py``. Needs answers.jsonl and names-labels.jsonl."""
import json
import math
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = (4, 8, 16, 32, 64)


def load(name):
    return [json.loads(x) for x in (HERE / name).read_text("utf-8").splitlines()]


def mean(v):
    return round(sum(v) / len(v), 3)


def interval(values, n=4000):
    rng = random.Random(0)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return [round(means[int(n * q)], 2) for q in (0.025, 0.975)]


def effective(kinds):
    c = Counter(k for k in kinds if k)
    n = sum(c.values())
    return math.exp(-sum(v / n * math.log(v / n) for v in c.values())) if n else 0.0


def expected(kinds, n):
    """Mean number of different kinds in ``n`` draws taken from ``kinds`` without putting back, in any order."""
    total = len(kinds)
    return sum(1 - math.comb(total - v, n) / math.comb(total, n) for k, v in Counter(kinds).items() if k)


def dependence(pairs, n=2000):
    """Mutual information of two answers, and the share of shuffles that reach it."""
    def information(p):
        a, b, both = Counter(x for x, _ in p), Counter(y for _, y in p), Counter(p)
        return sum(v / len(p) * math.log(v * len(p) / a[x] / b[y]) for (x, y), v in both.items())
    seen, rng = information(pairs), random.Random(0)
    left, right = zip(*pairs)
    hits = sum(information(list(zip(left, rng.sample(right, len(right))))) >= seen - 1e-12 for _ in range(n))
    return {"bits": round(seen / math.log(2), 2), "different pairs": len(set(pairs)), "p": round((hits + 1) / (n + 1), 3)}


def main():
    labels = {}
    for names, given in zip(load("names.jsonl"), load("names-labels.jsonl")):
        assert names["id"] == given["id"] and len(names["names"]) == len(given["labels"])
        labels[names["id"]] = {a: (kind.strip().lower() if v == "V" else None) for a, (v, kind) in zip(names["names"], given["labels"])}
    rows, arms = load("answers.jsonl"), {}
    for r in rows:
        if r["kind"] == "sequence":
            kinds = [labels[r["prompt"]].get(e[0][1]) if e[0][1] else None for e in r["entries"]]
            arms.setdefault(f"{r['mode']}, {r['seeds']}", {}).setdefault(r["prompt"], []).extend(kinds)
    prompts = sorted(arms["anchored, counted"])
    arms["fixed_8, counted"] = {i: arms["anchored, counted"][i][:8] * 8 for i in prompts}
    result = {"prompts": len(prompts)}
    for arm, by in arms.items():
        size = min(len(v) for v in by.values())
        steps = [n for n in STEPS if n <= size]
        result[arm] = {
            "valid": mean([k is not None for v in by.values() for k in v[:size]]),
            "kinds in order": {n: mean([len(set(v[:n]) - {None}) for v in by.values()]) for n in steps},
            "kinds in any order": {n: mean([expected(v[:size], n) for v in by.values()]) for n in steps},
            "effective kinds": mean([effective(v[:size]) for v in by.values()]),
            "repeats among valid": mean([1 - len(set(v[:size]) - {None}) / max(1, sum(k is not None for k in v[:size])) for v in by.values()]),
            "kinds by prompt": [len(set(by[i][:size]) - {None}) for i in sorted(by)]}
    for other in ("fixed_8, counted", "independent_blocks, counted"):
        for n in (8, 16, 32, 64):
            a, b = arms["anchored, counted"], arms[other]
            if all(len(b.get(i, [])) >= n for i in prompts):
                d = [len(set(a[i][:n]) - {None}) - len(set(b[i][:n]) - {None}) for i in prompts]
                result[f"anchored minus {other.split(',')[0]}, {n} draws"] = [mean(d), interval(d)]
    ladder = {}
    for i in prompts:
        for s, k in enumerate(arms["anchored, counted"][i]):
            ladder.setdefault(s % 8, []).append(k is not None)
    result["valid by place in the ladder"] = {s: mean(v) for s, v in sorted(ladder.items())}
    result["two markers"] = {r["scene"]: {**dependence([(e[0][1], e[1][1]) for e in r["entries"]]),
        "valid": [mean([labels[f"scene {r['scene']}, {m}"].get(e[m][1]) is not None if e[m][1] else False for e in r["entries"]]) for m in (0, 1)],
        "valid kinds": [len({labels[f"scene {r['scene']}, {m}"].get(e[m][1]) for e in r["entries"] if e[m][1]} - {None}) for m in (0, 1)]}
        for r in rows if r["kind"] == "two markers"}
    drawn = {(r["prompt"], r["mode"], s): e[0][1] for r in rows if r["kind"] == "sequence" and r["seeds"] == "random"
             for s, e in zip(r["semantic_seeds"], r["entries"])}
    times = [r for r in rows if r["kind"] == "time"]
    result["seconds"] = {f"{m}, seed {k + 1}": mean([r["seconds"] for r in times if r["mode"] == m and r["use"] == k])
                         for m in ("anchored", "independent_blocks") for k in range(3)}
    same = [r["answer"] == drawn[r["prompt"], r["mode"], r["semantic_seed"]] for r in times if (r["prompt"], r["mode"], r["semantic_seed"]) in drawn]
    result["equal to the node itself"] = [sum(same), len(same)]
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
