"""Score the marked-phrase images: ``python score.py [--key key.json]``. Rules: docs/experiments/krea2-marked-phrases.md."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCENES = json.loads((HERE / "scenes.json").read_text("utf-8"))


def lines(name):
    return [json.loads(x) for x in (HERE / name).read_text("utf-8").splitlines() if x.strip()]


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def names():
    chosen = json.loads((HERE / "names.json").read_text("utf-8"))
    out = {}
    for rater in "ab":
        labels = {r["id"]: r["labels"] for r in lines(f"names-{rater}.jsonl")}
        got = [labels[f"{c['scene']}-{n['index']}"][n["name"]][0] for c in chosen for n in c["names"]]
        out[rater] = {"names": len(got), "labels": dict(Counter(got)), "valid": round(got.count("V") / len(got), 3)}
    return out


def images(key):
    where = {v: k.removesuffix(".png").split("-", 2) for k, v in key.items()}  # neutral name -> scene, seed, arm
    choice = json.loads((HERE / "pairs.json").read_text("utf-8"))["choice"]
    out = {}
    for rater in "ab":
        first = {r["image"]: r for r in lines(f"pass1-{rater}.jsonl")}
        second = {r["image"]: r["names"] for r in lines(f"pass2-{rater}.jsonl")}
        valid = {r["id"]: r["labels"] for r in lines(f"names-{rater}.jsonl")}
        name_of = {(c["scene"], c["semantic_seed"]): {str(n["index"]): n["name"] for n in c["names"]}
                   for c in json.loads((HERE / "names.json").read_text("utf-8"))}
        by_scene = defaultdict(list)
        for (scene, _), v in name_of.items():
            by_scene[scene].append(v)
        cells = defaultdict(dict)
        for image, (scene, seed, arm) in where.items():
            r = first[image]
            assert r["scene"] == scene, image
            seen = [v[0] for v in r["phrases"].values() if v[0] != "small"]
            shown = {}
            for own in (0, 1):
                hit = {}
                for i, letters in choice[scene].items():
                    answer = second[image].get(i)
                    if answer in ("A", "B", "both", "neither"):
                        hit[i] = answer == "both" or (answer in letters and letters[answer] == own)
                shown[own] = hit
            cells[scene, seed][arm] = {
                "visible": mean([v == "yes" for v in seen]), "small": sum(v[0] == "small" for v in r["phrases"].values()),
                "conditions": mean([v == "met" for v in r["conditions"].values()]),
                "extra": len(r["extra"]), "merged": len(r["merged"]), "coherent photo": r["coherent"] and r["photo"], "shown": shown}
        rows = []
        for (scene, seed), arms in sorted(cells.items()):
            row = {"scene": scene, "seed": seed}
            for value in ("visible", "conditions", "extra", "merged"):
                row[value] = {"plain": arms["plain"][value], "all": mean([arms["all0"][value], arms["all1"][value]]),
                              "first-four": arms["first-four0"][value]}
            own = [mean(list(arms[f"all{k}"]["shown"][k].values())) for k in (0, 1)]
            base = [mean(list(arms["plain"]["shown"][k].values())) for k in (0, 1)]
            other = [mean(list(arms[f"all{k}"]["shown"][1 - k].values())) for k in (0, 1)]
            good = lambda k, i: valid[f"{scene}-{i}"][by_scene[scene][k][i]][0] == "V"
            row["names shown"] = {"all": mean(own), "plain": mean(base), "names of the other seed in all": mean(other)}
            row["valid names shown"] = {
                "all": mean([v for k in (0, 1) for i, v in arms[f"all{k}"]["shown"][k].items() if good(k, i)]),
                "plain": mean([v for k in (0, 1) for i, v in arms["plain"]["shown"][k].items() if good(k, i)])}
            four = lambda arm: mean([v for i, v in arms[arm]["shown"][0].items() if int(i) < 4])
            row["first four names shown"] = {"plain": four("plain"), "first-four": four("first-four0"), "all": four("all0")}
            rows.append(row)
        values = [k for k in rows[0] if k not in ("scene", "seed")]
        average = lambda part, v: {a: round(mean([r[v][a] for r in part]), 3) for a in rows[0][v]}
        total = {v: average(rows, v) for v in values}
        scenes = {s: {v: average([r for r in rows if r["scene"] == s], v) for v in values} for s in SCENES}
        gap = lambda t, v, a="all", b="plain": t[v][a] - t[v][b]
        every = lambda test: all(test(t) for t in scenes.values())
        out[rater] = {
            "total": total, "scenes": scenes,
            "coherent photographs": sum(c["coherent photo"] for arms in cells.values() for c in arms.values()),
            "verdicts": {
                "marking everything is acceptable": gap(total, "visible") >= -.05 and gap(total, "conditions") >= -.05
                and all(c["coherent photo"] for arms in cells.values() for c in arms.values()),
                "interference": any(gap(total, v) <= -.10 and every(lambda t: gap(t, v) < 0) for v in ("visible", "conditions")),
                "names work": gap(total, "names shown") >= .20 and every(lambda t: gap(t, "names shown") >= .20),
                "dilution": gap(total, "first four names shown", "all", "first-four") <= -.15,
                "second part": gap(total, "extra") + gap(total, "merged") >= 1}}
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--key", default=HERE / "key.json")
    a = a.parse_args()
    result = {"names": names()}
    if Path(a.key).exists():
        result["images"] = images(json.loads(Path(a.key).read_text("utf-8")))
        (HERE / "score.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    print(json.dumps(result, indent=1))
