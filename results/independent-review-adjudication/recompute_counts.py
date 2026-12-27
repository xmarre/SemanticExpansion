"""Recompute counts, intervals and schedule values from committed labels. Numpy only, no project code.

    python recompute_counts.py <root of PR 2> <root of PR 3> <root of PR 4> <output.json>
"""

import json
import re
import struct
import sys
from collections import Counter, defaultdict
from math import comb, exp, sqrt
from pathlib import Path

import numpy as np

pr2, pr3, pr4, output = map(Path, sys.argv[1:])
P = "tropical-plants."
load = lambda p: json.loads(p.read_text())  # noqa: E731
lines = lambda p: [json.loads(x) for x in p.read_text().splitlines() if x.strip()]  # noqa: E731
out = {}


def wilson(k, n, z=1.959964):
    c, h = (k + z * z / 2) / (n + z * z), z * sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def upper(k, n, alpha=0.05):
    """One-sided exact upper bound for a proportion."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        lo, hi = (p, hi) if sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1)) > alpha else (lo, p)
    return round(lo, 3)


def mcnemar(a, b):
    first, second = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    n, m = first + second, max(first, second)
    one = sum(comb(n, i) for i in range(m, n + 1)) / 2**n
    return {"only_first": first, "only_second": second, "p_one_sided": round(one, 4), "p_two_sided": round(min(1, 2 * one), 4)}


# Named and generic plants, both label passes
gap = pr2 / "results/krea2-gap-check"
key = load(gap / "blind_key.json")
ids = {name.split("tropical-plants.", 1)[1]: image for name, image in key.items()}
for version, file, fields in (("v1", "blind_labels.jsonl", ("clear", "possible")), ("v2", "blind_labels_v2.jsonl", ("confirmed", "probable"))):
    rows = {r["image_id"]: r for r in lines(gap / file)}
    named, generic = defaultdict(list), []
    for name, image in ids.items():
        form, seed = name.rsplit(".s", 1)
        if form == "generic":
            generic.append(rows[image])
        else:
            named[form.split(".")[-1]].append(rows[image])
    result = {"blind_field": dict(Counter(str(r.get("blind")) for r in rows.values()))}
    for reading, used in ((fields[0], fields[:1]), ("+".join(fields), fields)):
        has = lambda r, c: any(P + c in r[f] for f in used)  # noqa: B023, E731
        drawn = sorted(c for c, images in named.items() if all(has(r, c) for r in images))
        seen = Counter(c.removeprefix(P) for r in generic for f in used for c in r[f])
        result[reading] = {"tested": len(named), "drawn_in_all_named_images": len(drawn), "drawn_in_any_named_image": sum(any(has(r, c) for r in i) for c, i in named.items()),
                           "generic": dict(seen.most_common()), "drawn_and_in_generic": sorted(set(drawn) & set(seen))}  # fmt: skip
    result["ti_plant_levels"] = {f: sum(P + "ti-plant" in r[f] for r in generic) for f in (*fields, "ambiguous") if f in generic[0]}
    out[f"gap_{version}"] = result

# How far detection must differ between kinds before it alone gives the generic counts
rng = np.random.default_rng(0)


def detected(kinds_per_image, recall, draws=20_000, images=24):
    """Concepts drawn uniformly, then kept with their own recall. Returns the share of runs like the observed one."""
    n, recall = len(recall), np.asarray(recall)
    shown = rng.random((draws, images, n)).argsort(-1) < kinds_per_image
    counts = (shown & (rng.random((draws, images, n)) < recall)).sum(1)
    distinct, largest = (counts > 0).sum(1), counts.max(1)
    return {"distinct_1_or_less": float((distinct <= 1).mean()), "largest_14_or_more": float((largest >= 14).mean()), "both": float(((distinct <= 1) & (largest >= 14)).mean()), "mean_distinct": round(float(distinct.mean()), 1)}


out["detection_model"] = {
    "uniform_recall_0.37": {str(k): detected(k, [0.37] * 18) for k in (1, 2, 3)},
    "monstera_0.95_others_0.05": {str(k): detected(k, [0.95] + [0.05] * 17) for k in (1, 3, 6, 10)},
    "monstera_0.95_others_0.01": {str(k): detected(k, [0.95] + [0.01] * 17) for k in (3, 6, 10)},
}

# Scene spread and the tall plant
rep = pr4 / "results/krea2-scene-repetition"
index, d = lines(rep / "index.jsonl"), np.load(rep / "distances.npz")["distances"].astype(float)
spread = {}
for arm, form in (("turbo", "generic"), ("raw", "generic"), ("raw-g0", "generic"), ("raw-then-turbo", "generic"), ("turbo", "landforms-generic")):
    at = [i for i, r in enumerate(index) if (r["arm"], r["form"]) == (arm, form)]
    block = d[np.ix_(at, at)]
    tall = sum(bool(index[i].get("banana_like_plant")) for i in at)
    same = [i for i in at if index[i]["seed"] < 8 and index[i]["source"] == "krea2-pilot"]
    spread[f"{arm}.{form}"] = {"images": len(at), "mean": round(block[np.triu_indices(len(at), 1)].mean(), 2), "tall_flag": tall, "tall_wilson": wilson(tall, len(at)),
                               "tall_by_seed_0_to_7": [bool(index[i].get("banana_like_plant")) for i in sorted(same, key=lambda i: index[i]["seed"])]}  # fmt: skip
flags = {a: spread[f"{a}.generic"]["tall_by_seed_0_to_7"] for a in ("turbo", "raw", "raw-g0", "raw-then-turbo")}
out["scenes"] = {"spread": spread, "tall_turbo_against_raw": mcnemar(flags["turbo"], flags["raw"]), "tall_raw_then_turbo_against_raw": mcnemar(flags["raw-then-turbo"], flags["raw"])}

# Early composition, with the donor family excluded
early = pr4 / "results/krea2-early-composition"
plan, key = load(pr4 / "experiments/early-composition.json"), load(early / "blind_key.json")
rows = {key[r["image_id"]]: r for r in lines(early / "blind_labels.jsonl")}
usual, result = set(plan["usual"]), {}
KIN = {"pineapple": {"bromeliad"}, "durian": {"hibiscus", "cacao"}, "allamanda": {"frangipani"}}
new = {}
for reading, fields in (("confirmed", ("confirmed",)), ("with_probable", ("confirmed", "probable"))):
    got = lambda n: {c for f in fields for c in rows[n][f]} - usual  # noqa: B023, E731
    for arm in ("scenes", "random", "plants"):
        for filtered in (True, False):
            images = {}
            for s in range(16, 32):
                r = rows[f"{arm}.s{s}"]
                kinds = got(f"{arm}.s{s}") - got(f"unchanged.s{s}") if r["extra"]["category_adherence"] == "yes" or not filtered else set()
                images[s] = sorted(c.removeprefix(P) for c in kinds)
            if arm == "plants":
                names = {s: t.split(", ")[1] for s, t in zip(range(16, 32), plan["early_texts"]["plants"])}
                kept = {s: [k for k in v if k not in KIN.get(names[s], set())] for s, v in images.items()}
                result[f"{arm}.{reading}.{'category' if filtered else 'all'}.without_family"] = sum(map(bool, kept.values()))
            result[f"{arm}.{reading}.{'category' if filtered else 'all'}"] = {"images": sum(map(bool, images.values())), "by_seed": {s: v for s, v in images.items() if v}}
            if filtered:
                new[arm, reading] = [bool(images[s]) for s in range(16, 32)]
    result[f"scenes_against_random.{reading}"] = mcnemar(new["scenes", reading], new["random", reading])
quality = lambda arm: sum(rows[f"{arm}.s{s}"]["extra"]["technical_quality"] == "good" for s in range(16, 32))  # noqa: E731
result["good_quality"] = {a: quality(a) for a in ("unchanged", "scenes", "random", "plants")}
result["random_new_and_good"] = sum(n and rows[f"random.s{s}"]["extra"]["technical_quality"] == "good" for n, s in zip(new["random", "confirmed"], range(16, 32)))
out["early_composition"] = result

# Named states: counts of the target, by plant and seed
swaps, place = pr3 / "results/krea2-swaps", defaultdict(dict)
for folder in ("place", "place-late", "place-tokens", "place-context", "place-strength"):
    labels = {r["image_id"]: r for r in lines(swaps / folder / "blind_labels.jsonl")}
    for image, names in load(swaps / folder / "key.json").items():
        for name in names:
            if m := re.match(r"krea2-place\.turbo\.tropical-plants\.([a-z-]+)\.(.+)\.tropical-plants\.[a-z-]+\.generic\.s(\d+)$", name):
                target = P + m[1]
                place[folder + " | " + m[2]][m[1], int(m[3])] = (target in labels[image]["confirmed"], target in labels[image]["confirmed"] + labels[image]["probable"])
out["place"] = {}
for arm, cells in sorted(place.items()):
    k = sum(c for c, _ in cells.values())
    out["place"][arm] = {"confirmed": k, "with_probable": sum(p for _, p in cells.values()), "images": len(cells), "wilson": wilson(k, len(cells)),
                         "plants_with_any": len({c for (c, _), v in cells.items() if v[0]})}  # fmt: skip
cells = sorted(place["place | taps.generic-from-name-all-steps2-7"])
get = lambda arm: [place[arm][c][0] for c in cells]  # noqa: E731
late = get("place | taps.generic-from-name-all-steps2-7")
out["place_tests"] = {"steps2-7_against_0-1": mcnemar(late, get("place | taps.generic-from-name-all-steps0-1"))}
by_plant = [sum(late[i] - get("place | taps.generic-from-name-all-steps0-1")[i] for i, c in enumerate(cells) if c[0] == p) for p in sorted({c[0] for c in cells})]
signs = [sum(s * v for s, v in zip([1 if b >> i & 1 else -1 for i in range(len(by_plant))], by_plant)) for b in range(2 ** len(by_plant))]
out["place_tests"]["difference_by_plant"] = by_plant
out["place_tests"]["sign_flip_p_over_plants_one_sided"] = sum(s >= sum(by_plant) for s in signs) / len(signs)

labels = {r["image_id"]: r for r in lines(swaps / "added-tokens/blind_labels.jsonl")}
added = {}
for image, names in load(swaps / "added-tokens/key.json").items():
    for name in names:
        if m := re.search(r"tropical-plants\.([a-z-]+)\.taps\.(added-[a-z]+)\.", name):
            if m[1] != "pool":
                added.setdefault(m[2], {}).setdefault(m[1], []).append(P + m[1] in labels[image]["confirmed"])
out["added_tokens"] = {a: {"by_plant": {p: f"{sum(v)}/{len(v)}" for p, v in x.items()}, "wilson": wilson(sum(map(sum, x.values())), sum(map(len, x.values())))} for a, x in added.items()}

out["human_check_upper_bounds"] = {"confirmed_wrong_0_of_15": upper(0, 15), "absent_wrong_0_of_3": upper(0, 3)}

# Second hierarchy, other wordings, and settings
def generic_counts(folder, prefix, name_part, fields):
    key, labels = load(folder / "blind_key.json"), {r["image_id"]: r for r in lines(folder / "blind_labels.jsonl")}
    chosen = [labels[i] for n, i in key.items() if name_part in n and labels[i]["hierarchy_id"] == prefix.rstrip(".")]
    return {"images": len(chosen), **{f: dict(Counter(c.removeprefix(prefix) for r in chosen for c in r[f]).most_common()) for f in fields}}


second = pr2 / "results/krea2-second-gap-check"
both = ("confirmed", "probable")
out["other_generic_prompts"] = {
    "a natural landform": generic_counts(second, "landforms.", "landforms.generic.", both),
    "plants of the tropics": generic_counts(second, P, ".paraphrase1.", both),
}
landform_key, landform_rows = load(second / "blind_key.json"), {r["image_id"]: r for r in lines(second / "blind_labels.jsonl")}
drawn = defaultdict(list)
for n, i in landform_key.items():
    if m := re.search(r"landforms\.incategory\.([a-z-]+)\.s", n):
        drawn[m[1]].append("landforms." + m[1] in landform_rows[i]["confirmed"])
out["landforms_drawn_by_name"] = [sum(map(all, drawn.values())), len(drawn)]
settings = pr4 / "results/krea2-scene-settings"
key, rows = load(settings / "blind_key.json"), {r["image_id"]: r for r in lines(settings / "blind_labels.jsonl")}
found = defaultdict(lambda: defaultdict(Counter))
for a, b in key.items():
    name, image = (a, b) if b in rows else (b, a)
    context = re.search(r"generic\.([a-z-]+)\.s", name)
    if context:
        for f in both:
            found[context[1]][f].update(c.removeprefix(P) for c in rows[image][f])
        found[context[1]]["tall"].update([bool(rows[image]["banana_like_plant"] or P + "banana" in rows[image]["confirmed"])])
out["scene_settings"] = {c: {f: {str(k): v for k, v in n.items()} for f, n in x.items()} for c, x in found.items()}

# Schedules and rounding of the timestep to bfloat16
def sigmas(steps, mu):
    t = np.linspace(1, 1 / steps, steps)
    return exp(mu) / (exp(mu) + 1 / t - 1)


def bf16(v):
    """Round a float32 to the nearest bfloat16, ties to even."""
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    low, high = bits & 0xFFFF, bits >> 16
    high += low > 0x8000 or (low == 0x8000 and high & 1)
    return struct.unpack("<f", struct.pack("<I", high << 16))[0]


turbo, raw = sigmas(8, 1.15), sigmas(52, 0.5 + (1.15 - 0.5) * (4096 - 256) / (6400 - 256))
near = int(np.abs(raw - turbo[2]).argmin())
out["schedule"] = {
    "turbo": [round(float(s), 5) for s in turbo],
    "raw_steps_above_turbo_1": int((raw > turbo[1]).sum()), "raw_steps_above_turbo_2": int((raw > turbo[2]).sum()),
    "raw_nearest_to_turbo_2": {"index": near, "sigma": round(float(raw[near]), 5), "minus_turbo": round(float(raw[near] - turbo[2]), 5)},
    "bf16_shift_times_1000": {"turbo": [round((bf16(s) - s) * 1000, 3) for s in turbo], "raw_largest": round(max(abs(bf16(s) - s) for s in raw) * 1000, 3)},
}  # fmt: skip
output.write_text(json.dumps(out, indent=1) + "\n")
