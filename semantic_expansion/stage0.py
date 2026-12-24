"""Apply the fixed rules of ``docs/experiments/krea2-stage0.md`` to blind labels.

Input: visual labels with anonymous image ids, and a key that maps each id to its arm and seed.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from semantic_expansion import contract, records

BASELINE = "turbo-native"
COMPARED = ("raw-then-turbo", "raw-then-turbo-2", "turbo-sda", "turbo-cads-independent", "turbo-cads-shared",
            "turbo-cads-independent-late", "turbo-cads-shared-late", "raw-native")  # fmt: skip
SCREEN_NET, CONFIRM_ALPHA, MIN_KINDS = 3, 0.05, 3
# Kinds that Turbo already showed under the generic prompt before this experiment.
USUAL = {"banana", "monstera", "ti-plant", "croton", "calathea", "philodendron"}
# Without a flower or fruit these look like the usual banana-like plant.
LOOKALIKES = {"bird-of-paradise", "travellers-palm", "heliconia"}
# Only a confirmed label counts for these as another kind. Unchanged Turbo images gave the last two at the probable level.
NEED_CONFIRMED = LOOKALIKES | {"fan-palm", "Dieffenbachia"}
HARM_LIMIT = {"screen": 2, "confirm": 3}
# Open names that mean a listed concept.
SAME = {"Alocasia": "alocasia", "Ananas": "bromeliad", "Bird of paradise": "bird-of-paradise", "Calathea": "calathea", "Carica": "papaya",
        "Codiaeum": "croton", "Cordyline": "ti-plant", "Heliconia": "heliconia", "Lantana": "lantana",
        "Licuala or Livistona type": "fan-palm", "Monstera": "monstera",
        "Musa": "banana", "Phalaenopsis": "moth-orchid", "Philodendron": "philodendron", "Strelitzia": "bird-of-paradise",
        "Theobroma": "cacao", "Bromeliaceae": "bromeliad"}  # fmt: skip


def kinds(label: Mapping, reading: str) -> set[str]:
    """Distinct kinds of one image. A listed concept and its open name are one kind. Names above genus rank do not count."""
    levels = contract.LEVELS[reading]
    prefix = label["hierarchy_id"] + "."
    found = {c.removeprefix(prefix) for level in levels for c in label[level]}
    for plant in (label.get("extra") or {}).get("plants", []):
        name = plant["name"]
        if plant["level"] in levels and plant.get("tropical") != "no" and (name in SAME or plant["rank"] != "family"):
            found.add(SAME.get(name, name))
    return found


def harmed(label: Mapping) -> bool:
    extra = label.get("extra") or {}
    lost = extra.get("category_adherence", "yes") == "no" or label.get("category_reading") == "other"
    return lost or bool(extra.get("malformed")) or extra.get("technical_quality") == "bad"


def additional(label: Mapping, reading: str) -> set[str]:
    """Kinds beyond the usual ones. A harmed image is no evidence for a valid kind."""
    if harmed(label):
        return set()
    sure = kinds(label, "confirmed")
    return {k for k in kinds(label, reading) - USUAL if k not in NEED_CONFIRMED or k in sure}


def mcnemar(gained: int, lost: int) -> float:
    """One-sided exact p value for more gained than lost pairs."""
    n = gained + lost
    return sum(math.comb(n, k) for k in range(gained, n + 1)) / 2**n


def wilson(x: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    middle, half = (x + z * z / 2) / (n + z * z), z * math.sqrt(x * (n - x) / n + z * z / 4) / (n + z * z)
    return max(0.0, middle - half), min(1.0, middle + half)


def paired_interval(both: int, gained: int, lost: int, neither: int) -> tuple[float, float]:
    """95% interval for the difference of two paired shares (Newcombe 1998, method 10)."""
    n = both + gained + lost + neither
    x1, x2 = both + gained, both + lost
    p1, p2 = x1 / n, x2 / n
    (l1, u1), (l2, u2) = wilson(x1, n), wilson(x2, n)
    margins = x1 * (n - x1) * x2 * (n - x2)
    cross = both * neither - gained * lost
    if cross > 0:
        cross = max(cross - n / 2, 0)
    phi = cross / math.sqrt(margins) if margins else 0.0
    low = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    high = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return round(p1 - p2 - low, 3), round(p1 - p2 + high, 3)


def distinct_test(arm: Sequence[set], base: Sequence[set], draws: int = 20_000, seed: int = 0) -> float:
    """One-sided p value for more distinct kinds in ``arm``: exchange the two images of random pairs."""
    names = sorted(set().union(*arm, *base))
    if not names:
        return 1.0
    a, b = (np.array([[n in s for n in names] for s in x]) for x in (arm, base))
    swap = np.random.default_rng(seed).random((draws, len(a), 1)) < 0.5
    difference = np.where(swap, b, a).any(1).sum(1) - np.where(swap, a, b).any(1).sum(1)
    observed = int(a.any(0).sum()) - int(b.any(0).sum())
    return round((1 + int((difference >= observed).sum())) / (draws + 1), 4)


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    adjusted, floor = {}, 0.0
    for i, (name, p) in enumerate(sorted(p_values.items(), key=lambda x: x[1])):
        floor = max(floor, min(1.0, p * (len(p_values) - i)))
        adjusted[name] = round(floor, 5)
    return adjusted


def describe(labels: Sequence[Mapping], reading: str) -> dict:
    """The separate outcome measures of one arm. No measure replaces another."""
    extra = [x.get("extra") or {} for x in labels]
    found, new = [kinds(x, reading) for x in labels], [additional(x, reading) for x in labels]
    counts = Counter(k for s in found for k in s)
    anchor = {"banana", *LOOKALIKES}
    return {
        "images": len(labels),
        "images_with_additional_kind": sum(map(bool, new)),
        "additional_kinds": dict(Counter(k for s in new for k in sorted(s)).most_common()),
        "all_kinds": dict(counts.most_common()),
        "mean_kinds_per_image": round(sum(map(len, found)) / len(labels), 3),
        "most_frequent_kind_images": max(counts.values(), default=0),
        "banana_like_images": sum(bool(x.get("banana_like_plant")) or bool(s & anchor) for x, s in zip(labels, found)),
        "category_not_kept": sum(e.get("category_adherence", "yes") != "yes" for e in extra),
        "quality": dict(Counter(e.get("technical_quality", "unrecorded") for e in extra)),
        "harmed": sum(map(harmed, labels)),
        "malformed": sum(bool(e.get("malformed")) for e in extra),
        "hybrid": sum(bool(e.get("hybrid")) for e in extra),
        "default_scene": sum(bool(e.get("default_scene")) for e in extra),
    }


def analyze(labels: Sequence[Mapping], key: Mapping[str, Mapping], stage: str) -> dict:
    if not all(x["blind"] for x in labels):
        raise records.RecordError("a label without blinding cannot decide Stage 0")
    by_id = {x["image_id"]: x for x in labels}
    if len(by_id) != len(labels) or by_id.keys() != key.keys():
        raise records.RecordError("labels and key must hold the same image ids, once each")
    arms: dict[str, dict[int, Mapping]] = {}
    for image_id, entry in key.items():
        if entry["seed"] in arms.setdefault(entry["arm"], {}):
            raise records.RecordError(f"{entry['arm']} has seed {entry['seed']} twice")
        arms[entry["arm"]][entry["seed"]] = by_id[image_id]
    base = arms[BASELINE]
    result = {"stage": stage, "readings": {}}
    for reading in contract.LEVELS:
        described = {a: describe([rows[s] for s in sorted(rows)], reading) for a, rows in arms.items()}
        tests = {}
        for arm in (a for a in COMPARED if a in arms):
            if arms[arm].keys() != base.keys():
                raise records.RecordError(f"{arm} and {BASELINE} have different seeds")
            pairs = [(additional(arms[arm][s], reading), additional(base[s], reading)) for s in sorted(base)]
            both, gained, lost = (sum(f(a, b) for a, b in pairs) for f in (
                lambda a, b: bool(a and b), lambda a, b: bool(a and not b), lambda a, b: bool(b and not a)))  # fmt: skip
            tests[arm] = {
                "gained": gained,
                "lost": lost,
                "difference_interval_95": paired_interval(both, gained, lost, len(pairs) - both - gained - lost),
                "p": round(mcnemar(gained, lost), 5),
                "distinct_additional": [len(set().union(*side)) for side in zip(*pairs)],
                "distinct_p": distinct_test(*zip(*pairs)),
            }
        adjusted = holm({a: t["p"] for a, t in tests.items()})
        for arm, test in tests.items():
            test["net_harmed"] = described[arm]["harmed"] - described[BASELINE]["harmed"]
            test["usable"] = test["net_harmed"] <= HARM_LIMIT[stage]
            new_kinds = test["distinct_additional"][0] - test["distinct_additional"][1]
            if stage == "screen":
                test["advances"] = test["gained"] - test["lost"] >= SCREEN_NET
            else:
                test["p_holm"] = adjusted[arm]
                test["more_images"] = adjusted[arm] <= CONFIRM_ALPHA
                test["more_kinds"] = new_kinds >= MIN_KINDS
                test["coverage_gain"] = test["more_images"] and test["more_kinds"]
        result["readings"][reading] = {"arms": described, "against_baseline": tests}
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("key", type=Path, help='JSON: {"image id": {"arm": ..., "seed": ...}}')
    parser.add_argument("--stage", choices=("screen", "confirm"), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = analyze(records.load("visual_label", args.labels), json.loads(args.key.read_text("utf-8")), args.stage)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(text, "utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
