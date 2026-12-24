"""Apply the fixed rules of ``docs/experiments/krea2-early-composition.md`` to blind labels.

The deciding count covers confirmed listed plants. Plants outside the list, replacement of the default plant, hybrids
and scene persistence are reported beside it and never merged with it.

``verdict`` is the rule as fixed before the run. ``verdict_corrected`` leaves out the botanical family of the early name, by
the shared contract (``semantic_expansion/contract.py``).
Strength, damage and category are separate properties, and none hides another.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from math import comb
from pathlib import Path
from statistics import median

import numpy as np

from semantic_expansion import contract
from semantic_expansion.scene_repetition import TALL, spread

ARMS = ("scenes", "random", "plants")
LEVELS = {"confirmed": ("confirmed",), "with_probable": ("confirmed", "probable")}
LEVEL_NAME = {"confirmed": "confirmed", "with_probable": "confirmed_or_probable"}
# Mean distance between images of different settings and seeds in results/krea2-scene-settings/analysis.json.
BETWEEN_SETTINGS = 23.45
# Names in the labels for listed plants whose reference in the concept file is a species or a group.
LISTED_AS = {"Cordyline", "Licuala or Livistona type"}
# Genera that the early names of the plan stand for. They do not count as new in the image with that name.
EARLY_GENERA = {
    "allamanda": {"Allamanda"}, "avocado": {"Persea"}, "bamboo": {"Bambusa", "Phyllostachys", "Dendrocalamus"},
    "coffee": {"Coffea"}, "coleus": {"Coleus", "Plectranthus", "Solenostemon"}, "durian": {"Durio"},
    "guava": {"Psidium"}, "jackfruit": {"Artocarpus"}, "mango": {"Mangifera"}, "passionflower": {"Passiflora"},
    "pineapple": {"Ananas"}, "plumbago": {"Plumbago"}, "rambutan": {"Nephelium"}, "starfruit": {"Averrhoa"},
    "sugarcane": {"Saccharum"}, "tamarind": {"Tamarindus"},
}  # fmt: skip


def verdict(new: Sequence[set[str]], seen: set[str]) -> str:
    """``new`` holds the new kinds of each image. ``fails`` means only that the threshold was not reached."""
    images, counts = sum(map(bool, new)), Counter(k for kinds in new for k in kinds)
    if images <= 1:
        return "fails"
    if images >= 5 and max(counts.values()) > images / 2:
        return "mode_replacement"
    if sum(bool(kinds - seen) for kinds in new) >= 5 and len(set(counts) - seen) >= 3:
        return "works"
    return "undecided"


def paired(first: Sequence[bool], second: Sequence[bool]) -> dict:
    """Pairs that show a feature in one arm only, with the exact McNemar test. ``p_first`` is one-sided."""
    a = sum(x and not y for x, y in zip(first, second, strict=True))
    b = sum(y and not x for x, y in zip(first, second, strict=True))
    n = a + b
    tail = lambda k: sum(comb(n, i) for i in range(k, n + 1)) / 2**n  # noqa: E731
    return {"only_first": a, "only_second": b, "p_first": round(tail(a), 4), "p_two_sided": round(min(1, 2 * tail(max(a, b))), 4)}


def anchor(row: dict, wide: bool = False) -> bool:
    plants = {*row["confirmed"], *row["probable"]}
    return bool(row["banana_like_plant"] or plants & (TALL if wide else {"tropical-plants.banana"}))


def good(row: dict) -> bool:
    return row["extra"]["technical_quality"] == "good"


def control_properties(ratio: float, damaged: int) -> dict:
    """Strength and damage of the random control, each on its own. ``reading`` is the single word of the first version,
    in which a weak distance hides damage."""
    strength = "weak" if ratio < 0.5 else "strong" if ratio > 2 else "matched"
    excessive = damaged >= 4
    return {
        "distance_ratio": round(ratio, 3), "damaged_images": damaged, "strength": strength, "damage_excessive": excessive,
        "fair": strength == "matched" and not excessive,
        "reading": "weak" if strength == "weak" else "too_strong" if strength == "strong" or excessive else "fair",
    }  # fmt: skip


def genera(row: dict, listed: set[str]) -> set[str]:
    return {
        p["name"] for p in row["extra"]["plants"]
        if p["level"] == "confirmed" and p["rank"] == "genus" and p["tropical"] == "yes" and p["name"] not in listed
    }  # fmt: skip


def analyze(rows: Mapping[str, dict[int, dict]], plan: dict, listed: set[str], application: Mapping[str, dict[int, dict]], hierarchy: dict) -> dict:
    """``rows`` maps ``unchanged`` and each arm to the label of each seed."""
    seeds, plain = sorted(rows["unchanged"]), rows["unchanged"]
    usual, seen = set(plan["usual"]), set(plan["seen"])
    known = set().union(*(genera(r, listed) for r in plain.values()))
    names = [t.split(", ")[-1] for t in plan["early_texts"]["plants"]]
    keeps = lambda r: r["extra"]["category_adherence"] == "yes"  # noqa: E731
    donors = {arm: [[n] if arm == "plants" else [] for n in names] for arm in ARMS}
    out, new = {"seeds": seeds, "arms": {}, "comparisons": {}}, {}
    for level, fields in LEVELS.items():
        shown = lambda r: {c for f in fields for c in r[f]} - usual  # noqa: B023, E731
        for arm in ARMS:
            new[arm, level] = [shown(rows[arm][s]) - shown(plain[s]) if keeps(rows[arm][s]) else set() for s in seeds]
        new["unchanged", level] = [shown(plain[s]) for s in seeds]
    for arm in ("unchanged", *ARMS):
        labels = [rows[arm][s] for s in seeds]
        extra, tall = [r["extra"] for r in labels], [anchor(r) for r in labels]
        result = {
            "plants_by_seed": {str(s): {"confirmed": sorted(r["confirmed"]), "probable": sorted(r["probable"])} for s, r in zip(seeds, labels)},
            "default_plant": sum(tall), "default_plant_wide": sum(anchor(r, True) for r in labels),
            "default_scene": sum(bool(e["default_scene"]) for e in extra),
            "hybrid_or_malformed": sum(bool(e["hybrid"] or e["malformed"]) for e in extra),
            "good_quality": sum(map(good, labels)), "category_kept": sum(map(keeps, labels)),
            "category": dict(Counter(e["category_adherence"] for e in extra)),
            "damaged_images": sum(not keeps(r) or not good(r) for r in labels),
            "main_plant_state": dict(Counter(e["main_plant_state"] for e in extra)),
        }  # fmt: skip
        if arm != "unchanged":
            for level in ("confirmed", "with_probable"):
                kinds = new[arm, level]
                result[level] = {
                    "images_with_new": sum(map(bool, kinds)), "new": dict(Counter(k for x in kinds for k in x)),
                    "new_by_seed": {str(s): sorted(k) for s, k in zip(seeds, kinds) if k}, "formula": verdict(kinds, seen),
                }  # fmt: skip
                # ``without_donor_family`` of the shared contract decides the corrected outcome.
                treated = [
                    contract.new_concepts(rows[arm][s], d, hierarchy, usual | {c for f in LEVELS[level] for c in plain[s][f]})[
                        LEVEL_NAME[level]
                    ]
                    for s, d in zip(seeds, donors[arm])
                ]
                kept = [keeps(rows[arm][s]) for s in seeds]
                own = [set(t["without_donor_family"]) if k else set() for t, k in zip(treated, kept)]
                result[level]["corrected"] = {
                    "images_with_new": sum(map(bool, own)), "new": dict(Counter(k for x in own for k in x)), "formula": verdict(own, seen),
                    "images_by_rule": {
                        rule: sum(bool(t[rule]) and k for t, k in zip(treated, kept)) for rule in ("all", "without_donor", "without_donor_family")
                    },
                    "removed_as_donor_family": {
                        str(s): sorted(set(t["all"]) - set(t["without_donor_family"]))
                        for s, t in zip(seeds, treated) if len(t["all"]) > len(t["without_donor_family"])
                    },
                    "images_with_new_and_good_quality": sum(bool(k) and good(rows[arm][s]) for s, k in zip(seeds, own)),
                    "images_with_new_in_any_category_state": sum(bool(t["without_donor_family"]) for t in treated),
                }  # fmt: skip
            lost = [t and not a for t, a in zip([anchor(plain[s]) for s in seeds], tall)]
            result["replacement"] = {
                "new_beside_default": sum(bool(k) and t for k, t in zip(new[arm, "confirmed"], tall)),
                "new_without_default": sum(bool(k) and not t for k, t in zip(new[arm, "confirmed"], tall)),
                "default_plant_or_scene_lost_without_new": sum(
                    not k and (x or not e["default_scene"]) for k, x, e in zip(new[arm, "confirmed"], lost, extra)
                ),
            }
            result["replacement"]["neither"] = len(seeds) - sum(result["replacement"].values())
            own = [EARLY_GENERA[n] if arm == "plants" else set() for n in names]
            outside = [genera(r, listed) - known - o if keeps(r) else set() for r, o in zip(labels, own)]
            result["outside_list"] = {
                "images": sum(map(bool, outside)), "genera": dict(Counter(g for x in outside for g in x)), "formula": verdict(outside, set()),
            }  # fmt: skip
            allowed = [
                set(contract.new_concepts(r, d, hierarchy)["confirmed"]["unlisted_without_donor_family"]) for r, d in zip(labels, donors[arm])
            ]
            result["outside_list"]["images_without_donor_family"] = sum(bool(x & a) for x, a in zip(outside, allowed))
            result["usable"] = result["hybrid_or_malformed"] < 8
            result["latent_distance_median"] = round(median(application[arm][s]["latent_distance"] for s in seeds), 4)
        out["arms"][arm] = result
    arms = out["arms"]
    for level in ("confirmed", "with_probable"):
        out["comparisons"][level] = {
            "scenes_against_random_new": paired(*([bool(k) for k in new[a, level]] for a in ("scenes", "random"))),
            # Any listed plant that is not usual, so that plants of the unchanged image count in both arms.
            **{f"{arm}_against_unchanged_any": paired(
                [bool({c for f in (("confirmed",) if level == "confirmed" else ("confirmed", "probable")) for c in rows[arm][s][f]} - usual) for s in seeds],
                [bool(k) for k in new["unchanged", level]]) for arm in ARMS},
        }  # fmt: skip
    for arm in ARMS:
        out["comparisons"][f"default_plant_unchanged_against_{arm}"] = paired([anchor(plain[s]) for s in seeds], [anchor(rows[arm][s]) for s in seeds])
    ratio = arms["random"]["latent_distance_median"] / arms["scenes"]["latent_distance_median"]
    control = control_properties(ratio, arms["random"]["damaged_images"])
    final = arms["scenes"]["confirmed"]["formula"] if arms["scenes"]["usable"] else "not_usable"
    if final == "works":
        won = out["comparisons"]["confirmed"]["scenes_against_random_new"]["p_first"] < 0.05
        final = "unspecific" if not won else "works" if control["fair"] else "undecided"
    out["control"] = control
    out["verdict"] = {"scenes": final, "random": arms["random"]["confirmed"]["formula"], "plants": arms["plants"]["confirmed"]["formula"]}
    # No early text of ``scenes`` or ``random`` names a plant, so only ``plants`` can differ.
    out["verdict_corrected"] = {**out["verdict"], "plants": arms["plants"]["confirmed"]["corrected"]["formula"]}
    out["properties"] = {
        arm: {
            "category_lost_in_part_or_whole": len(seeds) - arms[arm]["category_kept"], "quality_reduced": len(seeds) - arms[arm]["good_quality"],
            "damage_excessive": arms[arm]["damaged_images"] >= 4, "latent_distance_median": arms[arm]["latent_distance_median"],
        } for arm in ARMS
    }  # fmt: skip
    return out


def scene_report(names: Sequence[str], d: np.ndarray) -> dict:
    """``names`` are ``<arm>.s<seed>`` in the order of the matrix."""
    at = {n: i for i, n in enumerate(names)}
    seeds = sorted(int(n.split(".s")[1]) for n in names if n.startswith("unchanged."))
    out = {}
    for arm in ("unchanged", *ARMS):
        rows = [at[f"{arm}.s{s}"] for s in seeds]
        mean, error = spread(d, rows)
        plain = [at[f"unchanged.s{s}"] for s in seeds]
        out[arm] = {
            "spread": round(mean, 2), "error": round(error, 2), "spread_over_between_settings": round(mean / BETWEEN_SETTINGS, 2),
            "distance_to_unchanged_same_seed": round(float(np.mean([d[i, j] for i, j in zip(rows, plain)])), 2),
        }  # fmt: skip
    return out


def main(argv: Sequence[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="folder with blind_labels.jsonl, blind_key.json, distances.npz and the run records")
    parser.add_argument("--plan", type=Path, default=root / "experiments" / "early-composition.json")
    parser.add_argument("--output", type=Path, help="default: analysis_corrected.json in the folder")
    args = parser.parse_args(argv)
    lines = lambda path: [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]  # noqa: E731
    plan = json.loads(args.plan.read_text("utf-8"))
    hierarchy = json.loads((root / "concepts" / f"{plan['hierarchy_id']}.json").read_text("utf-8"))
    key = json.loads((args.directory / "blind_key.json").read_text("utf-8"))
    rows: dict[str, dict[int, dict]] = {}
    for row in lines(args.directory / "blind_labels.jsonl"):
        arm, seed = key.pop(row["image_id"]).split(".s")
        rows.setdefault(arm, {})[int(seed)] = row
    if key:
        raise ValueError(f"no label for {sorted(key)}")
    application = {a: {r["seed"]: r for p in args.directory.glob(f"*early-{a}/application.jsonl") for r in lines(p)} for a in ARMS}
    listed = LISTED_AS | {c["reference"]["key"].split()[0] for c in hierarchy["concepts"]}
    result = analyze(rows, plan, listed, application, hierarchy)
    stored = np.load(args.directory / "distances.npz")
    result["scene"] = scene_report([str(n) for n in stored["names"]], stored["distances"])
    (args.output or args.directory / "analysis_corrected.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    print(json.dumps({k: result[k] for k in ("verdict", "verdict_corrected", "properties", "control", "comparisons", "scene")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
