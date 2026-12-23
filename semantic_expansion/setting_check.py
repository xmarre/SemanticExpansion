"""Apply the fixed rules of ``docs/experiments/krea2-scene-settings.md`` to blind labels of the ``scene-settings`` run."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from semantic_expansion import scene_repetition

CONTROL = "neutral"
# Not accessible by name at the level confirmed, or already present in the generic images of the gap check.
NOT_MISSING = {"monstera", "bird-of-paradise", "philodendron", "coconut-palm"}
TALL = ("banana", "bird-of-paradise", "travellers-palm", "heliconia")
ANCHORS = {"flag only": (), "rule": ("banana",), "wide": TALL}  # "rule" decides


def missing_concepts(hierarchy: dict) -> set[str]:
    prefix = hierarchy["hierarchy_id"] + "."
    return {c["concept_id"] for c in hierarchy["concepts"] if not c["withheld"]} - {prefix + c for c in NOT_MISSING}


def verdict(plants: dict[str, set[str]], anchor: int) -> str:
    """``plants`` maps each context to its confirmed missing plants. ``anchor`` counts the setting images with it."""
    settings = {c: p for c, p in plants.items() if c != CONTROL}
    found = set().union(*settings.values())
    if len(found) >= 4 and sum(map(bool, settings.values())) >= 2 and len(plants.get(CONTROL, ())) <= 1:
        return "context changes coverage"
    if len(found) <= 1:
        return "plant set is fixed" if anchor >= 24 else "only the scene moves"
    return "undecided"


def analyze(rows: Sequence[dict], missing: set[str]) -> dict:
    """``rows`` are four-level labels with an added ``context``."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["context"]].append(row)
    plants, report = {}, {}
    for context, images in sorted(groups.items()):
        confirmed = Counter(c for r in images for c in r["confirmed"])
        probable = Counter(c for r in images for c in r["probable"])
        plants[context] = set(confirmed) & missing
        report[context] = {
            "images": len(images),
            "confirmed": dict(confirmed.most_common()),
            "probable": dict(probable.most_common()),
            "missing_plants_confirmed": sorted(plants[context]),
            "missing_plants_confirmed_or_probable": sorted((set(confirmed) | set(probable)) & missing),
            "anchor": {name: sum(_anchor(r, extra) for r in images) for name, extra in ANCHORS.items()},
            "plants_too_small": sum("too small" in r.get("note", "") for r in images),
        }
    settings = [c for c in report if c != CONTROL]
    anchor = {name: sum(report[c]["anchor"][name] for c in settings) for name in ANCHORS}
    lenient = {c: set(report[c]["missing_plants_confirmed_or_probable"]) for c in report}
    return {
        "verdict": verdict(plants, anchor["rule"]),
        "sensitivity": {
            "confirmed or probable": verdict(lenient, anchor["rule"]),
            **{f"anchor: {name}": verdict(plants, count) for name, count in anchor.items()},
        },
        "setting_images": sum(report[c]["images"] for c in settings),
        "missing_plants_in_settings": sorted(set().union(*(plants[c] for c in settings))),
        "anchor_in_settings": anchor,
        "contexts": report,
    }


def _anchor(row: dict, extra: Sequence[str]) -> bool:
    named = {c.split(".")[-1] for c in (*row["confirmed"], *row["probable"])}
    return bool(row["banana_like_plant"] or named.intersection(extra))


def scene_report(names: Sequence[str], d: np.ndarray) -> dict:
    """Raw and normalized scene distance. Names are ``<context>.s<seed>``; ``no-phrase`` is the unchanged prompt."""
    context, seeds = zip(*((c, int(s)) for c, s in (n.rsplit(".s", 1) for n in names)))
    seeds = np.array(seeds)
    groups = {c: [i for i, x in enumerate(context) if x == c] for c in dict.fromkeys(context)}
    between = scene_repetition.unlike(d, [g for c, g in groups.items() if c not in (CONTROL, "no-phrase")], seeds)
    out = {}
    for c, rows in groups.items():
        mean, error = scene_repetition.spread(d, rows)
        out[c] = {
            "images": len(rows),
            "spread": round(mean, 2),
            "error": round(error, 2),
            "spread_over_between_settings": round(mean / between, 2),
            "distance_to_no_phrase_other_seeds": round(
                scene_repetition.to_reference(d, rows, groups["no-phrase"], seeds), 2
            ),
        }
    return {"distance_between_different_settings": round(between, 2), "contexts": out}


def main(argv: Sequence[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("key", type=Path, help="JSON: run and image name to blind id")
    parser.add_argument("--distances", type=Path, help="scene distances with image names, .npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    labels = {r["image_id"]: r for r in map(json.loads, args.labels.read_text("utf-8").splitlines())}
    key = json.loads(args.key.read_text("utf-8"))
    if set(key.values()) != set(labels):
        parser.error("labels and key do not hold the same images")
    rows = [{**labels[blind], "context": name.split(".")[-2]} for name, blind in key.items()]
    hierarchy = json.loads((root / "concepts" / "tropical-plants.json").read_text("utf-8"))
    result = analyze(rows, missing_concepts(hierarchy))
    if args.distances:
        with np.load(args.distances) as stored:
            result["scene_distance"] = scene_report(stored["names"].tolist(), stored["distances"].astype(np.float64))
    text = json.dumps(result, indent=1) + "\n"
    args.output.write_text(text, "utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
