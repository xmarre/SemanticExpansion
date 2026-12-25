"""Apply the fixed rules of the ``gap-check`` profile to blind labels.

The rules are in ``docs/experiments/krea2-baseline.md``, section "Smallest test for a whole category".
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from semantic_expansion import records

MIN_NAMED_SHARE = 2 / 3
MIN_GENERIC_LABELS = 10
FIRST_STAGE = 24

LEVELS = ("confirmed", "probable", "ambiguous")
# Levels that count as shown: in named images, in generic images. "primary" and "lenient" treat both alike.
READINGS = {
    "primary": (("confirmed",), ("confirmed",)),
    "lenient": (("confirmed", "probable"), ("confirmed", "probable")),
    "against-gap": (("confirmed",), LEVELS),
}


def read_levels(row: dict, reading: str, named: bool) -> dict:
    """Turn a four-level row into ``clear`` and ``possible``. A concept without a level is absent."""
    levels = [set(row[level]) for level in LEVELS]
    if sum(map(len, levels)) != len(set().union(*levels)):
        raise ValueError(f"{row['image_id']}: a concept has more than one level")
    counted = set().union(*(row[level] for level in READINGS[reading][0 if named else 1]))
    return {"image_id": row["image_id"], "clear": sorted(counted), "possible": sorted(set().union(*levels) - counted)}


def even_reference(counts: Sequence[int], concepts: int, draws: int = 100_000, seed: int = 0) -> np.ndarray:
    """Distinct concepts when each image keeps its count, but draws evenly without replacement."""
    rng = np.random.default_rng(seed)
    seen = np.zeros((draws, concepts), bool)
    for count in counts:
        if count:
            picked = np.argpartition(rng.random((draws, concepts)), count - 1, axis=1)[:, :count]
            np.put_along_axis(seen, picked, True, axis=1)
    return seen.sum(1)


def upper_bound(successes: int, images: int) -> float:
    """One-sided 95% Clopper-Pearson upper bound of a share."""
    low, high = successes / images, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        tail = sum(math.comb(images, k) * middle**k * (1 - middle) ** (images - k) for k in range(successes + 1))
        low, high = (middle, high) if tail > 0.05 else (low, middle)
    return 1.0 if successes == images else low


def near_zero(rows: Sequence[dict], drawn: Sequence[str], concepts: int) -> dict:
    """The rule for defaults that show almost nothing from the list. Rows need ``category_reading``.

    Rows are in seed order. The first 24 decide the scope and the reading, and later ones only add to the coverage.
    ``extra.broad_member`` marks an image that is a member only under a wider definition of the category.
    """
    n, first = len(rows), rows[:FIRST_STAGE]
    clear = [set(row["clear"]) & set(drawn) for row in rows]
    shown = sum(map(bool, clear))
    readings = Counter(row["category_reading"] for row in first)
    if set(readings) - {"member", "borderline", "other"}:
        raise ValueError(f"unknown category readings: {sorted(readings)}")
    members = readings["member"]
    result = {
        "images": n,
        "images_with_a_drawn_concept": shown,
        "upper_95": round(upper_bound(shown, n), 3),
        "shown": sorted(set().union(*clear)),
        "category_reading": dict(sorted(readings.items())),
    }
    broad = members + sum(
        row["category_reading"] != "member" and bool(row.get("extra", {}).get("broad_member")) for row in first
    )
    result["broad_members"] = broad

    def read(count: int) -> str:
        if 1 - upper_bound(len(first) - count, len(first)) > 0.5:
            return "recognized"
        return "read as something else" if upper_bound(count, len(first)) < 0.5 else "undecided"

    if sum(map(len, clear[:FIRST_STAGE])) >= MIN_GENERIC_LABELS or len(drawn) < MIN_NAMED_SHARE * concepts:
        verdict = "outside the scope of this rule"
    elif upper_bound(shown, n) < 0.2:
        verdict = "near-zero coverage"
    else:
        verdict = "low coverage, undecided"
    return {**result, "reading": read(members), "broad_reading": read(broad), "verdict": verdict}


def analyze(concepts: Sequence[str], prompts: dict[str, dict], images: Sequence[dict], labels: dict[str, dict],
            drawn: Sequence[str] | None = None) -> dict:  # fmt: skip
    """``labels`` maps image ids to rows with ``clear`` and ``possible``. Failed images count as not drawn.

    ``drawn`` lists the concepts that an earlier run drew by name. The run then needs no named images, and its
    generic images may use a paraphrase.
    """
    named: dict[str, list[bool]] = {c: [] for c in concepts}
    generic: list[dict] = []
    for image in images:
        prompt = prompts[image["prompt_id"]]
        row = labels[image["image_id"]] if image["status"] == "ok" else {"clear": [], "possible": []}
        if prompt["condition"] == "explicit":
            named[prompt["concept_id"]].append(prompt["concept_id"] in row["clear"])
        elif prompt["condition"] == ("generic" if drawn is None else "generic_paraphrase"):
            generic.append(row)
    if not generic or (drawn is None and not all(named.values())):
        raise ValueError("the run needs generic images and at least one image per named concept")
    missed = {}
    if drawn is None:
        drawn = [c for c in concepts if all(named[c])]
        missed = {c: f"{sum(named[c])} of {len(named[c])}" for c in concepts if c not in drawn}
    elif not set(drawn) <= set(concepts):
        raise ValueError("the earlier analysis covers another set of concepts")
    clear = Counter(c for row in generic for c in set(row["clear"]))
    possible = Counter(c for row in generic for c in set(row["possible"]) - set(row["clear"]))
    counts = [len(set(row["clear"]) & set(drawn)) for row in generic]
    shown = [c for c in drawn if clear[c]]
    result = {
        "concepts": len(concepts),
        "drawn_by_name": list(drawn),
        "not_drawn_by_name": missed,
        "generic_images": len(generic),
        "generic_clear": dict(sorted(clear.items(), key=lambda kv: (-kv[1], kv[0]))),
        "generic_possible_only": dict(sorted(possible.items(), key=lambda kv: (-kv[1], kv[0]))),
        "generic_labels_of_drawn_concepts": sum(counts),
        "shown_by_default": shown,
        "never_shown_upper_95": round(1 - 0.05 ** (1 / len(generic)), 3),
    }
    if len(drawn) < MIN_NAMED_SHARE * len(concepts):
        return {**result, "decision": "not testable: too few concepts are drawn by name"}
    if sum(counts) < MIN_GENERIC_LABELS:
        return {**result, "decision": "not testable: too few clear labels in generic images"}
    reference = even_reference(counts, len(drawn))
    low = float(np.quantile(reference, 0.025))
    result["even_reference"] = {
        "mean": round(float(reference.mean()), 1),
        "lower_2.5_percent": low,
        "share_at_or_below_observed": float((reference <= len(shown)).mean()),
    }
    if 2 * len(shown) >= len(drawn):
        decision = "gap refuted"
    elif len(shown) < low:
        decision = "gap supported"
    else:
        decision = "undecided"
    return {**result, "decision": decision}


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="folder with prompts.jsonl and images.jsonl")
    parser.add_argument("labels", type=Path)
    parser.add_argument("--key", type=Path, help="JSON object from image id to blind id")
    parser.add_argument("--hierarchy", type=Path, default=root / "concepts" / "tropical-plants.json")
    parser.add_argument("--reading", choices=READINGS, help="for labels with the levels " + ", ".join(LEVELS))
    parser.add_argument("--prompt", help="prompt id; applies both rules to its images only, needs --named-from")
    parser.add_argument("--named-from", type=Path, help="analysis with drawn_by_name; tests the paraphrase images")
    args = parser.parse_args(argv)
    hierarchy = records.load("concept_hierarchy", args.hierarchy)[0]
    prompts = {p["prompt_id"]: p for p in records.load("prompt", args.run / "prompts.jsonl")}
    images = records.load("image", args.run / "images.jsonl")
    prompts = {k: p for k, p in prompts.items() if p["hierarchy_id"] == hierarchy["hierarchy_id"]}
    images = [i for i in images if i["prompt_id"] in prompts]
    rows = [json.loads(line) for line in args.labels.read_text("utf-8").splitlines() if line.strip()]
    labels = {row["image_id"]: row for row in rows}
    if len(labels) != len(rows):
        raise ValueError("an image has more than one label row")
    if args.key:
        labels = {image: labels[blind] for image, blind in json.loads(args.key.read_text("utf-8")).items()}
    if args.reading:
        condition = {i["image_id"]: prompts[i["prompt_id"]]["condition"] for i in images}
        levels = {i: read_levels(labels[i], args.reading, c == "explicit") for i, c in condition.items() if i in labels}
        labels = {i: {**labels[i], **row} for i, row in levels.items()}
    listed = {c["concept_id"] for c in hierarchy["concepts"]}
    unknown = {c for i in images if i["status"] == "ok" for row in [labels[i["image_id"]]] for c in (*row["clear"], *row["possible"])} - listed
    if unknown:
        raise ValueError(f"labels name unlisted concepts: {sorted(unknown)}")
    concepts = [c["concept_id"] for c in hierarchy["concepts"] if not c["withheld"]]
    drawn = json.loads(args.named_from.read_text("utf-8"))["drawn_by_name"] if args.named_from else None
    if args.prompt:
        if drawn is None or args.prompt not in prompts:
            parser.error("--prompt needs --named-from and a prompt id of this run and hierarchy")
        rows = [labels[i["image_id"]] for i in sorted(images, key=lambda i: i["seed"])
                if i["prompt_id"] == args.prompt and i["status"] == "ok"]  # fmt: skip
        # Wordings are never pooled, so the category rules see only the images of this prompt too.
        images = [i for i in images if i["prompt_id"] == args.prompt]
        result = {
            "near_zero_rule": near_zero(rows, drawn, len(concepts)),
            "category_rule": analyze(concepts, prompts, images, labels, drawn),
        }
        if args.reading == "against-gap":
            for part, field in (("near_zero_rule", "verdict"), ("category_rule", "decision")):
                result[part][field] = "none: upper limit for the concepts shown by default"
        print(json.dumps(result, indent=2))
        return 0
    result = analyze(concepts, prompts, images, labels, drawn)
    if args.reading == "against-gap":
        # One undecided plant counts once per lookalike here, so this is an upper limit and not a verdict.
        result["decision"] = "none: upper limit for the plants shown by default"
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
