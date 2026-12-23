"""Score the arms of one swap pair from judged runs.

An image counts as showing the target concept when the judge names it in the whole image or in any crop. A missed name
is possible, so a rate is a lower estimate. Failed images stay in the denominator.

``layout_pair`` describes the coarse layout separately. It needs no judge and says nothing about concepts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import numpy as np

from semantic_expansion import records

Z95 = 1.959964


def shown_concepts(judgment: dict) -> set[str]:
    entities = (judgment["identity"] or {"entities": []})["entities"]
    return {e["concept_id"] for e in entities if e["concept_id"] is not None}


def wilson(k: int, n: int) -> tuple[float, float]:
    centre, spread = k / n + Z95**2 / (2 * n), Z95 * math.sqrt(k / n * (1 - k / n) / n + Z95**2 / (4 * n * n))
    return max(0.0, (centre - spread) / (1 + Z95**2 / n)), min(1.0, (centre + spread) / (1 + Z95**2 / n))


def paired_difference(first: Sequence[bool], second: Sequence[bool]) -> dict:
    """Difference of two rates over equal seeds, with Newcombe's score interval for paired proportions."""
    n = len(first)
    if n == 0 or n != len(second):
        raise ValueError("both arms need the same non-empty seeds")
    a = sum(x and y for x, y in zip(first, second))
    b, c = sum(first) - a, sum(second) - a
    d = n - a - b - c
    p1, p2 = (a + b) / n, (a + c) / n
    (l1, u1), (l2, u2) = wilson(a + b, n), wilson(a + c, n)
    margin = (a + b) * (c + d) * (a + c) * (b + d)
    # Newcombe's continuity correction applies only to a positive association.
    cross = a * d - b * c
    phi = 0.0 if margin == 0 else (max(cross - n / 2, 0.0) if cross > 0 else cross) / math.sqrt(margin)
    lower = math.sqrt(max((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2, 0.0))
    upper = math.sqrt(max((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2, 0.0))
    return {"estimate": p1 - p2, "low": p1 - p2 - lower, "high": p1 - p2 + upper, "level": 0.95}


def load_shown(run_dir: Path, judge_id: str) -> dict[str, dict[int, set[str]]]:
    """Return the shown concepts for each prompt and seed. Every generated image needs a judgment."""
    path = run_dir / "judgments" / f"{judge_id}.jsonl"
    judged = {j["image_id"]: shown_concepts(j) for j in records.load("judgment", path)}
    result: dict[str, dict[int, set[str]]] = {}
    for image in records.load("image", run_dir / "images.jsonl"):
        if image["status"] == "ok" and image["image_id"] not in judged:
            raise records.RecordError(f"{image['image_id']} has no judgment")
        result.setdefault(image["prompt_id"], {})[image["seed"]] = judged.get(image["image_id"], set())
    return result


def score_pair(runs: Path, prefix: str, pair_id: str, judge_id: str) -> dict:
    """Compare every judged arm of ``pair_id`` with its controls and with the unchanged recipient prompt."""
    reference = load_shown(runs / f"{prefix}.{pair_id}.reference", judge_id)
    arms, found = {}, {}
    for path in sorted(runs.glob(f"{prefix}.{pair_id}.*/intervention.json")):
        record = records.load("intervention", path)[0]
        arms[record["intervention_id"]] = record
        found[record["intervention_id"]] = load_shown(path.parent, judge_id)[record["recipient_prompt_id"]]
    if not arms:
        raise records.RecordError(f"no arms found for {prefix}.{pair_id}")

    def hits(by_seed: dict[int, set[str]], seeds: Sequence[int]) -> list[bool]:
        return [pair_id in by_seed[s] for s in seeds]

    def compare(first: dict, second: dict) -> dict:
        if first.keys() != second.keys():
            raise records.RecordError("two compared arms have different seeds")
        seeds = sorted(first)
        return paired_difference(hits(first, seeds), hits(second, seeds))

    def summary(by_seed: dict) -> dict:
        shown = sum(hits(by_seed, sorted(by_seed)))
        return {"shown": shown, "n": len(by_seed), "rate": shown / len(by_seed), "interval": wilson(shown, len(by_seed))}

    result = {}
    for name, record in arms.items():
        entry = {**summary(found[name]), "role": record["role"], "claim": record["claim"]}
        entry["minus_unchanged"] = compare(found[name], reference[record["recipient_prompt_id"]])
        absent = [c["intervention_id"] for c in record["controls"] if c["intervention_id"] not in found]
        if absent:
            entry["missing_controls"] = absent
        entry["minus_controls"] = [
            {**c, "difference": compare(found[name], found[c["intervention_id"]])}
            for c in record["controls"]
            if c["intervention_id"] in found
        ]
        result[name] = entry
    return {
        "target": pair_id,
        "judge_id": judge_id,
        "corrected_for_judge_error": False,
        "unchanged": {prompt: summary(by_seed) for prompt, by_seed in reference.items()},
        "arms": result,
    }


def sign_test(first: Sequence[bool], second: Sequence[bool]) -> float:
    """One-sided exact probability of at least this many seeds in favor of ``first``, if neither arm is better."""
    wins = sum(a and not b for a, b in zip(first, second, strict=True))
    n = wins + sum(b and not a for a, b in zip(first, second, strict=True))
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n


def screen_report(runs: Path, prefix: str, concepts: Sequence[str], judge_id: str) -> dict:
    """Apply the decision rule of a screen to the name and suffix groups of each concept.

    The controls of an arm are the unchanged generic prompt and the arms that received the same group from another
    concept. A concept is ``not_tested`` when its unchanged named prompt shows it in fewer than 7/8 of the seeds.
    """
    if len(concepts) < 2:
        raise ValueError("a screen needs two concepts, because each one is the control of the other")
    reference = {c: load_shown(runs / f"{prefix}.{c}.reference", judge_id) for c in concepts}
    arms: dict[tuple[str, str], dict[int, set[str]]] = {}
    for concept in concepts:
        for path in sorted(runs.glob(f"{prefix}.{concept}.*/intervention.json")):
            record = records.load("intervention", path)[0]
            key = (concept, "+".join(record["parameters"]["groups"]) + "@" + record["site"]["name"])
            arms[key] = load_shown(path.parent, judge_id)[record["recipient_prompt_id"]]
    result: dict[str, dict] = {}
    for concept in concepts:
        named, generic = (reference[concept][f"{concept}.{role}"] for role in ("name", "generic"))
        seeds = sorted(generic)

        def hits(by_seed: dict[int, set[str]]) -> list[bool]:
            if sorted(by_seed) != seeds:
                raise records.RecordError("the arms of a screen need equal seeds")
            return [concept in by_seed[s] for s in seeds]

        accessible = sum(hits(named)) >= 7 / 8 * len(seeds)
        groups = {}
        for (donor, group), found in arms.items():
            if donor != concept:
                continue
            shown = hits(found)
            controls = {"generic": hits(generic)}
            controls |= {other: hits(arms[other, group]) for other in concepts if other != concept}
            p = {name: sign_test(shown, control) for name, control in controls.items()}
            if not accessible:
                verdict = "not_tested"
            elif max(p.values()) <= 0.05:
                verdict = "carries"
            else:
                verdict = "not_shown" if sum(shown) <= len(seeds) / 8 else "undecided"
            groups[group] = {
                "shown": sum(shown), "n": len(seeds), "controls": {k: sum(v) for k, v in controls.items()},
                "sign_test": p, "verdict": verdict,
            }  # fmt: skip
        result[concept] = {"named_shown": sum(hits(named)), "generic_shown": sum(hits(generic)), "groups": groups}
    return result


def layout_vector(path: Path, size: int = 16) -> np.ndarray:
    """Return a coarse luminance map with zero mean and unit length. A flat image gives zeros."""
    from PIL import Image

    with Image.open(path) as image:
        grey = np.asarray(image.convert("L").resize((size, size), Image.Resampling.BOX), dtype=np.float64).ravel()
    grey = grey - grey.mean()
    norm = float(np.linalg.norm(grey))
    return grey / norm if norm > 0 else grey


def layout_pair(runs: Path, prefix: str, pair_id: str) -> dict:
    """Correlate coarse luminance maps, for each arm of ``pair_id`` and each unchanged prompt.

    ``to_recipient`` and ``to_donor`` compare images of the same seed. ``between_seeds`` compares the images of one arm
    with each other: a high value means a uniform layout. The measure also reacts to lighting and to a large plant.
    """

    def load(run_dir: Path) -> dict[str, dict[int, np.ndarray]]:
        result: dict[str, dict[int, np.ndarray]] = {}
        for image in records.load("image", run_dir / "images.jsonl"):
            if image["path"]:
                result.setdefault(image["prompt_id"], {})[image["seed"]] = layout_vector(run_dir / image["path"])
        return result

    def same_seed(first: dict, second: dict) -> float | None:
        values = [float(first[s] @ second[s]) for s in sorted(first.keys() & second.keys())]
        return sum(values) / len(values) if values else None

    def between_seeds(vectors: dict) -> float | None:
        values = [float(a @ b) for a, b in combinations(vectors.values(), 2)]
        return sum(values) / len(values) if values else None

    reference = load(runs / f"{prefix}.{pair_id}.reference")
    generic, name = (reference.get(f"{pair_id}.{role}", {}) for role in ("generic", "name"))
    result = {
        "unchanged": {prompt: {"between_seeds": between_seeds(v)} for prompt, v in reference.items()},
        "generic_to_name": same_seed(generic, name),
        "arms": {},
    }
    for path in sorted(runs.glob(f"{prefix}.{pair_id}.*/intervention.json")):
        record = records.load("intervention", path)[0]
        found = load(path.parent).get(record["recipient_prompt_id"], {})
        entry = {
            "to_recipient": same_seed(found, reference.get(record["recipient_prompt_id"], {})),
            "between_seeds": between_seeds(found),
        }
        if record["donor_prompt_id"] in reference and not record["parameters"].get("donor_seed_offset"):
            entry["to_donor"] = same_seed(found, reference[record["donor_prompt_id"]])
        result["arms"][record["intervention_id"]] = entry
    return result
