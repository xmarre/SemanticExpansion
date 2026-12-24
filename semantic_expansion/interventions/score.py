"""Score the arms of one swap pair from judged runs.

An image counts as showing the target concept when the judge names it in the whole image or in any crop. A missed name
is possible, so a rate is a lower estimate. Failed images stay in the denominator.

``layout_pair`` describes the coarse layout separately. It needs no judge and says nothing about concepts.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path

import numpy as np

from semantic_expansion import records
from semantic_expansion.interventions.namespace import UNNAMED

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


def sign_test(differences: Sequence[float | None]) -> float:
    """Two-sided exact sign test for a positive median. A missing or zero difference counts against it."""
    n, wins = len(differences), sum(d is not None and d > 0 for d in differences)
    tail = sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n
    return min(1.0, 2 * tail)


def load_scores(run_dir: Path, judge_id: str, index: int, size: int) -> dict[str, dict[int, float | None]]:
    """Return the highest raw score over the views of one concept, for each prompt and seed. A failed image has none.

    ``index`` is the position of the concept in its hierarchy file and ``size`` the number of concepts there.
    """
    judged = {j["image_id"]: j for j in records.load("judgment", run_dir / "judgments" / f"{judge_id}.jsonl")}
    result: dict[str, dict[int, float | None]] = {}
    for image in records.load("image", run_dir / "images.jsonl"):
        value = None
        if image["status"] == "ok":
            views = (judged.get(image["image_id"], {}).get("extra") or {}).get("view_scores")
            if not views or any(len(view) != size for view in views):
                raise records.RecordError(f"{image['image_id']} has no raw scores for {size} concepts")
            value = max(view[index] for view in views)
        result.setdefault(image["prompt_id"], {})[image["seed"]] = value
    return result


def net_wins_test(first: Sequence[bool], second: Sequence[bool]) -> float:
    """One-sided exact test for paired yes/no outcomes. Seeds with equal outcomes carry no information."""
    wins = sum(a and not b for a, b in zip(first, second, strict=True))
    n = wins + sum(b and not a for a, b in zip(first, second, strict=True))
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n


def screen_arms(runs: Path, prefix: str, concepts: Sequence[str]) -> dict[tuple[str, str, str], tuple[Path, str]]:
    """Return run folder and prompt id for each concept, token group and mode of a screen."""
    if len(concepts) < 2:
        raise ValueError("a screen needs two concepts, because each one is the control of the other")
    result = {}
    for concept in concepts:
        for path in sorted(runs.glob(f"{prefix}.{concept}.*/intervention.json")):
            record = records.load("intervention", path)[0]
            group = "+".join(record["parameters"]["groups"]) + "@" + record["site"]["name"]
            result[concept, group, record["parameters"]["mode"]] = (path.parent, record["recipient_prompt_id"])
    return result


def label_report(runs: Path, prefix: str, concepts: Sequence[str], labels: Path) -> dict:
    """Apply the decision rule of a screen to blind labels. Only a clear plant counts, and a failed image has none."""
    rows = [json.loads(line) for line in labels.read_text("utf-8").splitlines() if line.strip()]
    clear = {row["image_id"]: set(row["clear"]) for row in rows}
    arms = screen_arms(runs, prefix, concepts)

    def shown(folder: Path, concept: str) -> dict[str, list[bool]]:
        found: dict[str, dict[int, bool]] = {}
        for image in records.load("image", folder / "images.jsonl"):
            if image["status"] == "ok" and image["image_id"] not in clear:
                raise records.RecordError(f"{image['image_id']} has no label")
            found.setdefault(image["prompt_id"], {})[image["seed"]] = concept in clear.get(image["image_id"], ())
        return {prompt: [by_seed[s] for s in sorted(by_seed)] for prompt, by_seed in found.items()}

    result: dict[str, dict] = {}
    for concept in concepts:
        reference = shown(runs / f"{prefix}.{concept}.reference", concept)
        generic = reference.pop(f"{concept}.generic")
        ((named_prompt, named),) = reference.items()
        n, groups = len(generic), {}
        for (donor, group, mode), (folder, prompt) in arms.items():
            if donor != concept or mode != "donor":
                continue
            found, controls = shown(folder, concept)[prompt], {"generic": generic}
            for (other, other_group, other_mode), (path, other_prompt) in arms.items():
                if other_group == group and (other, other_mode) != (concept, "donor"):
                    if other == concept or other_mode == "donor":
                        controls[f"{other}:{other_mode}"] = shown(path, concept)[other_prompt]
            p = {name: net_wins_test(found, control) for name, control in controls.items()}
            if sum(named) < 7 / 8 * n:
                verdict = "not_tested"
            elif max(p.values()) <= 0.05:
                verdict = "carries"
            else:
                verdict = "not_shown" if sum(found) <= n / 8 else "undecided"
            groups[group] = {
                "verdict": verdict, "shown": sum(found), "controls": {k: sum(v) for k, v in controls.items()}, "p": p,
            }  # fmt: skip
        result[concept] = {"n": n, "generic": sum(generic), named_prompt: sum(named), "groups": groups}
    return result


def coverage_verdict(new: Sequence[set[str]], seen: set[str]) -> dict:
    """Judge the new plants of one arm. ``new`` holds the new kinds of each image."""
    images = sum(map(bool, new))
    counts = {c: sum(c in kinds for kinds in new) for c in sorted(set().union(*new))}
    unseen = {c: k for c, k in counts.items() if c not in seen}
    dominant = bool(counts) and max(counts.values()) > images / 2
    if images <= 1:
        verdict = "fails"
    elif images >= 5 and dominant:
        verdict = "mode_replacement"
    elif sum(bool(kinds - seen) for kinds in new) >= 5 and len(unseen) >= 3:
        verdict = "works"
    else:
        verdict = "undecided"
    return {"n": len(new), "images_with_new": images, "new": counts, "new_not_seen_before": unseen, "verdict": verdict}


def amplify_verdict(amplified: Mapping, random: Mapping, seen: set[str]) -> dict:
    """Pool the arms of each form. The same places, gains and seeds are compared by a one-sided exact McNemar test."""
    if amplified.keys() != random.keys():
        raise records.RecordError("the amplified and random arms have different places, gains or seeds")
    keys = sorted(amplified)
    result = {form: coverage_verdict([arm[k] for k in keys], seen) for form, arm in (("amplified", amplified), ("random", random))}
    only = [sum(bool(a[k]) and not b[k] for k in keys) for a, b in ((amplified, random), (random, amplified))]
    n = sum(only)
    p_value = sum(math.comb(n, k) for k in range(only[0], n + 1)) / 2**n
    result["comparison"] = {"only_amplified": only[0], "only_random": only[1], "p_value": p_value}
    result["verdict"] = result["amplified"]["verdict"]
    if result["verdict"] == "works" and p_value >= 0.05:
        result["verdict"] = "unspecific"
    return result


def composition_report(runs: Path, prefix: str, labels: Path, unchanged: Path, usual: Sequence[str], seen: Sequence[str]) -> dict:
    """Judge the arms of an early-composition plan by blind labels.

    ``unchanged`` maps each seed to the plants that the unchanged image shows. They do not count as new at that seed.
    ``scenes`` works only if it also beats ``random`` over equal seeds (one-sided exact McNemar test, 5%).
    """
    rows = {row["image_id"]: set(row["clear"]) for line in labels.read_text("utf-8").splitlines() if line.strip() for row in [json.loads(line)]}
    known = {int(seed): set(kinds) for seed, kinds in json.loads(unchanged.read_text("utf-8")).items()}
    arms: dict[str, dict[int, set[str]]] = {}
    for folder in sorted(runs.glob(f"{prefix}.*/images.jsonl")):
        record = records.load("intervention", folder.parent / "intervention.json")[0]
        images = records.load("image", folder)
        if missing := [i["image_id"] for i in images if i["status"] != "ok" or i["image_id"] not in rows or i["seed"] not in known]:
            raise records.RecordError(f"no image, label or unchanged image for {missing}")
        arms[record["parameters"]["form"]] = {i["seed"]: rows[i["image_id"]] - known[i["seed"]] - set(usual) for i in images}
    result = {arm: coverage_verdict([new[s] for s in sorted(new)], set(seen)) for arm, new in sorted(arms.items())}
    paired = amplify_verdict(arms["scenes"], arms["random"], set(seen))
    result["scenes"]["verdict"] = paired["verdict"]
    only = paired["comparison"]
    result["comparison"] = {"only_scenes": only["only_amplified"], "only_random": only["only_random"], "p_value": only["p_value"]}
    return {"new_by_seed": {a: {str(s): sorted(k) for s, k in sorted(new.items())} for a, new in arms.items()}, "rule": result}


def added_report(runs: Path, prefix: str, labels: Path, usual: Sequence[str] = (), seen: Sequence[str] = ()) -> dict:
    """Count blind labels in every run of an added-token plan and apply its rule.

    ``target`` counts the images that clearly show the plant whose states were added. ``others`` counts clear plants that
    were not added. ``new`` leaves out the added plants and the ``usual`` plants, which the unchanged prompt shows.
    ``banana_like_plant`` describes the unchanged default scene and never decides.

    States without a name work if at least 5 images show a new plant that is not in ``seen``, with at least 3 kinds, and
    if no new kind is in more than half of the images with new plants. Against an unchanged prompt that shows none of
    them, 5 is the smallest significant count (one-sided exact McNemar, 5%). One kind in more than half is mode
    replacement and not coverage.
    """
    rows = {row["image_id"]: row for line in labels.read_text("utf-8").splitlines() if line.strip() for row in [json.loads(line)]}
    result: dict[str, dict] = {"runs": {}, "rule": {}}
    forms: dict[str, dict[str, tuple[int, int]]] = {}
    places: dict[str, dict[str, tuple[int, int]]] = {}
    pushed: dict[str, dict[tuple[str, int], set[str]]] = {}
    for folder in sorted(runs.glob(f"{prefix}.*/images.jsonl")):
        path = folder.parent / "intervention.json"
        record = records.load("intervention", path)[0] if path.exists() else None
        added = record["parameters"].get("donor_concept_ids", []) if record else []
        images = sorted(records.load("image", folder), key=lambda i: i["seed"])
        if missing := [i["image_id"] for i in images if i["status"] == "ok" and i["image_id"] not in rows]:
            raise records.RecordError(f"no label for {missing}")
        found = [rows.get(i["image_id"], {"clear": [], "banana_like_plant": False}) for i in images]
        clear = [sorted(row["clear"]) for row in found]
        counts = {c: sum(c in shown for shown in clear) for c in sorted({c for shown in clear for c in shown})}
        new = set(counts) - {*added, *usual}
        result["runs"][folder.parent.name.removeprefix(f"{prefix}.")] = {
            "n": len(images),
            "added": added,
            "target": {c: counts.get(c, 0) for c in added},
            "others": {c: k for c, k in counts.items() if c not in added},
            "new": {c: k for c, k in counts.items() if c in new},
            "images_with_any_added": sum(bool(set(added) & set(shown)) for shown in clear),
            "banana_like_plant": sum(bool(row.get("banana_like_plant")) for row in found),
            "clear_by_seed": {str(i["seed"]): shown for i, shown in zip(images, clear)},
        }
        parameters = record["parameters"] if record else {}
        if "gain" in parameters:
            place = f"{record['site']['name']}-x{parameters['gain']:g}"
            by_seed = {i["seed"]: set(shown) & new for i, shown in zip(images, clear)}
            pushed.setdefault(parameters["form"], {}).update({(place, seed): kinds for seed, kinds in by_seed.items()})
        form = parameters.get("donor_form", "")
        if added and not form:
            place = f"{record['site']['name']}.steps{parameters['first_step']}-{parameters['last_step']}"
            if parameters["groups"] != ["all"]:
                place += "." + "+".join(parameters["groups"])
            place += f".into-{parameters['into']}" if parameters.get("into") else ""
            place += f".last{parameters['name_tokens']}" if parameters.get("name_tokens") else ""
            place += f".until{parameters['until_block']}" if parameters.get("until_block") else ""
            place += f".{parameters['mode']}" if parameters.get("mode", "donor") != "donor" else ""
            place += f".x{parameters['strength']:g}" if parameters.get("strength", 1.0) != 1.0 else ""
            place += ".other-context" if parameters.get("donor_context") else ""
            place += ".recipient-image" if parameters.get("donor_image") == "recipient" else ""
            by_plant = places.setdefault(place, {})
            by_plant[added[0]] = (counts.get(added[0], 0), len(images))
            continue
        if form in UNNAMED:
            result["rule"][form] = coverage_verdict([set(shown) & new for shown in clear], set(seen))
            tall = [bool(row.get("banana_like_plant")) for row in found]
            result["rule"][form]["new_without_default_plant"] = sum(bool(set(s) & new) and not t for s, t in zip(clear, tall))
        if len(added) == 1:
            forms.setdefault(record["parameters"]["donor_form"], {})[added[0]] = (counts.get(added[0], 0), len(images))
    for form, by_concept in forms.items():
        shown, total = (sum(v[i] for v in by_concept.values()) for i in (0, 1))
        plants = sum(k >= n / 2 for k, n in by_concept.values())
        if shown >= 0.75 * total and plants >= 0.75 * len(by_concept):
            verdict = "works"
        else:
            verdict = "fails" if shown <= 0.25 * total else "undecided"
        result["rule"][form] = {"shown": shown, "n": total, "plants_in_half_of_their_images": plants, "verdict": verdict}
    for place, by_plant in places.items():
        shown, total = (sum(v[i] for v in by_plant.values()) for i in (0, 1))
        verdict = "transfer" if shown >= 0.75 * total else "no transfer shown" if shown <= total / 8 else "partial"
        result["rule"][place] = {"shown": shown, "n": total, "by_plant": {c: v[0] for c, v in by_plant.items()}, "verdict": verdict}
    if pushed:
        result["rule"] |= amplify_verdict(pushed["amplified"], pushed["random"], set(seen))
    return result


def screen_report(runs: Path, prefix: str, concepts: Sequence[str], judge_id: str, order: Sequence[str]) -> dict:
    """Compare raw judge scores between the arms of a screen, for each concept and token group.

    The outcome is the raw judge score of the target concept, compared at equal seeds. The controls of an arm are the
    unchanged generic prompt, a random change of the same group if the screen has one, and the arms that received the same
    group from another concept. ``share`` is the median
    gain over the generic prompt, divided by the median gain of the unchanged named prompt. ``order`` holds the
    concept ids of the hierarchy file. The concepts that the judge names are counted, but do not decide.
    """
    arms = screen_arms(runs, prefix, concepts)

    def minus(first: dict[int, float | None], second: dict[int, float | None]) -> list[float | None]:
        if first.keys() != second.keys():
            raise records.RecordError("the arms of a screen need equal seeds")
        return [None if first[s] is None or second[s] is None else first[s] - second[s] for s in sorted(first)]

    def median(values: Sequence[float | None]) -> float | None:
        present = [v for v in values if v is not None]
        return float(np.median(present)) if present else None

    def count(by_seed: dict[int, set[str]], concept: str) -> int:
        return sum(concept in shown for shown in by_seed.values())

    result: dict[str, dict] = {}
    for concept in concepts:
        folder, index = runs / f"{prefix}.{concept}.reference", order.index(concept)
        reference = load_scores(folder, judge_id, index, len(order))
        generic = reference.pop(f"{concept}.generic")
        ((named_prompt, named),) = reference.items()
        full = minus(named, generic)
        control_p, full_gain = sign_test(full), median(full)
        groups = {}
        for (donor, group, mode), (path, prompt) in arms.items():
            if donor != concept or mode != "donor":
                continue
            found = load_scores(path, judge_id, index, len(order))[prompt]
            gains = {"generic": minus(found, generic)}
            others = {other: (other, group, "donor") for other in concepts if other != concept}
            if (concept, group, "random") in arms:
                others["random"] = (concept, group, "random")
            for name, key in others.items():
                other_path, other_prompt = arms[key]
                gains[name] = minus(found, load_scores(other_path, judge_id, index, len(order))[other_prompt])
            p = {name: sign_test(values) for name, values in gains.items()}
            gain = median(gains["generic"])
            share = None if gain is None or not full_gain else gain / full_gain
            if control_p > 0.05 or share is None:
                verdict = "not_tested"
            elif max(p.values()) <= 0.05:
                verdict = "carries" if share >= 0.5 else "partial"
            else:
                verdict = "not_shown" if share < 0.25 else "undecided"
            groups[group] = {
                "verdict": verdict, "share": share, "gains": gains, "sign_test": p,
                "named_by_judge": count(load_shown(path, judge_id)[prompt], concept),
            }  # fmt: skip
        shown = load_shown(folder, judge_id)
        result[concept] = {
            "n": len(generic),
            "named_prompt": {"prompt_id": named_prompt, "gains": full, "sign_test": control_p},
            "named_by_judge": {prompt: count(by_seed, concept) for prompt, by_seed in shown.items()},
            "groups": groups,
        }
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
    generic = reference.get(f"{pair_id}.generic", {})
    name = next((reference[p] for p in (f"{pair_id}.name", f"{pair_id}.name-first") if p in reference), {})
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
