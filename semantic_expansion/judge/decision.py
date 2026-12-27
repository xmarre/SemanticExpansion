"""Turn per-concept scores into verdicts, and measure how often the verdicts are wrong.

The rule names a concept only when its probability among the listed concepts and its raw
match score are both high enough. Otherwise it reports two or three concepts that it cannot tell
apart, then the visual group, then the category. Raw scores are absolute, so an image of something else is not forced into a class.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

TEMPLATES = ("a photo of {}.", "{}.", "an image showing {}.")
OTHER = "other"
MAX_CANDIDATES = 3


@dataclass(frozen=True)
class Rule:
    temperature: float
    min_probability: float
    min_logit: float

    def to_dict(self) -> dict:
        return asdict(self)


def concept_texts(hierarchy: dict) -> tuple[list[str], np.ndarray]:
    """Texts for all concepts, and the concept index of each text."""
    texts, owner = [], []
    for i, c in enumerate(hierarchy["concepts"]):
        for name in [c["prompt_name"], *c.get("aliases", [])]:
            for template in TEMPLATES:
                texts.append(template.format(name))
                owner.append(i)
    return texts, np.array(owner)


def concept_logits(text_logits: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """Mean over templates per name, then the best name. ``[N, texts]`` to ``[N, concepts]``."""
    k = len(TEMPLATES)
    per_name = text_logits.reshape(len(text_logits), -1, k).mean(-1)
    name_owner = owner[::k]
    return np.stack([per_name[:, name_owner == i].max(1) for i in range(owner.max() + 1)], 1)


def probabilities(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def named(logits: np.ndarray, rule: Rule) -> np.ndarray:
    """Index of the named concept per image, or -1."""
    p = probabilities(logits, rule.temperature)
    top = p.argmax(1)
    row = np.arange(len(p))
    ok = (p[row, top] >= rule.min_probability) & (logits[row, top] >= rule.min_logit)
    return np.where(ok, top, -1)


def candidates(p: np.ndarray, rule: Rule) -> list[int]:
    """Two or three concepts that together reach the probability threshold for one image, else empty."""
    order = np.argsort(-p, kind="stable")[:MAX_CANDIDATES]
    reached = np.flatnonzero(p[order].cumsum() >= rule.min_probability)
    return order[: reached[0] + 1].tolist() if len(reached) and reached[0] > 0 else []


def identity_verdicts(hierarchy: dict, logits: np.ndarray, rule: Rule) -> list[dict]:
    """``identity`` blocks for judgment records. One primary entity per image."""
    concepts = hierarchy["concepts"]
    groups = np.array([c["group"] for c in concepts])
    p = probabilities(logits, rule.temperature)
    out = []
    for i, top in enumerate(named(logits, rule)):
        entity = {"concept_id": None, "group_id": None, "label": None, "prominence": "primary"}
        mass = {g: float(p[i, groups == g].sum()) for g in dict.fromkeys(groups)}
        best = max(mass, key=mass.get)
        if top >= 0:
            entity.update(resolution="concept", concept_id=concepts[top]["concept_id"], group_id=str(groups[top]), confidence=float(p[i, top]))
        elif logits[i].max() < rule.min_logit:
            entity.update(resolution="category_only", confidence=0.0)
        elif close := candidates(p[i], rule):
            shared = {str(groups[c]) for c in close}
            entity.update(resolution="ambiguous", candidates=[concepts[c]["concept_id"] for c in close],
                          group_id=shared.pop() if len(shared) == 1 else None, confidence=min(float(p[i, close].sum()), 1.0))
        elif mass[best] >= rule.min_probability:
            entity.update(resolution="group", group_id=str(best), confidence=min(mass[best], 1.0))
        else:
            entity.update(resolution="category_only", confidence=float(p[i].max()))
        scores = {c["concept_id"]: round(float(s), 4) for c, s in zip(concepts, logits[i])}
        out.append({"entities": [entity], "scores": scores})
    return out


def fit_temperature(sets: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Temperature with the lowest mean log loss. Each set holds (logits, true index) of one hierarchy."""
    grid = np.geomspace(0.2, 10, 80)

    def loss(t):
        return np.mean([-np.log(probabilities(z, t)[np.arange(len(y)), y] + 1e-12).mean() for z, y in sets])

    return float(min(grid, key=loss))


def leave_one_out(logits: np.ndarray, truth: np.ndarray, rule: Rule) -> np.ndarray:
    """Verdicts when the true concept is missing from the list. Stands in for unlisted members."""
    masked = logits.copy()
    masked[np.arange(len(truth)), truth] = -np.inf
    return named(masked, rule)


def fit_rule(sets: list[tuple[np.ndarray, np.ndarray]], max_false_naming: float) -> Rule:
    """Highest correct-naming rate with at most ``max_false_naming`` on leave-one-out images.

    Rates are averaged over hierarchies, so that a large hierarchy does not dominate.
    """
    t = fit_temperature(sets)
    best, best_rate = None, -1.0
    low = min(z.max(1).min() for z, _ in sets)
    high = max(z.max() for z, _ in sets)
    for tau in np.arange(0.3, 0.996, 0.025):
        for floor in np.linspace(low, high, 40):
            rule = Rule(t, round(float(tau), 3), round(float(floor), 2))
            false = np.mean([(leave_one_out(z, y, rule) >= 0).mean() for z, y in sets])
            if false > max_false_naming:
                continue
            rate = np.mean([(named(z, rule) == y).mean() for z, y in sets])
            if rate > best_rate:
                best, best_rate = rule, rate
    if best is None:
        raise ValueError("no rule meets the false-naming limit")
    return best


def confusion(verdict: np.ndarray, truth: np.ndarray, calibrated: list[int]) -> np.ndarray:
    """Counts ``[true, verdict]`` over calibrated concepts plus a last 'other' index.

    A verdict for a concept without reference photos counts as 'other'.
    """
    k = len(calibrated)
    index = {c: i for i, c in enumerate(calibrated)}
    m = np.zeros((k + 1, k + 1), dtype=int)
    for v, y in zip(verdict, truth):
        m[index.get(int(y), k), index.get(int(v), k)] += 1
    return m


def scene_identity(hierarchy: dict, view_logits: np.ndarray, rule: Rule) -> dict:
    """``identity`` block from the views of one image. View 0 is the whole image, the others are crops.

    The first entity is the verdict on the whole image. Concepts named only in crops follow as secondary.
    """
    blocks = identity_verdicts(hierarchy, view_logits, rule)
    entities = [blocks[0]["entities"][0]]
    extra: dict[str, dict] = {}
    for block in blocks[1:]:
        e = block["entities"][0]
        if e["resolution"] != "concept" or e["concept_id"] == entities[0]["concept_id"]:
            continue
        known = extra.get(e["concept_id"])
        if known is None or e["confidence"] > known["confidence"]:
            extra[e["concept_id"]] = {**e, "prominence": "secondary"}
    return {"entities": entities + list(extra.values()), "scores": blocks[0]["scores"]}
