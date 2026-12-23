"""Concept-coverage statistics that account for judge error.

A judge that sometimes names the wrong concept makes a narrow image set look broad. The
functions here estimate the concept distribution behind the verdicts by inverting the
measured confusion matrix with maximum likelihood, then compute coverage from that estimate.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

MIN_SENSITIVITY = 0.3
MIN_NAMED_UNITS = 10


def rates(counts: np.ndarray) -> np.ndarray:
    """Row-normalized confusion matrix. Every row needs at least one image."""
    counts = np.asarray(counts, float)
    total = counts.sum(1, keepdims=True)
    if (total == 0).any():
        raise ValueError(f"no calibration images for rows {np.flatnonzero(total[:, 0] == 0).tolist()}")
    return counts / total


def estimate_distribution(verdicts: np.ndarray, confusion_rates: np.ndarray, iterations: int = 500) -> np.ndarray:
    """Maximum-likelihood concept distribution from verdict counts. The last entry is 'other'."""
    v = np.asarray(verdicts, float)
    m = np.asarray(confusion_rates, float)
    p = np.full(len(v), 1 / len(v))
    for _ in range(iterations):
        predicted = p @ m
        ratio = np.divide(v, predicted, out=np.zeros_like(v), where=predicted > 0)
        new = p * (m @ ratio)
        new /= new.sum()
        if np.abs(new - p).max() < 1e-9:
            return new
        p = new
    return p


def merge_undetectable(counts: np.ndarray, min_sensitivity: float = MIN_SENSITIVITY) -> tuple[np.ndarray, np.ndarray]:
    """Move concepts that the judge rarely names into 'other'.

    Such a concept gives nearly the same verdicts as 'other', so the data cannot tell the two
    apart, and the correction could invent coverage from unnamed images. Returns the reduced
    counts and a map from old to new verdict indices.
    """
    counts = np.asarray(counts)
    size = len(counts)
    sensitivity = np.diag(rates(counts))[:-1]
    keep = np.flatnonzero(sensitivity >= min_sensitivity)
    if not len(keep):
        raise ValueError("the judge names no concept reliably enough")
    index = np.full(size, len(keep))
    index[keep] = np.arange(len(keep))
    rows = np.append(keep, size - 1)
    reduced = np.zeros((len(rows), len(rows)), dtype=counts.dtype)
    for new, old in enumerate(rows):
        np.add.at(reduced[new], index, counts[old])
    return reduced, index


def effective_concepts(p: np.ndarray) -> float:
    """Exponential of the entropy over listed concepts. 'Other' (last) is left out."""
    q = np.asarray(p, float)[:-1]
    if q.sum() <= 0:
        return 0.0
    q = q[q > 0] / q.sum()
    return float(np.exp(-(q * np.log(q)).sum()))


def expected_distinct(p: np.ndarray, n: int) -> float:
    """Expected number of distinct listed concepts in ``n`` views."""
    q = np.asarray(p, float)[:-1]
    return float((1 - (1 - q) ** n).sum())


def identified_share(p: np.ndarray) -> float:
    """Probability that a view shows any listed concept."""
    return float(np.asarray(p, float)[:-1].sum())


STATISTICS = {
    "effective_concepts": effective_concepts,
    "expected_distinct_20": lambda p: expected_distinct(p, 20),
    "identified_share": identified_share,
}


def _counts(verdicts: np.ndarray, size: int) -> np.ndarray:
    return np.bincount(verdicts, minlength=size)


def arm_verdicts(judgments: Sequence[dict], images: Sequence[dict], labels: Sequence[str], unit: str = "seed") -> tuple[list[int], list]:
    """Verdict index and resampling unit for every view of every image, as ``compare_arms`` needs them.

    ``labels`` comes from the calibration record. Views without a named or calibrated concept count as
    'other', and so do the views of failed samples. Views of one image share a unit, because they are dependent.
    """
    index = {name: i for i, name in enumerate(labels)}
    by_image = {j["image_id"]: j for j in judgments}
    if len(by_image) != len(judgments):
        raise ValueError("an image has several judgments: select one judge and one hierarchy")
    count = {len(j["extra"]["views"]) for j in judgments}
    if len(count) != 1:
        raise ValueError("judgments need the same number of views")
    verdicts, units = [], []
    for image in images:
        judgment = by_image.get(image["image_id"])
        if judgment is None and image["status"] == "ok":
            raise ValueError(f"{image['image_id']} has no judgment")
        names = judgment["extra"]["views"] if judgment else [None] * next(iter(count))
        verdicts += [index.get(name, len(labels) - 1) for name in names]
        units += [image[unit]] * len(names)
    return verdicts, units


def compare_arms(
    arms: dict[str, tuple[Sequence[int], Sequence]],
    calibration_counts: np.ndarray,
    draws: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """Corrected coverage per arm, and differences to the first arm, with intervals.

    ``arms`` maps a name to (verdict index per image, resampling unit per image). The unit is
    the batch when samples are coupled, and the seed otherwise. Units with equal names in
    several arms are resampled together, which keeps seed pairing.

    Verdict indices refer to the labels of the calibration record. Concepts that the judge rarely
    names count as 'other'.

    Each draw also resamples the calibration matrix, so intervals include judge uncertainty.

    ``support`` counts the units with at least one named concept. Below ``MIN_NAMED_UNITS`` the coverage
    estimate rests on almost no evidence, and ``sufficient`` is false: do not report it as a result.
    """
    calibration_counts, index = merge_undetectable(calibration_counts)
    size = len(calibration_counts)
    base = rates(calibration_counts)
    rng = np.random.default_rng(seed)
    data = {k: (index[np.asarray(v, int)], np.asarray(u)) for k, (v, u) in arms.items()}
    sizes = {len(v) for v, _ in data.values()}
    if len(sizes) != 1:
        raise ValueError(f"arms need equal image counts, got {sorted(sizes)}: coverage depends on sample size")
    units = np.unique(np.concatenate([u for _, u in data.values()]))
    per_unit = {k: np.stack([_counts(v[u == x], size) for x in units]) for k, (v, u) in data.items()}

    def evaluate(weights, matrix):
        out = {}
        for k in data:
            p = estimate_distribution(weights @ per_unit[k], matrix)
            out[k] = {name: f(p) for name, f in STATISTICS.items()}
        return out

    point = evaluate(np.ones(len(units)), base)
    samples = []
    for _ in range(draws):
        weights = np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units))
        if any((weights @ per_unit[k]).sum() == 0 for k in data):
            continue
        matrix = np.stack([rng.dirichlet(row + 1 / size) for row in calibration_counts])
        samples.append(evaluate(weights, matrix))
    tail = (1 - level) / 2 * 100
    reference = next(iter(data))

    def summary(value, values):
        low, high = np.percentile(values, [tail, 100 - tail])
        return {"estimate": value, "low": float(low), "high": float(high)}

    result = {}
    for k in data:
        result[k] = {}
        for name in STATISTICS:
            row = summary(point[k][name], [s[k][name] for s in samples])
            if k != reference:
                row["difference"] = summary(point[k][name] - point[reference][name], [s[k][name] - s[reference][name] for s in samples])
            result[k][name] = row
        named = int((per_unit[k][:, :-1].sum(1) > 0).sum())
        result[k]["support"] = {"units": len(units), "named_units": named, "sufficient": named >= MIN_NAMED_UNITS}
    return result
