"""Natural flow: do the states of unchanged generic runs predict which concept appears?

``Recorder`` stores compact states while the unchanged model generates. ``predict`` measures how well a linear
classifier recovers the judged concept, with a permutation test. Prediction shows that a state carries the information.
It does not show that the model uses it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

GRID = 4


def pool_image(state):
    """Average square image tokens to a ``GRID`` x ``GRID`` map, so that position information is kept."""
    import torch.nn.functional as F

    side = round(state.shape[1] ** 0.5)
    if side * side != state.shape[1]:
        raise ValueError("image pooling needs a square image")
    grid = state.float().unflatten(1, (side, side)).permute(0, 3, 1, 2)
    return F.adaptive_avg_pool2d(grid, GRID).flatten(2).transpose(1, 2)


def captures(blocks: Sequence[int], steps: Sequence[int], text_rows: Sequence[int]) -> list:
    """Capture the valid text rows and the pooled image rows after each block."""
    from semantic_expansion.interventions.session import Capture

    kept, rows = frozenset(steps), list(text_rows)
    result = []
    for block in blocks:
        result.append(Capture(f"block.{block:02d}.text", kept, reduce=lambda s: s[:, rows]))
        result.append(Capture(f"block.{block:02d}.image", kept, reduce=pool_image))
    return result


def save(states: dict, path: Path, index: int) -> None:
    """Write the states of one sample in ``float16``, or in ``float32`` where the values exceed its range."""
    arrays = {}
    for (site, _, step), state in states.items():
        full = state[index].float().cpu().numpy()
        half = full.astype(np.float16) if np.abs(full).max() < np.finfo(np.float16).max else full
        arrays[f"{site}@{step}"] = half
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def _held_out_scores(x: np.ndarray, y: np.ndarray, groups: np.ndarray, ridge: float):
    """Return a function that maps targets ``(samples, classes)`` to leave-one-group-out ridge predictions.

    Center, spread and scale of the features and the weight of each class come from the training samples of each fold.
    Each class has equal weight in a fold, so that a frequent class does not win by frequency.
    """
    if len(np.unique(groups)) < 2:
        raise ValueError("a held-out prediction needs at least two groups")
    folds = []
    for g in np.unique(groups):
        out, rest = groups == g, groups != g
        spread = x[rest].std(0)
        z = (x - x[rest].mean(0)) / np.where(spread > 0, spread, 1.0)
        inner, outer = z[rest] @ z[rest].T, z[out] @ z[rest].T
        scale = np.trace(inner) / rest.sum()
        scale = scale if scale > 0 else 1.0
        # The constant term acts as an intercept with a weak penalty.
        weights = np.linalg.solve(inner / scale + 100.0 + ridge * np.eye(rest.sum()), (outer / scale + 100.0).T).T
        folds.append((out, rest, weights))

    def scores(targets: np.ndarray) -> np.ndarray:
        result = np.empty(targets.shape, float)
        for out, rest, weights in folds:
            total = targets[rest].sum(0)
            result[out] = weights @ (targets[rest] / np.where(total > 0, total, 1.0))
        return result

    return scores


def balanced_accuracy(truth: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean([(predicted[truth == c] == c).mean() for c in np.unique(truth)]))


def predict(
    features: np.ndarray,
    labels: Sequence[str],
    groups: Sequence | None = None,
    *,
    min_count: int = 5,
    ridge: float = 1.0,
    permutations: int = 1000,
    seed: int = 0,
) -> dict:
    """Leave-one-group-out balanced accuracy and its permutation p-value.

    ``groups`` marks samples that are not independent, for example images of one coupled batch. Labels with fewer than
    ``min_count`` images are dropped and reported. Labels move between samples in the permutation test only when every
    group has one sample; otherwise the test would ignore the dependence.
    """
    labels = np.asarray(labels)
    names, counts = np.unique(labels, return_counts=True)
    kept_names = names[counts >= min_count]
    keep = np.isin(labels, kept_names)
    dropped = {str(n): int(c) for n, c in zip(names, counts) if c < min_count}
    base = {"n": int(keep.sum()), "classes": [str(n) for n in kept_names], "dropped": dropped}
    if len(kept_names) < 2:
        return {**base, "balanced_accuracy": None, "chance": None, "p_value": None}
    group = np.arange(len(labels)) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1]
    if len(np.unique(group[keep])) != keep.sum():
        permutations = 0
    y = np.searchsorted(kept_names, labels[keep])
    x = np.asarray(features, dtype=np.float64).reshape(len(labels), -1)[keep]
    scores = _held_out_scores(x, y, group[keep], ridge)

    def accuracy(target: np.ndarray) -> float:
        return balanced_accuracy(target, scores(np.eye(len(kept_names))[target]).argmax(1))

    observed = accuracy(y)
    rng = np.random.default_rng(seed)
    null = [accuracy(rng.permutation(y)) for _ in range(permutations)]
    p = (1 + sum(v >= observed for v in null)) / (1 + permutations) if permutations else None
    return {**base, "balanced_accuracy": observed, "chance": 1 / len(kept_names), "p_value": p}


def report(
    feature_dir: Path, shown: dict[str, set[str]], images: Sequence[dict], units: dict[str, str], **options
) -> dict:
    """Predict for each concept or group whether the judge names it in any view of an image.

    ``shown`` maps image ids to concept ids, and ``units`` maps concept ids to the unit to predict. One image can show
    several units, so every unit is a separate yes/no question. "No" includes names that the judge missed, which
    weakens a real signal. Units with too few images on one side are listed and not tested.
    """
    rows = [i for i in images if i["status"] == "ok"]
    if missing := [i["image_id"] for i in rows if i["image_id"] not in shown]:
        raise ValueError(f"{len(missing)} images have no judgment, e.g. {missing[0]}")
    present = [{units[c] for c in shown[i["image_id"]]} for i in rows]
    counts = {unit: sum(unit in p for p in present) for unit in sorted(set(units.values()))}
    least = options.get("min_count", 5)
    tested = [unit for unit, k in counts.items() if least <= k <= len(rows) - least]
    result: dict[str, dict] = {unit: {} for unit in tested}
    if tested:
        files = [np.load(feature_dir / f"{i['prompt_id']}.s{i['seed']}.npz") for i in rows]
        for key in files[0].files:
            features = np.stack([f[key] for f in files])
            for unit in tested:
                labels = ["shown" if unit in p else "not_shown" for p in present]
                result[unit][key] = predict(features, labels, **options)
    return {"images": len(rows), "counts": counts, "tested": tested, "states": result}
