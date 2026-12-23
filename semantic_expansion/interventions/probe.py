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
    """Return a function that maps targets to leave-one-group-out ridge predictions."""
    x = x - x.mean(0)
    x = x / np.where(x.std(0) > 0, x.std(0), 1.0)
    kernel = x @ x.T
    scale = np.trace(kernel) / len(x)
    # The constant term acts as an intercept with a weak penalty.
    kernel = kernel / (scale if scale > 0 else 1.0) + 100.0
    hat = np.linalg.solve(kernel + ridge * np.eye(len(x)), kernel).T
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    inverses = [np.linalg.inv(np.eye(len(m)) - hat[np.ix_(m, m)]) for m in members]

    def scores(targets: np.ndarray) -> np.ndarray:
        residual = targets - hat @ targets
        out = np.empty_like(targets)
        for m, inverse in zip(members, inverses):
            out[m] = targets[m] - inverse @ residual[m]
        return out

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
        onehot = np.eye(len(kept_names))[target]
        # Equal class weight, so that a frequent concept does not win by frequency.
        return balanced_accuracy(target, scores(onehot / onehot.sum(0)).argmax(1))

    observed = accuracy(y)
    rng = np.random.default_rng(seed)
    null = [accuracy(rng.permutation(y)) for _ in range(permutations)]
    p = (1 + sum(v >= observed for v in null)) / (1 + permutations) if permutations else None
    return {**base, "balanced_accuracy": observed, "chance": 1 / len(kept_names), "p_value": p}


def primary_concepts(judgments: Sequence[dict], level: str = "concept_id") -> dict[str, str]:
    """Return one label per image. Images without exactly one primary concept or group are left out."""
    result = {}
    for judgment in judgments:
        entities = (judgment["identity"] or {"entities": []})["entities"]
        found = {e[level] for e in entities if e["prominence"] == "primary" and e[level] is not None}
        if len(found) == 1 and not judgment["abstained"]:
            result[judgment["image_id"]] = found.pop()
    return result


def report(feature_dir: Path, image_labels: dict[str, str], images: Sequence[dict], **options) -> dict:
    """Run ``predict`` for every stored state. Images without a label are counted."""
    rows = [i for i in images if i["status"] == "ok" and i["image_id"] in image_labels]
    if not rows:
        raise ValueError("no image has a label")
    files = [np.load(feature_dir / f"{i['prompt_id']}.s{i['seed']}.npz") for i in rows]
    labels = [image_labels[i["image_id"]] for i in rows]
    result = {key: predict(np.stack([f[key] for f in files]), labels, **options) for key in files[0].files}
    return {"labelled": len(rows), "unlabelled": len(images) - len(rows), "states": result}
