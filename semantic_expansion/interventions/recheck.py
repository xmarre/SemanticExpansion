"""Add values to a stored measurement of ``components`` that need no new run.

python -m semantic_expansion.interventions.recheck components.json positions.npz --labels labels.json --output recheck.json

The stored report stays unchanged. The added values separate fixed places from places that differ between images, compare
the contrasted change with the contrasted direction, and show how much of the coupling between kinds the contrast causes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from semantic_expansion.interventions import components


def contrast_along_other_half(directions: Mapping) -> list[float]:
    """Recover ``mean_contrast_along_other_half`` from the values that every report holds.

    The contrasted changes ``a`` and ``b`` of the halves have the mean ``d`` with length ``L``. The report gives the
    cosine ``c`` of ``a`` and ``b`` and their products with ``d``. These fix both lengths. The wanted value is
    ``c * (|a| + |b|) / 2``.
    """
    along = torch.tensor(directions["change_along"], dtype=torch.double)
    half = along.shape[1] // 2
    first, second = (components.contrast(part).diagonal().tolist() for part in (along[:, :half], along[:, half:]))
    found = []
    for a, b, length, c in zip(first, second, directions["length"], directions["half_cosine"]):
        difference, total = 2 * length * (a - b), 4 * length**2
        # With v = |a||b|: |a|^2 + |b|^2 = total - 2cv and (|a|^2 - |b|^2)^2 = (|a|^2 + |b|^2)^2 - 4v^2.
        p, q, r = 1 - c**2, total * c, (difference**2 - total**2) / 4
        product = -2 * r / (q + math.sqrt(q**2 - 4 * p * r))
        found.append(c * math.sqrt(total - 2 * c * product + 2 * product) / 2)
    return found


def exact_rank_test(shown: Sequence[float], absent: Sequence[float]) -> dict:
    """Area under the curve and one-sided p value over all divisions of the ranks. Ties count one half."""
    values = np.array([*shown, *absent], float)
    # Doubled midranks are whole numbers, so sums can be counted without rounding.
    ranks = [int((values < v).sum() * 2 + (values == v).sum() + 1) for v in values]
    n, k = len(values), len(shown)
    ways: list[dict[int, int]] = [{0: 1}, *({} for _ in range(k))]
    for rank in ranks:
        for size in range(k, 0, -1):
            for total, count in ways[size - 1].items():
                ways[size][total + rank] = ways[size].get(total + rank, 0) + count
    observed = sum(ranks[:k])
    return {
        "area": (observed / 2 - k * (k + 1) / 2) / (k * (n - k)),
        "p": sum(c for total, c in ways[k].items() if total >= observed) / math.comb(n, k),
    }


def first_axis(matrix: np.ndarray) -> float:
    return float(np.linalg.eigvalsh(matrix)[-1] / len(matrix))


def recheck(report: Mapping, maps: Mapping, labels: Mapping) -> dict:
    """Return one entry for each block and step. ``maps`` holds the arrays that ``components`` stores."""
    axes, share = report["axes"], report["plan"]["highest_share"]
    seeds, kinds, grid = axes["measured_seeds"], axes["kinds"], tuple(int(n) for n in maps["grid"])
    if [int(s) for s in maps["seed"]] != seeds or [str(k) for k in maps["kind"]] != kinds:
        raise ValueError("the report and the positions hold other seeds or kinds")
    blocks, steps = ([int(v) for v in maps[name]] for name in ("block", "step"))
    shown, absent = ([seeds.index(s) for s in labels[name]] for name in ("shown", "absent"))
    projection, result = maps["projection"], []
    for cell in report["cells"]:
        values = torch.tensor(projection[blocks.index(cell["block"]), steps.index(cell["step"])]).transpose(0, 1)
        mean, highest = components.summary(values, share)
        for name, found in (("components", mean), ("highest", highest)):
            if not np.allclose(found.numpy(), cell[name], rtol=1e-4, atol=1e-3):
                raise ValueError(f"block {cell['block']}, step {cell['step']}: {name} does not follow from the positions")
        extra, directions = components.positions(values, share, grid), cell["directions"]
        scores = {"mean": mean.numpy(), "highest": highest.numpy(), "highest_centered": np.array(extra["highest_centered"])}
        between, cosine = np.corrcoef(mean.numpy().T), np.array(directions["cosine_between_kinds"])
        result.append(
            {
                "block": cell["block"], "step": cell["step"], **extra,
                "mean_contrast_along_other_half": contrast_along_other_half(directions),
                "separation": {
                    name: {k: exact_rank_test(x[shown, i], x[absent, i]) for i, k in enumerate(kinds)} for name, x in scores.items()
                },
                "coupling": {
                    "first_axis_of_components": first_axis(between), "first_axis_of_directions": first_axis(cosine),
                    "pairs": {
                        f"{kinds[i]}, {kinds[j]}": {"components": float(between[i, j]), "directions": float(cosine[i, j])}
                        for i, j in combinations(range(len(kinds)), 2)
                    },
                },
            }
        )  # fmt: skip
    return {"kinds": kinds, "measured_seeds": seeds, "labels": dict(labels), "cells": result}


def rounded(value):
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return [rounded(v) for v in value] if isinstance(value, list) else value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report", type=Path)
    parser.add_argument("positions", type=Path)
    parser.add_argument("--labels", type=Path, required=True, help='JSON: {"shown": [seeds], "absent": [seeds]}')
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"{args.output} exists")
    report, labels = (json.loads(path.read_text("utf-8")) for path in (args.report, args.labels))
    sources = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in (("report", args.report), ("positions", args.positions))}
    with np.load(args.positions) as maps:
        found = {"sha256": sources, **rounded(recheck(report, {k: maps[k] for k in maps.files}, labels))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(found, indent=1, allow_nan=False) + "\n", "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
