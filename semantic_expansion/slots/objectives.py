"""Compare training objectives on known answers, without training.

Half of the names of each training category act as targets. The other half are valid kinds that the objective does not
know. A useful objective must rate them better than the average of the targets, blends of two targets, random states with
the usual spread, and names of another category. Lower is better for every score.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion.slots.objective import assignment_loss, cosine_cost

LEAST = 4


def distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # The root matters: with ``1 - cos`` itself, an energy distance compares only the averages of both sets.
    return cosine_cost(a, b).clamp_min(0).sqrt()


def energy(a: torch.Tensor, b: torch.Tensor) -> float:
    """Energy distance between two sets, without the pairs of a state with itself. It can be slightly negative."""
    inner = lambda x: distance(x, x).sum() / max(len(x) * (len(x) - 1), 1)  # noqa: E731
    return float(2 * distance(a, b).mean() - inner(a) - inner(b))


def spread_gap(a: torch.Tensor, b: torch.Tensor) -> float:
    """Distance of the set averages, plus the difference in mean pairwise distance. It uses no single name."""
    inner = lambda x: distance(x, x).sum() / max(len(x) * (len(x) - 1), 1)  # noqa: E731
    centre = float(distance(a.mean(0, keepdim=True), b.mean(0, keepdim=True)))
    return centre + abs(float(inner(a) - inner(b)))


def scores(states: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    cost = cosine_cost(states, targets)
    return {
        # Balanced assignment, the objective of the first experiment, with every state repeated once for each target.
        "assignment": float(assignment_loss(states.repeat_interleave(len(targets), 0), targets)),
        # All other states match the targets and one state takes the place of one target.
        "one_replaced": float(cost.mean()),
        # Every state goes to its nearest target, without balance.
        "nearest": float(cost.min(1).values.mean()),
        "energy": energy(states, targets),
        "spread": spread_gap(states, targets),
    }


def answers(known: torch.Tensor, unknown: torch.Tensor, other: torch.Tensor, residuals: torch.Tensor, generator) -> dict[str, torch.Tensor]:
    """Sets with equal sizes. ``residuals`` are deviations of names from the average of their own, other categories."""
    n, average = len(unknown), known.mean(0, keepdim=True)
    pairs = torch.stack([torch.randperm(len(known), generator=generator)[:2] for _ in range(n)])
    weights = torch.randn(n, len(residuals), generator=generator) / len(residuals) ** 0.5
    return {
        "unlisted_names": unknown,
        "target_names": known[:n],
        "one_target": known[:1].expand_as(unknown),
        "average": average.expand_as(unknown),
        "blends": known[pairs].mean(1),
        "random_with_usual_spread": average + torch.einsum("nr,rtd->ntd", weights, residuals),
        "names_of_another_category": other[:n],
    }


def compare(rows: Mapping[str, Mapping], standard, slots: int = 4, seed: int = 0) -> dict:
    groups: dict[int, dict[str, torch.Tensor]] = defaultdict(dict)
    for category, row in rows.items():
        if row["split"] != "train":
            continue
        by_count: dict[int, list] = defaultdict(list)
        for by in row["names"].values():
            state = next(iter(by.values()))
            if len(state) <= slots:
                by_count[len(state)].append(standard(state))
        for count, found in by_count.items():
            if len(found) >= 2 * LEAST:
                groups[count][category] = torch.stack(found)
    generator, found, used = torch.Generator().manual_seed(seed), defaultdict(lambda: defaultdict(list)), 0
    for of_count in groups.values():
        names = list(of_count)
        for i, category in enumerate(names):
            if len(names) < 2:
                continue
            states = of_count[category][torch.randperm(len(of_count[category]), generator=generator)]
            half = len(states) // 2
            others = [of_count[c] for c in names if c != category]
            residuals = torch.cat([x - x.mean(0) for x in others])
            other = max(others, key=len) if len(of_count[names[i - 1]]) < half else of_count[names[i - 1]]
            sets, used = answers(states[half:], states[:half], other, residuals, generator), used + 1
            for kind, x in sets.items():
                for k, v in scores(x, states[half:]).items():
                    found[k][kind].append(v)
    result = {}
    for k, kinds in found.items():
        right = kinds["unlisted_names"]
        result[k] = {
            kind: {"mean": sum(v) / len(v), "unlisted_names_are_better": sum(a < b for a, b in zip(right, v)) / len(v)} for kind, v in kinds.items()
        }
        del result[k]["unlisted_names"]["unlisted_names_are_better"]
    return {"groups": used, "scores": result}


def main(argv: Sequence[str] | None = None) -> int:
    from semantic_expansion.slots import train

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slots", type=Path, required=True, help="output folder of the slot experiment, only read")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = torch.load(args.slots / "states.pt", weights_only=True, map_location="cpu")
    mean, std = train.scale(rows)
    result = compare(rows, lambda s: (s.float() - mean) / std, train.Settings.slots)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
