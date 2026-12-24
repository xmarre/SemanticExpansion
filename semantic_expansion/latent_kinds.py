"""Apply the rules of stage 1 in ``docs/experiments/krea2-latent-kinds.md`` to measured components.

A pass is a correlation. It permits the next stage and is no evidence that a kind is represented.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import stdev

import numpy as np

CALIBRATION = "monstera"
NON_MEMBERS = ("tulip", "saguaro", "bicycle")
BLOCK, STEP = "10", "2"


def rank_test(shown: Sequence[float], absent: Sequence[float]) -> dict:
    """Area under the curve and exact one-sided p value that ``shown`` is larger. Ties count one half in the area."""
    n, k = len(shown) + len(absent), len(shown)
    values = [*shown, *absent]
    ranks = [sum(v < x for v in values) + (sum(v == x for v in values) + 1) / 2 for x in values]
    doubled = [round(2 * r) for r in ranks]
    ways = [{0: 1}, *({} for _ in range(k))]
    for r in doubled:
        for size in range(k, 0, -1):
            for total, count in ways[size - 1].items():
                ways[size][total + r] = ways[size].get(total + r, 0) + count
    observed = sum(doubled[:k])
    p = sum(c for total, c in ways[k].items() if total >= observed) / sum(ways[k].values())
    area = (observed / 2 - k * (k + 1) / 2) / (k * (n - k))
    return {"area": round(area, 3), "p": round(p, 4)}


def analyze(measured: Mapping, shown: Sequence[int], absent: Sequence[int]) -> dict:
    """``measured`` holds ``replay``, ``directions[block][step][kind]`` and ``components[block][step][kind][seed]``."""
    if not measured["replay"] or not all(measured["replay"].values()):
        return {"reading": "no_measurement"}
    cells = {}
    for block, steps in measured["components"].items():
        for step, kinds in steps.items():
            for value in ("mean", "top"):
                tests = {
                    kind: rank_test([seeds[str(s)][value] for s in shown], [seeds[str(s)][value] for s in absent])
                    for kind, seeds in kinds.items()
                }  # fmt: skip
                cells[f"block {block}, step {step}, {value}"] = tests
    direction = measured["directions"][BLOCK][STEP]
    main = cells[f"block {BLOCK}, step {STEP}, mean"]
    others = {k: t["area"] for k, t in main.items() if k != CALIBRATION}
    stops = {
        "direction_unstable": direction[CALIBRATION]["split_cosine"] < 0.5,
        "not_separated": main[CALIBRATION]["p"] >= 0.05,
        "control_as_good": max(others.values()) >= main[CALIBRATION]["area"],
    }
    spread = {
        kind: round(stdev(row["mean"] for row in seeds.values()) / direction[kind]["named_change"], 3)
        for kind, seeds in measured["components"][BLOCK][STEP].items()
    }
    return {
        "reading": "not_detectable" if any(stops.values()) else "permits_stage_2",
        "stops": stops, "primary": main, "split_cosine": {k: d["split_cosine"] for k, d in direction.items()},
        "spread_over_named_change": spread, "non_members": list(NON_MEMBERS), "secondary": cells,
    }  # fmt: skip


def area(shown: np.ndarray, absent: np.ndarray) -> float:
    return float(np.mean((shown[:, None] > absent[None]) + 0.5 * (shown[:, None] == absent[None])))


def effect_sizes(values: Mapping[str, Mapping[int, float]], shown: Sequence[int], absent: Sequence[int], draws: int = 5_000) -> dict:
    """Area and standardized difference for each direction with 95% bootstrap intervals over images.

    ``best_control`` is chosen again in every draw, so its interval contains the choice of the best of six.
    """
    rng = np.random.default_rng(0)
    data = {k: (np.array([v[s] for s in shown]), np.array([v[s] for s in absent])) for k, v in values.items()}
    picks = [(rng.integers(len(shown), size=len(shown)), rng.integers(len(absent), size=len(absent))) for _ in range(draws)]
    drawn = {k: np.array([area(a[i], b[j]) for i, j in picks]) for k, (a, b) in data.items()}
    interval = lambda x: [round(float(q), 3) for q in np.quantile(x, (0.025, 0.975))]  # noqa: E731
    out = {}
    for k, (a, b) in data.items():
        pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        out[k] = {
            "area": round(area(a, b), 3), "area_interval": interval(drawn[k]),
            "standardized_difference": round(float((a.mean() - b.mean()) / pooled), 3),
        }  # fmt: skip
        if k != CALIBRATION:
            gain = drawn[CALIBRATION] - drawn[k]
            out[k]["monstera_minus_this"] = {"area": round(area(*data[CALIBRATION]) - area(a, b), 3), "interval": interval(gain)}
    controls = [k for k in data if k != CALIBRATION]
    best = np.max([drawn[k] for k in controls], axis=0)
    out["best_control"] = {
        "area": round(max(area(*data[k]) for k in controls), 3),
        "monstera_minus_best": round(area(*data[CALIBRATION]) - max(area(*data[k]) for k in controls), 3),
        "interval": interval(drawn[CALIBRATION] - best),
    }
    return out


def detectable_area(shown: int, absent: int, power: float = 0.8, draws: int = 1_000) -> float:
    """Smallest area, for normal values, that the rank test at 5% finds with the given probability."""
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(draws, shown)), rng.normal(size=(draws, absent))
    null = np.array([area(x, y) for x, y in zip(a, b)])
    limit = np.quantile(null, 0.95)
    for shift in np.arange(0, 4, 0.05):
        found = np.array([area(x + shift, y) for x, y in zip(a, b)])
        if np.mean(found > limit) >= power:
            return round(float(found.mean()), 2)
    raise ValueError("no detectable area")


def within_groups(values: Mapping[int, float], shown: Sequence[int], absent: Sequence[int], group: Mapping[int, str], draws: int = 10_000) -> dict:
    """Compare only images of the same group. The p value shuffles the labels inside each group."""
    def score(present: set[int]) -> tuple[float, int]:
        wins = pairs = 0
        for a in present:
            for b in seeds:
                if b not in present and group[a] == group[b]:
                    wins, pairs = wins + (values[a] > values[b]) + 0.5 * (values[a] == values[b]), pairs + 1
        return wins, pairs

    seeds = [*shown, *absent]
    wins, pairs = score(set(shown))
    if not pairs:
        return {"pairs": 0, "area": None, "p": None}
    rng, blocks = np.random.default_rng(0), {}
    for s in seeds:
        blocks.setdefault(group[s], []).append(s)
    sizes = {g: sum(s in set(shown) for s in rows) for g, rows in blocks.items()}
    null = [score({s for g, rows in blocks.items() for s in rng.permutation(rows)[: sizes[g]].tolist()})[0] for _ in range(draws)]
    counts = {g: [sizes[g], len(rows) - sizes[g]] for g, rows in blocks.items()}
    return {"pairs": pairs, "area": round(wins / pairs, 3), "p": round((sum(n >= wins for n in null) + 1) / (draws + 1), 4), "shown_absent": counts}


def rank_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    rank = lambda x: np.array([(np.sum(x < v) + np.sum(x <= v)) / 2 for v in x])  # noqa: E731
    return round(float(np.corrcoef(rank(np.asarray(a)), rank(np.asarray(b)))[0, 1]), 3)


def region_mask(boxes: Sequence[Sequence[float]], side: int) -> np.ndarray:
    """Positions whose center lies in a box. Boxes are ``x0, y0, x1, y1`` as fractions of the image."""
    center = (np.arange(side) + 0.5) / side
    mask = np.zeros((side, side), bool)
    for x0, y0, x1, y1 in boxes:
        mask |= ((center >= y0) & (center <= y1))[:, None] & ((center >= x0) & (center <= x1))[None]
    return mask


def contrast(maps: Mapping[str, np.ndarray], seeds: Sequence[int], boxes: Mapping[int, Sequence]) -> dict:
    """Mean inside minus outside the marked region, for each direction.

    ``maps`` holds ``[seed, side, side]`` in the order of ``seeds``. Each position is centered over all seeds, so places
    that are high in every image do not count. ``other_images`` applies the same region to images without a region.
    """
    out = {}
    for kind, raw in maps.items():
        x = raw.astype(np.float64)
        x = (x - x.mean(0)) / x.std()
        own, other = [], []
        free = [i for i, s in enumerate(seeds) if not boxes.get(s)]
        for i, s in enumerate(seeds):
            if not boxes.get(s):
                continue
            mask = region_mask(boxes[s], x.shape[1])
            if mask.all() or not mask.any():
                continue
            own.append(x[i][mask].mean() - x[i][~mask].mean())
            other.append(np.mean([x[j][mask].mean() - x[j][~mask].mean() for j in free]) if free else np.nan)
        own, other = np.array(own), np.array(other)
        n, up = len(own), int((own > 0).sum())
        out[kind] = {
            "images": n, "inside_minus_outside": round(float(own.mean()), 3), "error": round(float(own.std(ddof=1) / n**0.5), 3),
            "positive": up, "other_images": None if np.isnan(other).any() else round(float(other.mean()), 3),
        }  # fmt: skip
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measured", type=Path)
    parser.add_argument("labels", type=Path, help='JSON: {"shown": [seeds], "absent": [seeds]}')
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    groups = json.loads(args.labels.read_text("utf-8"))
    result = analyze(json.loads(args.measured.read_text("utf-8")), groups["shown"], groups["absent"])
    args.output.write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "secondary"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
