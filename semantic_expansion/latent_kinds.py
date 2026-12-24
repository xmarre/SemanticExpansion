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
NON_MEMBERS = ("tulip", "pine", "bicycle")
BLOCK, STEP = "10", "2"


def from_report(report: Mapping) -> dict:
    """Bring the report of ``interventions.run components`` into the form that ``analyze`` reads."""
    out: dict = {"replay": {str(r["seed"]): r["equal"] for r in report["replay"]}, "directions": {}, "components": {}}
    if not report["measured"]:
        return {**out, "replay": out["replay"] | {"all": False}}
    kinds, seeds = report["axes"]["kinds"], report["axes"]["measured_seeds"]
    for cell in report["cells"]:
        block, step, d = str(cell["block"]), str(cell["step"]), cell["directions"]
        out["directions"].setdefault(block, {})[step] = {
            # The change along a direction from the other half of the seeds, which did not build that direction.
            k: {"split_cosine": d["half_cosine"][i], "named_change": d["mean_change_along_other_half"][i], "length": d["length"][i]}
            for i, k in enumerate(kinds)
        }  # fmt: skip
        out["components"].setdefault(block, {})[step] = {
            k: {str(s): {"mean": cell["components"][j][i], "top": cell["highest"][j][i]} for j, s in enumerate(seeds)}
            for i, k in enumerate(kinds)
        }  # fmt: skip
    return out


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
    # The direction is a contrast between names, and ``named_change`` is the whole change by one name along it. ``length`` is
    # the contrasted change along the same direction. The two answer different questions, so both ratios are given.
    contrasted = {
        kind: round(stdev(row["mean"] for row in seeds.values()) / direction[kind]["length"], 3)
        for kind, seeds in measured["components"][BLOCK][STEP].items() if "length" in direction[kind]
    }  # fmt: skip
    return {
        "reading": "not_detectable" if any(stops.values()) else "permits_stage_2",
        "stops": stops, "primary": main, "split_cosine": {k: d["split_cosine"] for k, d in direction.items()},
        "spread_over_named_change": spread, "spread_over_contrasted_change": contrasted, "non_members": list(NON_MEMBERS), "secondary": cells,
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


def coupling(rows: Sequence[Sequence[float]], cosines: Sequence[Sequence[float]]) -> dict:
    """How far the components of one cell are one shared quantity. ``rows`` is ``[seed, kind]``, calibration kind first."""
    r, cosine = np.corrcoef(np.asarray(rows, float).T), np.asarray(cosines, float)
    pairs = np.triu_indices(len(r), 1)
    share = np.linalg.eigvalsh(r)[::-1] / len(r)
    return {
        "first_axis_share": round(float(share[0]), 3), "second_axis_share": round(float(share[1]), 3),
        "median_abs_correlation": round(float(np.median(np.abs(r[pairs]))), 3), "max_abs_correlation": round(float(np.abs(r[pairs]).max()), 3),
        "correlation_with_calibration": r[0].round(3).tolist(), "cosine_with_calibration": cosine[0].round(3).tolist(),
        "pairs_more_correlated_than_their_directions": [int((np.abs(r[pairs]) > np.abs(cosine[pairs])).sum()), len(pairs[0])],
    }  # fmt: skip


def best_of_many(values: Mapping[str, Mapping[int, float]], shown: Sequence[int], absent: Sequence[int], draws: int = 20_000) -> dict:
    """Chance that the best of all given values reaches the observed best area. Shuffled labels keep the values' dependence."""
    x = np.array([[v[s] for s in (*shown, *absent)] for v in values.values()], float)
    rank = np.array([[(np.sum(v < q) + np.sum(v <= q) + 1) / 2 for q in v] for v in x])
    n, pairs, rng = len(shown), len(shown) * len(absent), np.random.default_rng(0)
    areas = lambda pick: (rank[:, pick].sum(1) - n * (n + 1) / 2) / pairs  # noqa: E731
    seen = areas(np.arange(n))
    null = np.array([areas(rng.permutation(x.shape[1])[:n]) for _ in range(draws)])
    p = lambda hits: round((int(hits.sum()) + 1) / (draws + 1), 3)  # noqa: E731
    return {
        "values": len(x), "best": list(values)[int(seen.argmax())], "area": round(float(seen.max()), 3),
        "p_one_sided": p(null.max(1) >= seen.max() - 1e-9), "p_two_sided": p(np.abs(null - 0.5).max(1) >= np.abs(seen - 0.5).max() - 1e-9),
    }  # fmt: skip


def highest_positions(maps: Mapping[str, np.ndarray], seeds: Sequence[int], shown: Sequence[int], absent: Sequence[int], share: float = 0.05) -> dict:
    """Where the highest positions lie, and what they separate, with and without the outer border and the mean over seeds."""
    out = {}
    for kind, raw in maps.items():
        x = raw.astype(np.float64)
        side = x.shape[1]
        edge = np.zeros((side, side), bool)
        edge[[0, -1]] = edge[:, [0, -1]] = True
        edge, flat = edge.ravel(), x.reshape(len(x), -1)
        count = int(np.ceil(share * flat.shape[1]))
        row = {"uniform_border_share": round(float(edge.mean()), 4)}
        for name, y in (("raw", flat), ("centered", flat - flat.mean(0))):
            top = lambda z, count=count: dict(zip(seeds, np.sort(z, 1)[:, -count:].mean(1)))  # noqa: E731
            separates = lambda v: round(area(np.array([v[s] for s in shown]), np.array([v[s] for s in absent])), 3)  # noqa: E731
            row[name] = {
                "border_share": round(float(edge[np.argsort(-y, 1)[:, :count]].mean()), 3),
                "area": separates(top(y)), "area_without_border": separates(top(y[:, ~edge])),
            }  # fmt: skip
        row["mean_area"] = separates(dict(zip(seeds, flat.mean(1))))
        row["mean_area_without_border"] = separates(dict(zip(seeds, flat[:, ~edge].mean(1))))
        out[kind] = row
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


def contrast(
    maps: Mapping[str, np.ndarray], seeds: Sequence[int], boxes: Mapping[int, Sequence], skip: Mapping[int, Sequence] | None = None
) -> dict:
    """Mean inside minus outside the marked region, for each direction.

    ``maps`` holds ``[seed, side, side]`` in the order of ``seeds``. Each position is centered over all seeds, so places
    that are high in every image do not count. ``other_images`` applies the same region to images without a region.
    ``skip`` holds boxes that belong to neither side.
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
            left_out = region_mask((skip or {}).get(s, []), x.shape[1])
            inside = region_mask(boxes[s], x.shape[1])
            inside, outside = inside & ~left_out, ~inside & ~left_out
            if not inside.any() or not outside.any():
                continue
            own.append(x[i][inside].mean() - x[i][outside].mean())
            other.append(np.mean([x[j][inside].mean() - x[j][outside].mean() for j in free]) if free else np.nan)
        own, other = np.array(own), np.array(other)
        n, up = len(own), int((own > 0).sum())
        out[kind] = {
            "images": n, "inside_minus_outside": round(float(own.mean()), 3), "error": round(float(own.std(ddof=1) / n**0.5), 3),
            "positive": up, "other_images": None if np.isnan(other).any() else round(float(other.mean()), 3),
        }  # fmt: skip
    return out


def overlap(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    boxes = [[max(p[0], q[0]), max(p[1], q[1]), min(p[2], q[2]), min(p[3], q[3])] for p in a for q in b]
    return [x for x in boxes if x[0] < x[2] and x[1] < x[3]]


def scene_axes(d: np.ndarray, count: int = 2) -> np.ndarray:
    """First axes of the distances between images (classical scaling), ``[images, count]``."""
    n = len(d)
    center = np.eye(n) - 1 / n
    values, vectors = np.linalg.eigh(-0.5 * center @ d**2 @ center)
    return vectors[:, ::-1][:, :count] * np.sqrt(np.maximum(values[::-1][:count], 0))


def secondary(measured: Mapping, groups: Mapping, regions: Mapping[int, dict], bright: Mapping[int, float], axes: Mapping[int, np.ndarray], maps: Mapping[str, np.ndarray], seeds: Sequence[int]) -> dict:
    """Report for the primary block and step. ``maps`` holds ``[seed, side, side]`` for each kind."""
    shown, absent = groups["shown"], groups["absent"]
    values = {k: {int(s): v["mean"] for s, v in rows.items()} for k, rows in measured["components"][BLOCK][STEP].items()}
    size = lambda s, name: float(region_mask(regions[s][name], 256).mean())  # noqa: E731
    features = {
        "bright_top": bright, "scene_axis_1": {s: axes[s][0] for s in seeds}, "scene_axis_2": {s: axes[s][1] for s in seeds},
        "monstera_area": {s: size(s, "monstera") for s in seeds}, "banana_like_area": {s: size(s, "banana_like") for s in seeds},
    }  # fmt: skip
    used, scene = [*shown, *absent], {s: regions[s]["scene"] for s in seeds}
    red = {s: str(regions[s]["red_foliage"]) for s in seeds}
    boxes = {name: {s: regions[s][name] for s in seeds} for name in ("monstera", "banana_like")}
    unsure = {s: [*regions[s].get("monstera_uncertain", []), *overlap(regions[s]["monstera"], regions[s]["banana_like"])] for s in seeds}
    return {
        "by_seed": {k: {str(s): round(v[s], 4) for s in seeds} for k, v in values.items()},
        "effect_sizes": effect_sizes(values, shown, absent), "detectable_area_rank_test": detectable_area(len(shown), len(absent)),
        "images_in_correlations": len(used),
        "correlation_with_component": {k: {f: rank_correlation([v[s] for s in used], [x[s] for s in used]) for f, x in features.items()} for k, v in values.items()},
        "correlation_with_monstera_shown": {f: rank_correlation([float(s in shown) for s in used], [x[s] for s in used]) for f, x in features.items()},
        "within_scene": {k: within_groups(v, shown, absent, scene) for k, v in values.items()},
        "within_red_foliage": {k: within_groups(v, shown, absent, red) for k, v in values.items()},
        "monstera_region": contrast(maps, seeds, boxes["monstera"], unsure), "banana_like_region": contrast(maps, seeds, boxes["banana_like"], unsure),
    }  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measured", type=Path)
    parser.add_argument("labels", type=Path, help='JSON: {"shown": [seeds], "absent": [seeds]}')
    parser.add_argument("--regions", type=Path)
    parser.add_argument("--positions", type=Path, help="projection at each position: array ``projection`` with axis values beside it")
    parser.add_argument("--scenes", type=Path, help="folder with index.jsonl and distances.npz of the scene repetition study")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    groups = json.loads(args.labels.read_text("utf-8"))
    report = json.loads(args.measured.read_text("utf-8"))
    measured = from_report(report) if "cells" in report or "measured" in report else report
    result = analyze(measured, groups["shown"], groups["absent"])
    if report.get("cells") and result["reading"] != "no_measurement":
        if report["axes"]["kinds"][0] != CALIBRATION:
            raise ValueError(f"the first kind must be {CALIBRATION}")
        result["coupling"] = {
            f"block {c['block']}, step {c['step']}, {name}": coupling(c[field], c["directions"]["cosine_between_kinds"])
            for c in report["cells"] for name, field in (("mean", "components"), ("top", "highest"))
        }  # fmt: skip
        result["best_of_all_values"] = best_of_many({
            f"block {b}, step {t}, {v}": {int(s): row[v] for s, row in kinds[CALIBRATION].items()}
            for b, steps in measured["components"].items() for t, kinds in steps.items() for v in ("mean", "top")
        }, groups["shown"], groups["absent"])  # fmt: skip
    if args.positions and result["reading"] != "no_measurement":
        lines = lambda path: [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]  # noqa: E731
        z = np.load(args.positions)
        seeds, kinds = [int(s) for s in z["seed"]], [str(k) for k in z["kind"]]
        cell = z["projection"][[str(b) for b in z["block"]].index(BLOCK), [str(t) for t in z["step"]].index(STEP)]
        side = round(cell.shape[-1] ** 0.5)
        index = [(i, r) for i, r in enumerate(lines(args.scenes / "index.jsonl")) if (r["source"], r["arm"], r["form"]) == ("krea2-gap-check", "turbo", "generic")]
        rows = {r["seed"]: i for i, r in index}
        d = np.load(args.scenes / "distances.npz")
        d = d[d.files[0]].astype(np.float64)[np.ix_([rows[s] for s in seeds], [rows[s] for s in seeds])]
        maps = {k: cell[i].reshape(len(seeds), side, side) for i, k in enumerate(kinds)}
        result["secondary_analysis"] = secondary(
            measured, groups, {r["seed"]: r for r in lines(args.regions)}, {r["seed"]: r["bright_top"] for _, r in index},
            dict(zip(seeds, scene_axes(d))), maps, seeds,
        )  # fmt: skip
        result["highest_positions"] = highest_positions(maps, seeds, groups["shown"], groups["absent"])
    args.output.write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "secondary"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
