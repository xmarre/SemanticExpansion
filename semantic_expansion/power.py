"""How many images does a coverage comparison need, given the measured judge error?

Simulates verdicts through the calibration matrix. The output is planning data, not model evidence.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from semantic_expansion import metrics, records


def simulate(counts: np.ndarray, true_effective: tuple[float, float], n: int, repeats: int, draws: int, seed: int) -> dict:
    """Share of repeats where the interval of the difference excludes zero, and the median half width.

    Each arm spreads its mass evenly over its first ``k`` concepts, so ``k`` is the true effective number.
    """
    rng = np.random.default_rng(seed)
    size = len(counts)
    matrix = metrics.rates(counts)
    detected, widths, estimates = 0, [], []
    for r in range(repeats):
        order = rng.permutation(size - 1)
        arms = {}
        for name, k in zip(("narrow", "wide"), true_effective):
            truth = order[rng.integers(0, int(k), n)]
            u = rng.random(n)[:, None]
            verdict = np.minimum((matrix[truth].cumsum(1) < u).sum(1), size - 1)
            arms[name] = (verdict, np.arange(n))
        out = metrics.compare_arms(arms, counts, draws=draws, seed=r)["wide"]["effective_concepts"]
        d = out["difference"]
        detected += d["low"] > 0
        widths.append((d["high"] - d["low"]) / 2)
        estimates.append(d["estimate"])
    return {"power": detected / repeats, "half_width": float(np.median(widths)), "mean_difference": float(np.mean(estimates))}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("calibration", type=Path, nargs="+")
    parser.add_argument("--effective", type=int, nargs=2, default=(4, 8), metavar=("NARROW", "WIDE"))
    parser.add_argument("--images", type=int, nargs="+", default=(32, 64, 128))
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--draws", type=int, default=100)
    args = parser.parse_args(argv)
    print("hierarchy         images  power  half_width  mean_difference")
    for path in args.calibration:
        counts = np.array(records.load("calibration", path)[0]["counts"])
        for n in args.images:
            s = simulate(counts, tuple(args.effective), n, args.repeats, args.draws, 0)
            print(f"{path.stem:16} {n:7} {s['power']:6.2f} {s['half_width']:11.2f} {s['mean_difference']:16.2f}")


if __name__ == "__main__":
    main()
