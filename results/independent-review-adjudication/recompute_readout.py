"""Recompute the statistics of the Monstera readout from stored projections. Numpy only, no project code.

    python recompute_readout.py <branch root with results/krea2-latent-kinds> <positions.turbo.npz> <output.json>

The position file holds the image rows of the generic runs along each unit direction for every block, step, kind and
seed. It is too large for the repository. Its SHA-256 is written to the output.
"""

import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

root, positions, output = map(Path, sys.argv[1:])
data = root / "results" / "krea2-latent-kinds"
report = json.loads((data / "components.turbo.json").read_text())
labels = json.loads((data / "monstera_labels.json").read_text())
scenes = [json.loads(x) for x in (root / "results/krea2-scene-repetition/index.jsonl").read_text().splitlines()]
bright = {r["seed"]: r["bright_top"] for r in scenes if r["source"] == "krea2-gap-check" and r["arm"] == "turbo" and r["form"] == "generic"}

file = np.load(positions)
x = file["projection"].astype(np.float64)  # block, step, kind, seed, position
blocks, steps, kinds, seeds = file["block"].tolist(), file["step"].tolist(), file["kind"].tolist(), file["seed"].tolist()
shown = np.array([s in labels["shown"] for s in seeds])
known = np.array([s not in labels["probable"] for s in seeds])
ring = np.zeros((64, 64), bool)
ring[[0, -1]] = ring[:, [0, -1]] = True
ring = ring.ravel()
TOP = 205  # ceil(0.05 * 4096)
rng = np.random.default_rng(20261224)


def auc(v, pos=shown, use=known):
    a, b = v[pos & use], v[~pos & use]
    return float(((a[:, None] > b) + 0.5 * (a[:, None] == b)).mean())


def exact_p(v, pos=shown, use=known):
    """One-sided exact rank-sum p that the positives are higher. Counts subsets by dynamic programming."""
    v, pos = v[use], pos[use]
    ranks = v.argsort().argsort() + 1
    assert len(set(v.tolist())) == len(v), "ties"
    k, table = int(pos.sum()), {(0, 0): 1}
    for r in ranks.tolist():
        for (n, t), c in list(table.items()):
            if n < k:
                table[n + 1, t + r] = table.get((n + 1, t + r), 0) + c
    total = ranks[pos].sum()
    return sum(c for (n, t), c in table.items() if n == k and t >= total) / comb(len(v), k)


def rank(v):
    return v.argsort().argsort().astype(float)


top = lambda m: np.sort(m, -1)[..., -TOP:].mean(-1)  # noqa: E731
result = {"positions_sha256": hashlib.sha256(positions.read_bytes()).hexdigest(), "kinds": kinds, "cells": {}}
m = kinds.index("monstera")
values = {}
for i, block in enumerate(blocks):
    for j, step in enumerate(steps):
        cell, p = next(c for c in report["cells"] if (c["block"], c["step"]) == (block, step)), x[i, j]
        mean, high = p.mean(-1), top(p)
        d = cell["directions"]
        length, cosine = np.array(d["length"]), np.array(d["cosine_between_kinds"])
        assert np.allclose(mean.T, cell["components"], rtol=1e-4) and np.allclose(high.T, cell["highest"], rtol=1e-4)
        # The contrast directions, scaled by their lengths, add up to zero. The projections inherit this exactly.
        residue = np.abs(np.einsum("k,ksp->sp", length, p)).max() / np.abs(length[:, None, None] * p).max()
        centered = mean - mean.mean(1, keepdims=True)
        share = np.linalg.svd(centered, compute_uv=False) ** 2
        r = np.corrcoef(mean)
        off = np.abs(r[np.triu_indices(7, 1)])
        # Share of the first axis if the states had equal variance in all directions: the geometry of the directions alone.
        isotropic = np.linalg.eigvalsh(cosine)[::-1]
        at = np.argsort(p, -1)[..., -TOP:]
        by_place = p - p.mean(1, keepdims=True)
        name = f"b{block}.s{step}"
        values[name, "mean"], values[name, "top"] = mean[m], high[m]
        result["cells"][name] = {
            "auc_mean": {k: round(auc(mean[n]), 3) for n, k in enumerate(kinds)},
            "auc_top": {k: round(auc(high[n]), 3) for n, k in enumerate(kinds)},
            "p_mean": round(exact_p(mean[m]), 4), "p_top": round(exact_p(high[m]), 4),
            "sum_of_scaled_projections": float(residue),
            "first_axes_share": [round(float(s), 3) for s in (share / share.sum())[:3]],
            "first_axis_share_standardized": round(float(np.linalg.eigvalsh(r)[-1] / 7), 3),
            "first_axis_share_if_isotropic": round(float(isotropic[0] / isotropic.sum()), 3),
            "correlation": {"median_abs": round(float(np.median(off)), 3), "max_abs": round(float(off.max()), 3)},
            "monstera_correlation": {k: round(float(r[m, n]), 3) for n, k in enumerate(kinds)},
            "monstera_cosine": {k: round(float(cosine[m, n]), 3) for n, k in enumerate(kinds)},
            "ring_share_of_top": {k: round(float(ring[at[n]].mean()), 3) for n, k in enumerate(kinds)},
            "monstera_without_ring": {"mean": round(auc(p[m][:, ~ring].mean(-1)), 3), "top": round(auc(np.sort(p[m][:, ~ring], -1)[:, -192:].mean(-1)), 3)},
            "monstera_top_centered_by_place": round(auc(top(by_place[m])), 3),
            "length": dict(zip(kinds, np.round(length, 1).tolist())),
            "named_change_other_half": dict(zip(kinds, np.round(d["mean_change_along_other_half"], 1).tolist())),
            "split_cosine": dict(zip(kinds, np.round(d["half_cosine"], 3).tolist())),
        }  # fmt: skip

primary = x[blocks.index(10), steps.index(2)]
b = np.array([bright[s] for s in seeds])
mean = primary.mean(-1)
result["primary"] = {
    "ring_share_expected": round(float(ring.mean()), 4),
    "brightness_rank_correlation": {k: round(float(np.corrcoef(rank(mean[n]), rank(b))[0, 1]), 3) for n, k in enumerate(kinds)},
    "brightness_rank_correlation_without_probable_image": {k: round(float(np.corrcoef(rank(mean[n][known]), rank(b[known]))[0, 1]), 3) for n, k in enumerate(kinds)},
    "monstera_bicycle_rank_correlation": round(float(np.corrcoef(rank(mean[m]), rank(mean[kinds.index("bicycle")]))[0, 1]), 3),
    "lower_half_auc": round(auc(primary[m][:, 2048:].mean(-1)), 3), "upper_half_auc": round(auc(primary[m][:, :2048].mean(-1)), 3),
}  # fmt: skip

late = values["b12.s3", "top"]
as_shown = shown | ~known
result["late_exception"] = {
    "auc": round(auc(late), 4), "p": round(exact_p(late), 4),
    "probable_as_shown": [round(auc(late, as_shown, known | True), 4), round(exact_p(late, as_shown, known | True), 4)],
    "probable_as_absent": [round(auc(late, shown, known | True), 4), round(exact_p(late, shown, known | True), 4)],
}  # fmt: skip
ps = sorted(exact_p(v) for v in values.values())
result["late_exception"]["holm_smallest_of_18"] = round(min(1, 18 * ps[0]), 4)
result["late_exception"]["benjamini_hochberg_smallest"] = round(min(18 * q / (n + 1) for n, q in enumerate(ps)), 4)
# Largest AUC of 18 under random labels. The values of an image move together, so their correlation is kept.
stack = np.array([np.argsort(np.argsort(v[known])) + 1 for v in values.values()], float)
n, k, draws = int(known.sum()), int((shown & known).sum()), 100_000
to_auc = lambda ranks: (ranks - k * (k + 1) / 2) / (k * (n - k))  # noqa: E731
best = np.array([to_auc(stack[:, rng.permutation(n)[:k]].sum(1)) for _ in range(draws)])
observed = to_auc(stack[:, shown[known]].sum(1)).max()
result["late_exception"]["max_of_18_permutation_p"] = round(float(((best.max(1) >= observed - 1e-12).sum() + 1) / (draws + 1)), 4)
output.write_text(json.dumps(result, indent=1) + "\n")
