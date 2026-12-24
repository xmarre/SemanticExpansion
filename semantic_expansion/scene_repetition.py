"""Measure how strongly images repeat one scene, separately from which concepts they show.

``measure`` turns images into a matrix of scene distances. The distance of two images is the mean Euclidean distance
of their SigLIP 2 patch features at equal positions on a 9x9 grid. It reacts to content and to its position. It is a
measure of repetition only, never evidence for concept coverage, and it is not calibrated against human judgment.
``analyze`` computes the reported numbers from that matrix and from blind labels, so it needs no images.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from math import comb
from pathlib import Path

import numpy as np

GRID = 9
TALL = {f"tropical-plants.{name}" for name in ("banana", "bird-of-paradise", "travellers-palm", "heliconia")}
BRIGHT = 150  # smallest channel of a pixel that counts as wall or open sky


def distances(features: np.ndarray) -> np.ndarray:
    """``[images, cells, dim]`` to the mean distance at equal cells, ``[images, images]``."""
    x = features.astype(np.float32)
    square = (x**2).sum(-1)
    total = np.zeros((len(x), len(x)), np.float64)
    for c in range(x.shape[1]):
        d = square[:, c, None] + square[None, :, c] - 2 * x[:, c] @ x[:, c].T
        total += np.sqrt(np.maximum(d, 0))
    np.fill_diagonal(total, 0)
    return total / x.shape[1]


def spread(d: np.ndarray, rows: Sequence[int]) -> tuple[float, float]:
    """Mean distance between the images ``rows`` of one prompt, with the jackknife error over images."""
    block, n = d[np.ix_(rows, rows)], len(rows)
    if n < 3:
        raise ValueError("the spread needs at least 3 images")
    left_out = (block.sum() - 2 * block.sum(1)) / ((n - 1) * (n - 2))
    error = np.sqrt((n - 1) / n * ((left_out - left_out.mean()) ** 2).sum())
    return float(block.sum() / (n * (n - 1))), float(error)


def to_reference(d: np.ndarray, rows: Sequence[int], reference: Sequence[int], seeds: np.ndarray) -> float:
    """Mean distance to reference images of other seeds, so shared noise does not count as a shared scene."""
    return float(np.mean([np.mean([d[i, j] for j in reference if seeds[j] != seeds[i]]) for i in rows]))


def unlike(d: np.ndarray, groups: Sequence[Sequence[int]], seeds: np.ndarray) -> float:
    """Mean distance between images of different prompts and different seeds."""
    return float(np.mean([d[i, j] for a in groups for b in groups if a is not b
                          for i in a for j in b if seeds[i] != seeds[j]]))  # fmt: skip


def seed_effect(d: np.ndarray, rows: Sequence[int], reference: Sequence[int], draws: int = 20_000) -> dict:
    """Is an image closer to the reference image of its own seed? Both lists have the same seeds in the same order."""
    m, n = d[np.ix_(rows, reference)], len(rows)
    rng = np.random.default_rng(0)
    same = np.trace(m) / n
    null = np.array([m[np.arange(n), rng.permutation(n)].mean() for _ in range(draws)])
    other = (m.sum() - np.trace(m)) / (n * (n - 1))
    p = (np.sum(null <= same + 1e-9) + 1) / (draws + 1)
    return {"same_seed": round(float(same), 2), "other_seed": round(float(other), 2), "p": round(float(p), 5)}


def co_occurrence(a: Sequence[bool], b: Sequence[bool]) -> dict:
    """Observed and expected joint count of two features, with a two-sided Fisher test.

    A feature that is in all images or in none cannot show dependence, so ``p`` is then ``None``.
    """
    n, ka, kb = len(a), sum(a), sum(b)
    both = sum(x and y for x, y in zip(a, b, strict=True))
    out = {"images": n, "first": ka, "second": kb, "both": both, "expected_both": round(ka * kb / n, 1), "p": None}
    if 0 < ka < n and 0 < kb < n:
        prob = {k: comb(ka, k) * comb(n - ka, kb - k) / comb(n, kb) for k in range(max(0, ka + kb - n), min(ka, kb) + 1)}
        out["p"] = round(sum(p for p in prob.values() if p <= prob[both] * (1 + 1e-9)), 3)
    return out


def has_anchor(row: dict) -> bool:
    """The tall plant of the banana form. The flag covers undecided plants only, so identified ones count as well."""
    return bool(row["banana_like_plant"] or TALL.intersection(row["clear"]))


def measure(index: list[dict], root: Path, checkpoint: Path, batch: int = 6) -> tuple[np.ndarray, list[float]]:
    """Return the distance matrix and, per image, the bright share of the upper three eighths."""
    import torch
    from PIL import Image

    from semantic_expansion.judge import siglip2

    model = siglip2.load_model(checkpoint)
    features, bright = [], []
    with torch.inference_mode():
        for start in range(0, len(index), batch):
            images = [Image.open(root / row["file"]).convert("RGB") for row in index[start : start + batch]]
            x = torch.stack([siglip2.preprocess(image) for image in images])
            x = model.patch(x).flatten(2).transpose(1, 2) + model.img_pos
            for block in model.img_blocks:
                x = block(x)
            side = siglip2.IMAGE_SIZE // siglip2.PATCH // GRID
            x = model.img_norm(x).view(len(images), GRID, side, GRID, side, -1).mean((2, 4))
            features.append(x.flatten(1, 2).numpy())
            for image in images:
                small = np.asarray(image.resize((16, 16), Image.Resampling.BOX))
                bright.append(float((small[:6].min(-1) > BRIGHT).mean()))
    return distances(np.concatenate(features)), bright


def analyze(index: list[dict], d: np.ndarray) -> dict:
    """Index rows hold ``arm``, ``form``, ``concept``, ``seed``, ``bright_top`` and the blind labels of the image."""
    seeds = np.array([row["seed"] for row in index])
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i in sorted(range(len(index)), key=lambda i: index[i]["seed"]):
        groups[index[i]["arm"], index[i]["form"], index[i]["concept"]].append(i)
    generic = groups["turbo", "generic", None]

    def name(key):
        return ".".join(str(k) for k in key if k)

    spreads = {name(k): dict(zip(("mean", "error"), (round(v, 2) for v in spread(d, r))), images=len(r))
               for k, r in groups.items() if len(r) >= 4}  # fmt: skip
    bare = [r for (_, form, _), r in groups.items() if form == "bare" and len(r) >= 4]

    pull: dict[str, dict] = {}
    for form in ("bare", "name-first-species", "in-category-species", "in-category"):
        chosen = [r for (arm, f, _), r in groups.items() if arm == "turbo" and f == form]
        values = [to_reference(d, r, generic, seeds) for r in chosen]
        pull[form] = {"mean": round(float(np.mean(values)), 2), "min": round(min(values), 2),
                      "max": round(max(values), 2), "names": len(values)}  # fmt: skip
    pull["generic"] = {"mean": round(to_reference(d, generic, generic, seeds), 2)}

    by_seed = {seeds[i]: i for i in generic}
    coupling = {
        name(k): seed_effect(d, r, [by_seed[seeds[i]] for i in r])
        for k, r in groups.items()
        if len(r) >= 8 and k[0] == "turbo" and k[1] != "generic"
    }

    rows = [index[i] for i in generic]
    anchor = [has_anchor(row) for row in rows]
    monstera = ["tropical-plants.monstera" in row["clear"] for row in rows]
    red = [bool({"tropical-plants.ti-plant", "tropical-plants.croton"} & set(row["clear"])) for row in rows]
    dependence = {"monstera and red foliage": co_occurrence(monstera, red),
                  "tall banana-like plant and monstera": co_occurrence(anchor, monstera)}  # fmt: skip
    for limit in (0.15, 0.25, 0.4):
        open_top = [row["bright_top"] > limit for row in rows]
        dependence[f"monstera and bright background > {limit}"] = co_occurrence(monstera, open_top)
        dependence[f"red foliage and bright background > {limit}"] = co_occurrence(red, open_top)

    different = [r for (_, f, _), r in groups.items() if f == "in-category"]
    second = groups.get(("turbo", "plants of the tropics", None))
    landforms = groups.get(("turbo", "landforms-generic", None))
    comparison = {}
    if second:
        between = to_reference(d, second, generic, seeds)
        own = (spread(d, second)[0] + spread(d, generic)[0]) / 2
        scale = unlike(d, different, seeds) - spread(d, generic)[0]
        labels = [index[i] for i in second]
        tall = [has_anchor(row) for row in labels]
        ti = ["tropical-plants.ti-plant" in row["clear"] for row in labels]
        comparison["second_wording"] = {"between_wordings": round(between, 2), "own_spread": round(own, 2),
                                        "r": round((between - own) / scale, 2)}  # fmt: skip
        comparison["second_wording"]["banana-like plant and ti plant"] = co_occurrence(tall, ti)
        bright = [{index[i]["seed"]: index[i]["bright_top"] > 0.25 for i in g} for g in (generic, second)]
        shared = sorted(bright[0].keys() & bright[1].keys())
        pair = [[b[s] for s in shared] for b in bright]
        comparison["second_wording"]["bright background in both wordings, same seed"] = co_occurrence(*pair)
    if landforms:
        named = [r for (_, f, _), r in groups.items() if f == "landforms-in-category"]
        comparison["repetition_q"] = {
            "plants": round(spread(d, generic)[0] / unlike(d, different, seeds), 2),
            "landforms": round(spread(d, landforms)[0] / unlike(d, named, seeds), 2),
        }

    anchors: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in index:
        # A prompt that names a plant of this form says nothing about the default scene.
        concept = (row["concept"] or "").removesuffix("-flower").removesuffix("-rostrata")
        if row["form"] == "three-names" or (
            f"tropical-plants.{concept}" in TALL and not row["form"].startswith("generic-from")
        ):
            continue
        key = f"{row['arm']}.{row['form']}"
        anchors[key][0] += has_anchor(row)
        anchors[key][1] += 1
    return {
        "images": len(index),
        "spread": dict(sorted(spreads.items())),
        "spread_between_different_bare_names": round(unlike(d, bare, seeds), 2),
        "distance_to_generic_scene": pull,
        "seed_effect": dict(sorted(coupling.items())),
        "co_occurrence_generic": dependence,
        "second_run": comparison,
        "banana_like_plant": {k: f"{a} of {n}" for k, (a, n) in sorted(anchors.items())},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="folder with index.jsonl; receives distances.npz and analysis.json")
    parser.add_argument("--images", type=Path, help="measure again from the images; index files are relative to this")
    parser.add_argument("--checkpoint", type=Path, help="SigLIP 2 checkpoint of the identity judge")
    args = parser.parse_args(argv)
    path = args.directory / "index.jsonl"
    index = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    if args.images:
        if not args.checkpoint:
            parser.error("--images needs --checkpoint")
        d, bright = measure(index, args.images, args.checkpoint)
        index = [{**row, "bright_top": round(b, 3)} for row, b in zip(index, bright, strict=True)]
        path.write_text("".join(json.dumps(row) + "\n" for row in index), "utf-8")
        np.savez_compressed(args.directory / "distances.npz", distances=d.astype(np.float32))
    d = np.load(args.directory / "distances.npz")["distances"].astype(np.float64)
    if len(d) != len(index):
        raise ValueError("distances.npz and index.jsonl have different lengths")
    text = json.dumps(analyze(index, d), indent=1) + "\n"
    (args.directory / "analysis.json").write_text(text, "utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
