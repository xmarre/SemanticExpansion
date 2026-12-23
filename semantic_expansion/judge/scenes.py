"""Measure how the identity judge behaves when one image shows several concepts.

Builds collages of four different concepts from clear reference photos, and compares the verdict on
the whole collage with the verdicts on its crops. Crops of single photos show how many false extra
concepts the crops add. Collages separate the concepts more cleanly than real scenes do, so the
recall is optimistic.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from semantic_expansion.judge import calibrate, decision
from semantic_expansion.judge.run import VIEWS, views

SIZE = 768


def fill(image, width: int, height: int):
    """Scale and centre-crop to the exact size."""
    f = max(width / image.width, height / image.height)
    image = image.resize((max(width, round(image.width * f)), max(height, round(image.height * f))))
    x, y = (image.width - width) // 2, (image.height - height) // 2
    return image.crop((x, y, x + width, y + height))


def collage(images: list, cut: tuple[int, int]):
    from PIL import Image

    x, y = cut
    out = Image.new("RGB", (SIZE, SIZE))
    for image, box in zip(images, ((0, 0, x, y), (x, 0, SIZE, y), (0, y, x, SIZE), (x, y, SIZE, SIZE))):
        out.paste(fill(image, box[2] - box[0], box[3] - box[1]), box[:2])
    return out


def summarize(collages: np.ndarray, truth: np.ndarray, singles: np.ndarray, single_truth: np.ndarray, rule: decision.Rule) -> dict:
    """Rates from logits ``[image, view, concept]``. ``truth`` is ``[collage, 4]``."""

    def named(logits):
        return decision.named(logits.reshape(-1, logits.shape[-1]), rule).reshape(logits.shape[:2])

    whole, crops = named(collages)[:, 0], [set(r[1:]) - {-1} for r in named(collages)]
    alone = [set(r[1:]) - {-1} for r in named(singles)]
    return {
        "collages": len(truth),
        "whole_image_names_nothing": round(float((whole < 0).mean()), 4),
        "whole_image_names_absent_concept": round(float(np.mean([w >= 0 and w not in t for w, t in zip(whole, truth)])), 4),
        "crops_recall": round(float(np.mean([len(c & set(t)) / len(t) for c, t in zip(crops, truth)])), 4),
        "crops_false_concepts_per_image": round(float(np.mean([len(c - set(t)) for c, t in zip(crops, truth)])), 4),
        "single_photos": len(single_truth),
        "single_crops_name_true_concept": round(float(np.mean([t in a for a, t in zip(alone, single_truth)])), 4),
        "single_crops_false_concepts_per_image": round(float(np.mean([len(a - {t}) for a, t in zip(alone, single_truth)])), 4),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("hierarchy", nargs="?", default="tropical-plants")
    parser.add_argument("--concepts", type=Path, default=Path("concepts"))
    parser.add_argument("--manifest", type=Path, default=Path("calibration/reference_photos.jsonl"))
    parser.add_argument("--calibration", type=Path, default=Path(f"calibration/{calibrate.JUDGE_ID}"))
    parser.add_argument("--photos", type=Path, default=Path("data/reference_photos"))
    parser.add_argument("--checkpoint", type=Path, default=Path("data/siglip2_so400m14_384.npz"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/gemma_tokenizer.model"))
    parser.add_argument("--out", type=Path, default=Path("calibration/scenes"))
    parser.add_argument("--collages", type=int, default=40)
    parser.add_argument("--singles", type=int, default=60)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    import torch
    from PIL import Image

    from semantic_expansion.judge import siglip2

    hierarchies = calibrate.load_hierarchies(args.concepts)
    hierarchy = hierarchies[args.hierarchy]
    ids = [c["concept_id"] for c in hierarchy["concepts"]]
    rows = [r for r in calibrate.load_manifest(args.manifest, hierarchies) if r["concept_id"] in ids and r["role"] == "error" and r["clear"]]
    failed = calibrate.fetch(rows, args.photos)
    if failed:
        raise SystemExit(f"{len(failed)} photos could not be downloaded, e.g. {failed[0]}")
    by_concept: dict[str, list] = {}
    for r in rows:
        by_concept.setdefault(r["concept_id"], []).append(r)

    def photo(row):
        return Image.open(calibrate.photo_path(args.photos, row)).convert("RGB")

    rng = np.random.default_rng(0)
    pictures, truth = [], []
    for _ in range(args.collages):
        chosen = rng.choice(list(by_concept), 4, replace=False)
        cut = tuple(int(SIZE * v) for v in rng.uniform(0.4, 0.6, 2))
        pictures.append(collage([photo(by_concept[c][rng.integers(len(by_concept[c]))]) for c in chosen], cut))
        truth.append([ids.index(c) for c in chosen])
    singles = [rows[i] for i in rng.choice(len(rows), min(args.singles, len(rows)), replace=False)]
    pictures += [photo(r) for r in singles]

    model = siglip2.load_model(args.checkpoint, args.device, torch.bfloat16)
    texts, owner = decision.concept_texts(hierarchy)
    text = siglip2.embed_texts(model, siglip2.Tokenizer(args.tokenizer), texts)
    vectors = siglip2.embed_images(model, (v for p in pictures for v in views(p)))
    logits = decision.concept_logits(model.logits(vectors, text).numpy(), owner).reshape(len(pictures), VIEWS, -1)
    record = json.loads((args.calibration / f"{args.hierarchy}.json").read_text("utf-8"))
    result = summarize(logits[: len(truth)], np.array(truth), logits[len(truth) :],
                       np.array([ids.index(r["concept_id"]) for r in singles]), decision.Rule(**record["decision_rule"]))
    args.out.mkdir(parents=True, exist_ok=True)
    result = {"judge_id": calibrate.JUDGE_ID, "judge_version": record["judge_version"], "hierarchy_id": args.hierarchy, **result}
    (args.out / f"{args.hierarchy}.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
