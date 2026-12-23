"""Judge the identity dimension of a run directory with the calibrated SigLIP 2 rule.

Each image is judged as a whole and in four overlapping corner crops, because the whole-image
verdict usually names nothing when a scene shows several kinds. ``extra.views`` holds the concept
named in each view, or null, and ``extra.view_scores`` the raw concept scores of each view in the
concept order of the hierarchy file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from semantic_expansion import records
from semantic_expansion.judge import calibrate, decision


CROP = 0.6
VIEWS = 5


def views(image) -> list:
    """The whole image, then its top-left, bottom-left, top-right and bottom-right crops."""
    width, height = image.size
    w, h = int(CROP * width), int(CROP * height)
    return [image] + [image.crop((x, y, x + w, y + h)) for x in (0, width - w) for y in (0, height - h)]


def judge_run(run_dir: Path, hierarchies: dict, calibration_dir: Path, model, tokenizer) -> Path:
    from PIL import Image

    from semantic_expansion.judge import siglip2

    prompts = {p["prompt_id"]: p for p in records.load("prompt", run_dir / "prompts.jsonl")}
    images = [i for i in records.load("image", run_dir / "images.jsonl") if i["status"] == "ok"]
    out = run_dir / "judgments" / f"{calibrate.JUDGE_ID}.jsonl"
    done = {(j["image_id"], j["hierarchy_id"]) for j in records.load("judgment", out)} if out.exists() else set()
    for hid in sorted({p["hierarchy_id"] for p in prompts.values() if p["hierarchy_id"]}):
        hierarchy = hierarchies[hid]
        todo = [i for i in images if prompts[i["prompt_id"]]["hierarchy_id"] == hid and (i["image_id"], hid) not in done]
        if not todo:
            continue
        calibration = records.load("calibration", calibration_dir / f"{hid}.json")[0]
        rule = decision.Rule(**calibration["decision_rule"])
        texts, owner = decision.concept_texts(hierarchy)
        text = siglip2.embed_texts(model, tokenizer, texts)
        for start in range(0, len(todo), 64):
            chunk = todo[start : start + 64]
            vectors = siglip2.embed_images(model, (v for i in chunk for v in views(Image.open(run_dir / i["path"]).convert("RGB"))))
            logits = decision.concept_logits(model.logits(vectors, text).numpy(), owner)
            named = decision.named(logits, rule).reshape(-1, VIEWS)
            ids = [c["concept_id"] for c in hierarchy["concepts"]]
            records.append("judgment", out, [
                {"schema_version": "1.0", "image_id": i["image_id"], "judge_id": calibrate.JUDGE_ID,
                 "judge_version": calibration["judge_version"], "hierarchy_id": hid, "blinded": True,
                 "abstained": False, "identity": decision.scene_identity(hierarchy, per_view, rule),
                 "fidelity": None, "context": None, "hybrid": None, "quality": None,
                 "extra": {"views": [ids[v] if v >= 0 else None for v in row],
                           "view_scores": np.round(per_view, 3).tolist()}}
                for i, per_view, row in zip(chunk, logits.reshape(-1, VIEWS, len(ids)), named)])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--concepts", type=Path, default=Path("concepts"))
    parser.add_argument("--calibration", type=Path, default=Path(f"calibration/{calibrate.JUDGE_ID}"))
    parser.add_argument("--checkpoint", type=Path, default=Path("data/siglip2_so400m14_384.npz"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/gemma_tokenizer.model"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    import torch

    from semantic_expansion.judge import siglip2

    model = siglip2.load_model(args.checkpoint, args.device, torch.bfloat16)
    out = judge_run(args.run_dir, calibrate.load_hierarchies(args.concepts), args.calibration, model, siglip2.Tokenizer(args.tokenizer))
    counts: dict[str, int] = {}
    for j in records.load("judgment", out):
        key = j["identity"]["entities"][0]["resolution"]
        counts[key] = counts.get(key, 0) + 1
    print(json.dumps({"judgments": str(out), "resolution": counts}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
