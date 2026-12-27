"""Fit the decision rule on development photos and measure judge error on the others.

The reference manifest is JSON Lines with ``photo_id``, ``concept_id``, ``url``, ``license``
``role`` and ``clear``. ``role`` is ``fit`` or ``error``. Only development hierarchies may have
``fit`` photos. ``clear`` records a review of the photo without sight of the judge's scores: true
if the listed cues of the concept are visible, false if not, null if nobody reviewed the photo.
Photos with ``clear: false`` do not enter the confusion matrix. Their error is reported separately.

The photos are not part of the repository: ``fetch`` downloads them.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from semantic_expansion import metrics, records
from semantic_expansion.judge import decision

JUDGE_ID = "siglip2-so400m14-384"
JUDGE_VERSION = "1"
MAX_FALSE_NAMING = 0.10
PHOTO_SIZE = 768


def load_hierarchies(directory: str | Path) -> dict[str, dict]:
    found = [r for f in sorted(Path(directory).glob("*.json")) for r in records.load("concept_hierarchy", f)]
    records.check_concepts(found)
    return {h["hierarchy_id"]: h for h in found}


def load_manifest(path: str | Path, hierarchies: dict[str, dict]) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text("utf-8").splitlines() if line.strip()]
    for row in rows:
        split = hierarchies[row["concept_id"].split(".")[0]]["split"]
        if row["role"] not in ("fit", "error") or (row["role"] == "fit" and split != "development"):
            raise records.RecordError(f"{row['photo_id']}: role {row['role']} is not allowed in split {split}")
    if len({r["photo_id"] for r in rows}) != len(rows):
        raise records.RecordError("photo_id values repeat")
    return rows


def photo_path(directory: Path, row: dict) -> Path:
    return directory / f"{row['photo_id']}.jpg"


def fetch(rows: list[dict], directory: Path) -> list[str]:
    """Download missing photos, scaled to at most 768 px. Returns the ids that failed."""
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)

    def one(row):
        path = photo_path(directory, row)
        if path.exists():
            return None
        try:
            with urllib.request.urlopen(row["url"], timeout=60) as response:
                image = Image.open(io.BytesIO(response.read())).convert("RGB")
        except OSError:
            return row["photo_id"]
        image.thumbnail((PHOTO_SIZE, PHOTO_SIZE))
        temporary = path.with_suffix(".part")
        image.save(temporary, "JPEG", quality=92)
        temporary.replace(path)
        return None

    with ThreadPoolExecutor(16) as pool:
        return [x for x in pool.map(one, rows) if x]


def embed_photos(rows, directory: Path, cache: Path, model) -> dict[str, np.ndarray]:
    """Image embeddings by photo id. The cache is written every 256 photos, so a run can resume."""
    from PIL import Image

    from semantic_expansion.judge import siglip2

    known = {}
    if cache.exists():
        with np.load(cache) as z:
            known = dict(zip(z["photo_id"].tolist(), z["embedding"]))
    todo = [r for r in rows if r["photo_id"] not in known]
    for i in range(0, len(todo), 256):
        chunk = todo[i : i + 256]
        vectors = siglip2.embed_images(model, (Image.open(photo_path(directory, r)) for r in chunk)).numpy()
        known.update((r["photo_id"], v) for r, v in zip(chunk, vectors))
        temporary = cache.with_suffix(".part.npz")
        np.savez(temporary, photo_id=np.array(list(known)), embedding=np.stack(list(known.values())))
        temporary.replace(cache)
    return known


def hierarchy_scores(hierarchy: dict, rows: list[dict], images: dict, model, tokenizer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concept logits, true concept index and use of each photo: 'fit', 'error' or 'unclear'."""
    import torch

    from semantic_expansion.judge import siglip2

    order = {c["concept_id"]: i for i, c in enumerate(hierarchy["concepts"])}
    mine = [r for r in rows if r["concept_id"] in order]
    texts, owner = decision.concept_texts(hierarchy)
    text = siglip2.embed_texts(model, tokenizer, texts)
    raw = model.logits(torch.from_numpy(np.stack([images[r["photo_id"]] for r in mine])), text).numpy()
    truth = np.array([order[r["concept_id"]] for r in mine])
    return decision.concept_logits(raw, owner), truth, np.array(["unclear" if r["clear"] is False else r["role"] for r in mine])


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    centre = (k + z * z / 2) / (n + z * z)
    half = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return [round(float(centre - half), 4), round(float(centre + half), 4)]


def named_rates(logits: np.ndarray, truth: np.ndarray, rule: decision.Rule) -> dict | None:
    if not len(truth):
        return None
    verdict = decision.named(logits, rule)
    right, wrong = int((verdict == truth).sum()), int(((verdict != truth) & (verdict >= 0)).sum())
    return {"n": len(truth), "named_correctly": round(right / len(truth), 4), "named_wrongly": round(wrong / len(truth), 4)}


def ambiguous_rates(logits: np.ndarray, truth: np.ndarray, rule: decision.Rule) -> dict:
    """How often the judge reports a choice of concepts, and how often the true one is among them."""
    p = decision.probabilities(logits, rule.temperature)
    unnamed = (decision.named(logits, rule) < 0) & (logits.max(1) >= rule.min_logit)
    sets = [(decision.candidates(p[i], rule), truth[i]) for i in np.flatnonzero(unnamed)]
    sets = [(c, y) for c, y in sets if c]
    hit = sum(y in c for c, y in sets)
    return {"rate": round(len(sets) / len(truth), 4), "contains_true_concept": round(hit / len(sets), 4) if sets else None}


def calibrate(hierarchies: dict, scores: dict, manifest: Path, version: str = JUDGE_VERSION) -> tuple[decision.Rule, list[dict]]:
    fit = [(z[u == "fit"], y[u == "fit"]) for z, y, u in scores.values() if (u == "fit").any()]
    rule = decision.fit_rule(fit, MAX_FALSE_NAMING)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    out = []
    for hid, (logits, truth, use) in scores.items():
        unclear = named_rates(logits[use == "unclear"], truth[use == "unclear"], rule)
        logits, truth = logits[use == "error"], truth[use == "error"]
        concepts = hierarchies[hid]["concepts"]
        groups = [c["group"] for c in concepts]
        verdict = decision.named(logits, rule)
        hidden = decision.leave_one_out(logits, truth, rule)
        calibrated = sorted(set(truth.tolist()))
        counts = decision.confusion(verdict, truth, calibrated)
        # The 'other' row holds leave-one-out verdicts: images whose true concept is not on the list.
        counts[-1] = decision.confusion(hidden, np.full(len(truth), -1), calibrated)[-1]
        n, right, wrong = len(truth), int((verdict == truth).sum()), int(((verdict != truth) & (verdict >= 0)).sum())
        false = int((hidden >= 0).sum())
        top = logits.argmax(1)
        out.append(records.validate("calibration", {
            "schema_version": "1.0", "judge_id": JUDGE_ID, "judge_version": version, "hierarchy_id": hid,
            "image_domain": "real_photo", "reference_set": {"path": manifest.name, "sha256": digest},
            "labels": [concepts[i]["concept_id"] for i in calibrated] + [decision.OTHER],
            "counts": counts.tolist(), "n_images": n, "decision_rule": rule.to_dict(),
            "extra": {
                "split": hierarchies[hid]["split"],
                "named_correctly": {"rate": round(right / n, 4), "interval": wilson(right, n)},
                "named_wrongly": {"rate": round(wrong / n, 4), "interval": wilson(wrong, n)},
                "not_named": round(1 - (right + wrong) / n, 4),
                "ambiguous": ambiguous_rates(logits, truth, rule),
                "precision_when_named": round(right / max(right + wrong, 1), 4),
                "unlisted_named_as_listed": {"rate": round(false / n, 4), "interval": wilson(false, n)},
                "forced_choice_accuracy": round(float((top == truth).mean()), 4),
                "forced_choice_group_accuracy": round(float(np.mean([groups[a] == groups[b] for a, b in zip(top, truth)])), 4),
                "rarely_named": [concepts[i]["concept_id"] for i in calibrated if (verdict[truth == i] == i).mean() < metrics.MIN_SENSITIVITY],
                "unclear_photos": unclear,
                "other_row": "leave-one-out: the true concept is removed from the list",
                "without_reference_photos": [c["concept_id"] for i, c in enumerate(concepts) if i not in calibrated],
            }}))
    return rule, out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--concepts", type=Path, default=Path("concepts"))
    parser.add_argument("--manifest", type=Path, default=Path("calibration/reference_photos.jsonl"))
    parser.add_argument("--photos", type=Path, default=Path("data/reference_photos"))
    parser.add_argument("--checkpoint", type=Path, default=Path("data/siglip2_so400m14_384.npz"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/gemma_tokenizer.model"))
    parser.add_argument("--cache", type=Path, default=Path("data/reference_embeddings.npz"))
    parser.add_argument("--out", type=Path, default=Path(f"calibration/{JUDGE_ID}"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    import torch

    from semantic_expansion.judge import siglip2

    hierarchies = load_hierarchies(args.concepts)
    rows = load_manifest(args.manifest, hierarchies)
    failed = fetch(rows, args.photos)
    if failed:
        print(f"{len(failed)} photos could not be downloaded, e.g. {failed[0]}", file=sys.stderr)
        return 1
    model = siglip2.load_model(args.checkpoint, args.device, torch.bfloat16)
    tokenizer = siglip2.Tokenizer(args.tokenizer)
    images = embed_photos(rows, args.photos, args.cache, model)
    scores = {hid: hierarchy_scores(h, rows, images, model, tokenizer) for hid, h in hierarchies.items()}
    rule, results = calibrate(hierarchies, scores, args.manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    for record in results:
        text = json.dumps(record, indent=1)
        (args.out / f"{record['hierarchy_id']}.json").write_text(text + "\n", "utf-8")
        e = record["extra"]
        print(f"{record['hierarchy_id']:16} n={record['n_images']:4} right={e['named_correctly']['rate']:.2f} "
              f"wrong={e['named_wrongly']['rate']:.2f} unlisted_named={e['unlisted_named_as_listed']['rate']:.2f} "
              f"forced={e['forced_choice_accuracy']:.2f}")
    print(rule)
    return 0


if __name__ == "__main__":
    sys.exit(main())
