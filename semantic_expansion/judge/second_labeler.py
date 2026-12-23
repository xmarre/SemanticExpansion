"""A vision-language model as second labeler, and its agreement with existing visual labels.

For each image and listed concept the model picks one of the four label levels. The answer is read from the next-token
scores of the four option letters, so nothing is sampled. Each question is asked with two option orders and the two
probability distributions are averaged, because such models can prefer a letter.

``questions`` builds the questions from ``docs/visual-labeling.md``, ``run`` answers them, ``compare`` measures agreement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

LEVELS = ("confirmed", "probable", "ambiguous", "absent")
LETTERS = "ABCD"
ORDERS = (LEVELS, LEVELS[::-1])
MEANINGS = {
    "confirmed": "the diagnostic feature is visible in the image",
    "probable": "the overall shape fits this kind best, but the diagnostic feature is not visible",
    "ambiguous": "something in the image fits this kind and at least one lookalike equally well",
    "absent": "nothing in the image fits this kind",
}
PROMPT = """Look at the whole image. Small objects at the edges and in the background count too.
Question: does the image show {noun}?
Diagnostic feature: {feature}.
Lookalikes: {lookalikes}.
Judge only what is visible. Choose one answer.
{options}
Answer with one letter."""
BLANK_ID = "blank"
HEADINGS = {"tropical-plants": "tropical plants", "landforms": "landforms"}


def read_features(markdown: str, heading: str) -> dict[str, tuple[str, str]]:
    """Concept name to (diagnostic feature, lookalikes) from one table of the labeling guide."""
    section = markdown.split(f"## Diagnostic features: {heading}\n", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| ([a-z-]+) \| (.+?) \| (.+?) \|$", section, re.M)
    return {name: (feature, lookalikes) for name, feature, lookalikes in rows}


def build_questions(hierarchy: dict, markdown: str) -> list[dict]:
    features = read_features(markdown, HEADINGS[hierarchy["hierarchy_id"]])
    questions = []
    for concept in hierarchy["concepts"]:
        name = concept["concept_id"].split(".", 1)[1]
        feature, lookalikes = features[name]
        for order in ORDERS:
            options = "\n".join(f"{letter}. {level}: {MEANINGS[level]}" for letter, level in zip(LETTERS, order))
            text = PROMPT.format(noun=concept["prompt_name"], feature=feature, lookalikes=lookalikes, options=options)
            questions.append({"concept_id": concept["concept_id"], "order": list(order), "text": text})
    return questions


VISION_START, VISION_END, IMAGE_PAD = 151652, 151653, 151655
PATCH, MERGE = 16, 2
IMAGE_SIZE = 768  # the size at which the reference labels were made


def load_model(file: Path, device="cuda", dtype=None, text_config=None, vision_config=None):
    """Load the complete vision-language model from one ComfyUI text-encoder file. Fails on any missing tensor."""
    import torch
    from safetensors.torch import load_file
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    from semantic_expansion.backends.krea2 import QWEN3_VL_4B_TEXT, expand_scaled_fp8
    from semantic_expansion.vision_header import VISION, common_name

    dtype = dtype or torch.bfloat16
    state = {common_name(k): v for k, v in expand_scaled_fp8(load_file(file, device=str(device)), dtype).items()}
    state.setdefault("lm_head.weight", state["model.language_model.embed_tokens.weight"])
    config = Qwen3VLConfig(
        text_config=dict(text_config or QWEN3_VL_4B_TEXT),
        vision_config=dict(vision_config or VISION),
        tie_word_embeddings=False,  # the output head is set above
    )
    with torch.device("meta"):
        model = Qwen3VLForConditionalGeneration(config)
    model.load_state_dict(state, strict=True, assign=True)
    # Rotary frequencies are not in the file. They stay in float32.
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if getattr(child, "inv_freq", None) is not None and child.inv_freq.is_meta:
                with torch.device(device):
                    if hasattr(child, "config"):
                        fresh = type(child)(config=child.config)
                    else:
                        fresh = type(child)(child.inv_freq.numel() * 2)
                setattr(parent, name, fresh)
    left = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]
    if left:
        raise RuntimeError(f"tensors without values: {left[:5]}")
    return model.eval().requires_grad_(False)


def image_patches(image) -> np.ndarray:
    """Pixel patches in the order of the Qwen-VL image processor, scaled to [-1, 1]."""
    x = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1
    height, width = x.shape[:2]
    cell = PATCH * MERGE
    if height % cell or width % cell:
        raise ValueError(f"image sides must be multiples of {cell}, got {width}x{height}")
    x = x.transpose(2, 0, 1)
    x = x.reshape(3, height // cell, MERGE, PATCH, width // cell, MERGE, PATCH)
    x = x.transpose(1, 4, 2, 5, 0, 3, 6)  # cell row, cell column, row in cell, column in cell, channel, y, x
    x = np.repeat(x[:, :, :, :, :, None], 2, axis=5)  # one still image fills both frames of a temporal patch
    return x.reshape(-1, 3 * 2 * PATCH * PATCH)


def model_inputs(tokenizer, question: str, height: int, width: int):
    """Token ids, image mask and rotary positions for one question. They are equal for all images of one size."""
    import torch

    rows, columns = height // (PATCH * MERGE), width // (PATCH * MERGE)
    encode = lambda text: tokenizer(text, add_special_tokens=False).input_ids
    before = encode("<|im_start|>user\n") + [VISION_START]
    after = [VISION_END] + encode(f"{question}<|im_end|>\n<|im_start|>assistant\n")
    ids = before + [IMAGE_PAD] * (rows * columns) + after
    start = len(before)
    grid = torch.stack(
        [
            torch.zeros(rows * columns, dtype=torch.long),
            torch.arange(rows).repeat_interleave(columns),
            torch.arange(columns).repeat(rows),
        ]
    )
    tail = torch.arange(len(after)) + start + max(rows, columns)
    positions = torch.cat([torch.arange(start).expand(3, -1), grid + start, tail.expand(3, -1)], dim=1)
    return torch.tensor(ids), positions


def letter_ids(tokenizer) -> list[int]:
    ids = [tokenizer(letter, add_special_tokens=False).input_ids for letter in LETTERS]
    if any(len(i) != 1 for i in ids):
        raise ValueError("an option letter is not a single token")
    return [i[0] for i in ids]


def answer(model, tokenizer, images: list, questions: list[dict], batch_size: int = 8):
    """Yield for each question an array (images, 5): the four letter probabilities and their total before scaling."""
    import torch

    size = images[0].size
    if any(i.size != size for i in images):
        raise ValueError("all images must have the same size")
    device = model.model.language_model.embed_tokens.weight.device
    dtype = model.model.visual.patch_embed.proj.weight.dtype
    width, height = size
    grid = torch.tensor([[1, height // PATCH, width // PATCH]], device=device)
    pixels = [torch.from_numpy(image_patches(i)) for i in images]
    letters = letter_ids(tokenizer)
    for question in questions:
        ids, positions = model_inputs(tokenizer, question["text"], height, width)
        result = np.zeros((len(images), 5))
        with torch.inference_mode():
            for i in range(0, len(images), batch_size):
                part = pixels[i : i + batch_size]
                n = len(part)
                logits = model(
                    input_ids=ids.to(device).expand(n, -1),
                    position_ids=positions.to(device)[:, None].expand(-1, n, -1),
                    pixel_values=torch.cat(part).to(device, dtype),
                    image_grid_thw=grid.expand(n, -1),
                    use_cache=False,
                    logits_to_keep=1,
                ).logits[:, -1]
                p = logits.float().softmax(-1)[:, letters].cpu().numpy().astype(float)
                if not np.isfinite(p).all() or (p.sum(1) == 0).any():
                    raise RuntimeError("the model returned no usable letter probabilities")
                result[i : i + n, 4] = p.sum(1)
                result[i : i + n, :4] = p / p.sum(1, keepdims=True)
        yield result


def to_levels(probabilities: np.ndarray, questions: list[dict]) -> dict[str, np.ndarray]:
    """Average the option orders. Returns per concept an array (images, 4) in the order of ``LEVELS``."""
    grouped = defaultdict(list)
    for p, question in zip(probabilities, questions):
        grouped[question["concept_id"]].append(p[:, [question["order"].index(level) for level in LEVELS]])
    return {concept: np.mean(parts, axis=0) for concept, parts in grouped.items()}


def reference_level(label: dict, concept: str) -> str:
    return next((level for level in LEVELS[:3] if concept in label[level]), "absent")


def kappa(a: np.ndarray, b: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Cohen's kappa for two boolean arrays. NaN when both are constant."""
    w = np.ones(len(a)) if weights is None else weights
    if w.sum() == 0:
        return float("nan")
    pa, pb = np.average(a, weights=w), np.average(b, weights=w)
    chance = pa * pb + (1 - pa) * (1 - pb)
    return float((np.average(a == b, weights=w) - chance) / (1 - chance)) if chance < 1 else float("nan")


def agreement(cells: list[dict], draws: int = 2000, seed: int = 0) -> dict:
    """Agreement on concept presence for one group of images.

    A cell is one image and one concept. ``confirmed`` and ``probable`` count as present, ``absent`` as absent. Cells
    that the reference calls ambiguous are left out here and appear in the level table. An ``ambiguous`` answer counts
    as not present. Intervals resample whole images.
    """
    used = [c for c in cells if c["reference"] != "ambiguous"]
    images = sorted({c["image_id"] for c in cells})
    index = {image: i for i, image in enumerate(images)}
    row = np.array([index[c["image_id"]] for c in used])
    ref = np.array([c["reference"] in LEVELS[:2] for c in used])
    sure = np.array([c["reference"] == "confirmed" for c in used])
    ans = np.array([c["answer"] in LEVELS[:2] for c in used])
    base = np.array([c["baseline"] for c in used])

    def values(w):
        share = lambda mask: float(np.average(ans[mask], weights=w[mask])) if w[mask].sum() else float("nan")
        return [kappa(ref, ans, w), share(sure), share(~ref), kappa(ref, ans, w) - kappa(ref, base, w)]

    point = values(np.ones(len(used)))
    rng = np.random.default_rng(seed)
    boot = np.array([values(np.bincount(rng.integers(len(images), size=len(images)), minlength=len(images))[row].astype(float)) for _ in range(draws)])
    names = ("kappa", "confirmed_found", "false_presence", "kappa_above_baseline")
    out = {"images": len(images), "confirmed_cells": int(sure.sum()), "absent_cells": int((~ref).sum())}
    for i, name in enumerate(names):
        column = boot[:, i][~np.isnan(boot[:, i])]
        interval = [float(v) for v in np.quantile(column, [0.025, 0.975])] if len(column) else [float("nan")] * 2
        out[name] = {"value": point[i], "low": interval[0], "high": interval[1]}
    out["levels"] = {r: {a: sum(c["reference"] == r and c["answer"] == a for c in cells) for a in LEVELS} for r in LEVELS}
    return out


def build_cells(answers: dict[str, dict], references: dict[str, dict], key: dict[str, dict]) -> list[dict]:
    """Join answers, reference labels and strata.

    The baseline ignores the image: it calls a concept present when more than half of the other images of the same
    stratum and hierarchy show it. It measures how far a labeler gets with typical content alone.
    """
    cells = []
    for image, levels in answers.items():
        for concept, p in levels.items():
            level = LEVELS[int(np.argmax(p))]
            cells.append(
                {
                    "image_id": image,
                    "concept_id": concept,
                    "stratum": key[image]["stratum"],
                    "reference": reference_level(references[image], concept),
                    "answer": level,
                    "score": float(p[0] + p[1]),
                }
            )
    groups = defaultdict(list)
    for c in cells:
        groups[c["stratum"], c["concept_id"]].append(c)
    for group in groups.values():
        present = [c["reference"] in LEVELS[:2] for c in group]
        for c, own in zip(group, present):
            others = len(group) - 1
            c["baseline"] = bool(others and (sum(present) - own) / others > 0.5)
    return cells


# Fixed before the first answer of the model. See docs/second-labeler.md.
CRITERIA = {"kappa": 0.6, "kappa_low": 0.4, "confirmed_found": 0.7, "false_presence": 0.03, "blank_present": 0}


def verdict(group: dict) -> dict:
    checks = {
        "kappa": group["kappa"]["value"] >= CRITERIA["kappa"] and group["kappa"]["low"] > CRITERIA["kappa_low"],
        "confirmed_found": group["confirmed_found"]["value"] >= CRITERIA["confirmed_found"],
        "false_presence": group["false_presence"]["value"] <= CRITERIA["false_presence"],
        "above_baseline": group["kappa_above_baseline"]["low"] > 0,
    }
    return {"checks": checks, "passed": all(checks.values())}


def ranking(cells: list[dict]) -> dict[str, float]:
    """Per concept: chance that a confirmed image scores above an absent one. Needs no threshold."""
    out = {}
    for concept in sorted({c["concept_id"] for c in cells}):
        yes = np.array([c["score"] for c in cells if c["concept_id"] == concept and c["reference"] == "confirmed"])
        no = np.array([c["score"] for c in cells if c["concept_id"] == concept and c["reference"] == "absent"])
        if len(yes) >= 3 and len(no) >= 3:
            out[concept] = float(((yes[:, None] > no).mean() + (yes[:, None] >= no).mean()) / 2)
    return out


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def command_questions(args) -> None:
    markdown = args.guide.read_text()
    out = {}
    for hierarchy_id in HEADINGS:
        out[hierarchy_id] = build_questions(json.loads((args.concepts / f"{hierarchy_id}.json").read_text()), markdown)
    args.output.write_text(json.dumps(out, indent=1) + "\n")


def find_images(index: list[dict], roots: list[Path]) -> dict[str, Path]:
    """Find each fixed image below the given folders by the SHA-256 of its PNG or of its JPEG copy."""
    wanted = {i[k]: i["image_id"] for i in index for k in ("png_sha256", "sha256")}
    found = {}
    for root in roots:
        for path in sorted([*root.rglob("*.png"), *root.rglob("*.jpg")]):
            image_id = wanted.get(hashlib.sha256(path.read_bytes()).hexdigest())
            if image_id:
                found.setdefault(image_id, path)
    missing = sorted(i["image_id"] for i in index if i["image_id"] not in found)
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(index)} fixed images were not found: {missing[:5]}")
    return found


def command_run(args) -> None:
    import torch
    from PIL import Image
    from transformers import AutoTokenizer
    from transformers import __version__ as transformers_version

    from semantic_expansion.backends.krea2 import sha256_file

    digest = lambda name: hashlib.sha256((args.set / name).read_bytes()).hexdigest()
    questions = json.loads((args.set / "questions.json").read_text())
    index = read_jsonl(args.set / "images.jsonl")
    paths = find_images(index, args.images)
    args.output.mkdir(parents=True, exist_ok=True)
    progress = lambda text: ((args.output / "progress.txt").write_text(text + "\n"), print(text, flush=True))
    progress("reading the model file")
    record = {
        "model_file": args.model.name,
        "model_sha256": sha256_file(args.model),
        "tokenizer_sha256": {p.name: sha256_file(p) for p in sorted(args.tokenizer.iterdir()) if p.is_file()},
        "questions_sha256": digest("questions.json"),
        "images_sha256": digest("images.jsonl"),
        "image_formats": {i: p.suffix[1:] for i, p in sorted(paths.items())},
        "dtype": "bfloat16",
        "batch_size": args.batch_size,
        "device": torch.cuda.get_device_name(args.device) if str(args.device).startswith("cuda") else str(args.device),
        "torch": torch.__version__,
        "transformers": transformers_version,
    }
    run_file, raw_file = args.output / "run.json", args.output / "raw.jsonl"
    if run_file.exists() and json.loads(run_file.read_text()) != record:
        raise ValueError(f"{args.output} holds a run with other settings; use a new folder")
    run_file.write_text(json.dumps(record, indent=1) + "\n")
    raw = {}
    if raw_file.exists():
        lines = raw_file.read_text().split("\n")
        for line in lines[:-1]:  # an interrupted write leaves an incomplete last line
            entry = json.loads(line)
            raw[entry["hierarchy_id"], entry["question"]] = entry["probabilities"]
        raw_file.write_text("".join(line + "\n" for line in lines[:-1]))

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    model = load_model(args.model, args.device)
    total, new, start = sum(map(len, questions.values())), 0, time.monotonic()
    names = {h: [i["image_id"] for i in index if i["hierarchy_id"] == h] for h in questions}
    with raw_file.open("a") as handle:
        for hierarchy_id, items in questions.items():
            images = []
            for name in names[hierarchy_id]:
                with Image.open(paths[name]) as image:
                    images.append(image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS))
            images.append(Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (128, 128, 128)))
            open_items = [n for n in range(len(items)) if (hierarchy_id, n) not in raw]
            for n, p in zip(open_items, answer(model, tokenizer, images, [items[n] for n in open_items], args.batch_size)):
                raw[hierarchy_id, n] = [[round(float(v), 6) for v in row] for row in p]
                entry = {"hierarchy_id": hierarchy_id, "question": n, "probabilities": raw[hierarchy_id, n]}
                handle.write(json.dumps(entry) + "\n")
                handle.flush()
                new += 1
                left = (time.monotonic() - start) / new * (total - len(raw))
                progress(f"{len(raw)} of {total} questions answered for all images, about {left / 60:.1f} min left")
    with (args.output / "answers.jsonl").open("w") as handle:
        for hierarchy_id, items in questions.items():
            p = np.array([raw[hierarchy_id, n] for n in range(len(items))])
            levels = to_levels(p, items)
            for i, name in enumerate([*names[hierarchy_id], f"{BLANK_ID}-{hierarchy_id}"]):
                entry = {
                    "image_id": name,
                    "hierarchy_id": hierarchy_id,
                    "levels": {concept: [round(float(v), 5) for v in q[i]] for concept, q in levels.items()},
                    "letter_mass_min": round(float(p[:, i, 4].min()), 5),
                }
                handle.write(json.dumps(entry) + "\n")
    progress("done")


def command_compare(args) -> None:
    key = json.loads((args.set / "key.json").read_text())
    records = read_jsonl(args.answers / "answers.jsonl")
    answers = {r["image_id"]: r["levels"] for r in records if not r["image_id"].startswith(BLANK_ID)}
    if set(answers) != set(key):
        raise ValueError("the answers do not cover the fixed image set")
    labels = {}
    references = {}
    for image, source in key.items():
        path = args.root / source["labels"]
        if path not in labels:
            labels[path] = {r["image_id"]: r for r in read_jsonl(path)}
        references[image] = labels[path][source["image_id"]]
    cells = build_cells(answers, references, key)
    blank = sorted(
        concept
        for r in records
        if r["image_id"].startswith(BLANK_ID)
        for concept, p in r["levels"].items()
        if int(np.argmax(p)) < 2
    )
    groups = {"all": cells, **{s: [c for c in cells if c["stratum"] == s] for s in ("named", "generic", "intervention")}}
    for hierarchy_id in HEADINGS:
        groups[f"generic {hierarchy_id}"] = [c for c in groups["generic"] if c["concept_id"].startswith(hierarchy_id)]
    result = {"criteria": CRITERIA, "blank_present": blank, "groups": {}}
    for name, group in groups.items():
        measured = agreement(group)
        result["groups"][name] = {**measured, **verdict(measured)}
    result["passed"] = {s: result["groups"][s]["passed"] and len(blank) <= CRITERIA["blank_present"] for s in ("named", "generic", "intervention")}
    result["ranking"] = ranking(cells)
    result["disagreements"] = [
        {k: c[k] for k in ("image_id", "concept_id", "stratum", "reference", "answer", "score")}
        for c in cells
        if {c["reference"], c["answer"]} in ({"confirmed", "absent"}, {"probable", "absent"})
    ]
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    for name, group in result["groups"].items():
        text = ", ".join(f"{k} {group[k]['value']:.2f} ({group[k]['low']:.2f} to {group[k]['high']:.2f})" for k in ("kappa", "confirmed_found", "false_presence"))
        print(f"{name}: {text}; passed: {group['passed']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("questions", help="build the questions from the labeling guide")
    p.add_argument("output", type=Path)
    p.add_argument("--guide", type=Path, default=Path("docs/visual-labeling.md"))
    p.add_argument("--concepts", type=Path, default=Path("concepts"))
    p.set_defaults(run=command_questions)
    p = sub.add_parser("run", help="answer all questions")
    p.add_argument("set", type=Path)
    p.add_argument("--images", type=Path, nargs="+", required=True, help="run folders that hold the images")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.set_defaults(run=command_run)
    p = sub.add_parser("compare", help="measure agreement with the existing labels")
    p.add_argument("set", type=Path)
    p.add_argument("answers", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path("."))
    p.set_defaults(run=command_compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
