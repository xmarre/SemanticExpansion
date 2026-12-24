"""Check whether one Qwen3-VL-4B weight file and a tokenizer folder are enough to read images.

The check reads the header of the weight file and no tensor data. It compares names and shapes with the published
Qwen/Qwen3-VL-4B-Instruct layout, and builds the image preprocessing from the published values. It downloads nothing.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import struct
from collections import Counter
from pathlib import Path

from semantic_expansion.backends.krea2 import QUANTIZATION_MARKERS, QWEN3_VL_4B_TEXT

# From config.json and preprocessor_config.json of Qwen/Qwen3-VL-4B-Instruct.
VISION = {
    "depth": 24,
    "hidden_size": 1024,
    "intermediate_size": 4096,
    "num_heads": 16,
    "out_hidden_size": 2560,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "num_position_embeddings": 2304,
    "deepstack_visual_indexes": [5, 11, 17],
    "hidden_act": "gelu_pytorch_tanh",
}
SPECIAL_TOKENS = {"<|vision_start|>": 151652, "<|vision_end|>": 151653, "<|image_pad|>": 151655}
IMAGE_PROCESSOR = {"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                   "image_mean": [0.5] * 3, "image_std": [0.5] * 3}  # fmt: skip
HEAD = "lm_head.weight"


def read_header(file: Path) -> dict[str, dict]:
    """Return the safetensors header without reading tensor data."""
    with file.open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        if size > 100_000_000:
            raise ValueError(f"{file.name} has no valid safetensors header")
        header = json.loads(handle.read(size))
    header.pop("__metadata__", None)
    return header


def expected_shapes() -> dict[str, tuple[int, ...]]:
    import torch
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    config = Qwen3VLConfig(text_config=dict(QWEN3_VL_4B_TEXT), vision_config=dict(VISION), tie_word_embeddings=True)
    with torch.device("meta"):
        model = Qwen3VLForConditionalGeneration(config)
    return {key: tuple(value.shape) for key, value in model.state_dict().items()}


def common_name(key: str) -> str:
    """Map the checkpoint spellings of one tensor to the name in transformers."""
    if key.startswith("lm_head."):
        return key
    key = key.removeprefix("model.")
    return f"model.{key}" if key.startswith(("visual.", "language_model.")) else f"model.language_model.{key}"


def part(key: str) -> str:
    if key == HEAD:
        return "output head"
    if ".visual.deepstack_merger_list." in key:
        return "vision deepstack mergers"
    if ".visual.merger." in key:
        return "vision merger"
    return "vision tower" if ".visual." in key else "language model"


def compare(header: dict[str, dict], expected: dict[str, tuple[int, ...]]) -> dict:
    weights = {common_name(k): v for k, v in header.items() if not k.endswith(QUANTIZATION_MARKERS)}
    result = {}
    for name in dict.fromkeys(map(part, expected)):
        want = {k: shape for k, shape in expected.items() if part(k) == name}
        have = {k: v for k, v in weights.items() if k in want}
        missing = sorted(set(want) - set(have))
        result[name] = {
            "expected": len(want),
            "present": len(have),
            "missing": missing,
            "missing_parameters": sum(math.prod(want[k]) for k in missing),
            "wrong_shape": {k: v["shape"] for k, v in have.items() if tuple(v["shape"]) != want[k]},
            "dtypes": dict(Counter(v["dtype"] for v in have.values())),
        }
    head = result["output head"]
    head["tied_to_embeddings"] = bool(head["missing"])  # The published config ties them, so a missing head is normal.
    broken = [n for n, r in result.items() if r["wrong_shape"] or (r["missing"] and n != "output head")]
    unexpected = sorted(set(weights) - set(expected))
    markers = Counter(k.rsplit(".", 1)[-1] for k in header if k.endswith(QUANTIZATION_MARKERS))
    return {"complete": not broken, "broken_parts": broken, "parts": result, "unexpected": unexpected,
            "quantization_entries": dict(markers)}  # fmt: skip


def check_tokenizer(folder: Path) -> dict:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    ids = {token: tokenizer.convert_tokens_to_ids(token) for token in SPECIAL_TOKENS}
    return {
        "files": sorted(p.name for p in folder.iterdir()),
        "special_tokens_match": ids == SPECIAL_TOKENS,
        "special_tokens": ids,
        "has_chat_template": bool(tokenizer.chat_template),
    }


def check_image_processor() -> dict:
    import numpy as np
    from PIL import Image
    from transformers import Qwen2VLImageProcessor

    processor = Qwen2VLImageProcessor(**IMAGE_PROCESSOR)
    batch = processor(images=[Image.fromarray(np.zeros((768, 768, 3), np.uint8))], return_tensors="pt")
    return {"class": type(processor).__name__, "patches": list(batch["pixel_values"].shape),
            "grid": batch["image_grid_thw"].tolist()}  # fmt: skip


def attempt(function, *args) -> dict:
    try:
        return {"ok": True, **function(*args)}
    except Exception as error:  # The report must name what does not work.
        return {"ok": False, "error": f"{type(error).__name__}: {error}"[:500]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args(argv)
    versions = {}
    for package in ("torch", "torchvision", "transformers", "tokenizers", "safetensors", "accelerate", "pillow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    report = {
        "file": args.weights.name,
        "weights": compare(read_header(args.weights), expected_shapes()),
        "packages": versions,
        "tokenizer": attempt(check_tokenizer, args.tokenizer),
        "image_processor": attempt(check_image_processor),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
