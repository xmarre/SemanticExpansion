import json
import struct

import pytest

from semantic_expansion import vision_header

pytest.importorskip("transformers")


def test_header_check_finds_missing_and_misshaped_parts(tmp_path):
    expected = vision_header.expected_shapes()
    header = {k: {"dtype": "BF16", "shape": list(s), "data_offsets": [0, 0]} for k, s in expected.items()}
    del header["lm_head.weight"]
    # ComfyUI files omit the "language_model" level and add scale entries.
    header = {k.replace("model.language_model.", "model."): v for k, v in header.items()}
    header["model.layers.0.mlp.up_proj.weight_scale"] = {"dtype": "F32", "shape": [], "data_offsets": [0, 0]}
    file = tmp_path / "w.safetensors"
    raw = json.dumps(header).encode()
    file.write_bytes(struct.pack("<Q", len(raw)) + raw)
    result = vision_header.compare(vision_header.read_header(file), expected)
    assert result["complete"] and result["parts"]["output head"]["tied_to_embeddings"] and not result["unexpected"]
    assert result["quantization_entries"] == {"weight_scale": 1}

    del header["model.visual.merger.norm.bias"]
    header["model.visual.pos_embed.weight"]["shape"] = [1, 1024]
    result = vision_header.compare(header, expected)
    assert result["broken_parts"] == ["vision tower", "vision merger"]
    assert result["parts"]["vision merger"]["missing_parameters"] == 1024
