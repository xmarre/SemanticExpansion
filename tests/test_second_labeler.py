import json
from pathlib import Path

import numpy as np
import pytest

from semantic_expansion.judge import second_labeler as s

ROOT = Path(__file__).resolve().parents[1]
GUIDE = (ROOT / "docs/visual-labeling.md").read_text()
SET = ROOT / "calibration/second-labeler"


@pytest.mark.parametrize("hierarchy_id", s.HEADINGS)
def test_questions_match_guide(hierarchy_id):
    hierarchy = json.loads((ROOT / f"concepts/{hierarchy_id}.json").read_text())
    questions = s.build_questions(hierarchy, GUIDE)
    assert len(questions) == 2 * len(hierarchy["concepts"])
    assert questions == json.loads((SET / "questions.json").read_text())[hierarchy_id]


def test_fixed_set_hides_sources():
    index = s.read_jsonl(SET / "images.jsonl")
    key = json.loads((SET / "key.json").read_text())
    assert {i["image_id"] for i in index} == set(key) and len(key) == 60
    assert all(set(i) == {"image_id", "file", "sha256", "png_sha256", "hierarchy_id"} for i in index)
    for source in key.values():
        labels = {r["image_id"]: r for r in s.read_jsonl(ROOT / source["labels"])}
        assert source["image_id"] in labels


def test_option_orders_are_mapped_back():
    questions = [{"concept_id": "x", "order": list(order)} for order in s.ORDERS]
    raw = np.zeros((2, 1, 5))
    raw[0, 0, 0] = 1  # A is "confirmed" in the first order
    raw[1, 0, 3] = 1  # D is "confirmed" in the reversed order
    assert s.to_levels(raw, questions)["x"].tolist() == [[1, 0, 0, 0]]
    raw[1, 0] = raw[0, 0]  # always answering A gives no preference
    assert s.to_levels(raw, questions)["x"].tolist() == [[0.5, 0, 0, 0.5]]


def make_cells(answer):
    levels = [("confirmed" if (i + c) % 3 == 0 else "absent", f"i{i}", f"c{c}") for i in range(12) for c in range(6)]
    return [
        {"image_id": i, "concept_id": c, "stratum": "generic", "reference": r, "answer": answer(r, c), "baseline": False, "score": float(r == "confirmed")}
        for r, i, c in levels
    ]


def test_agreement_extremes():
    good = s.agreement(make_cells(lambda r, c: r), draws=200)
    assert good["kappa"]["value"] == pytest.approx(1) and s.verdict(good)["passed"]
    always = s.agreement(make_cells(lambda r, c: "confirmed"), draws=200)
    assert always["kappa"]["value"] == pytest.approx(0) and always["false_presence"]["value"] == 1
    assert not s.verdict(always)["passed"]
    silent = s.agreement(make_cells(lambda r, c: "absent"), draws=200)
    assert silent["confirmed_found"]["value"] == 0 and not s.verdict(silent)["passed"]


def test_ambiguous_reference_is_left_out():
    cells = make_cells(lambda r, c: r)
    cells[0]["reference"] = "ambiguous"
    out = s.agreement(cells, draws=50)
    assert out["confirmed_cells"] + out["absent_cells"] == len(cells) - 1
    assert out["levels"]["ambiguous"]["confirmed"] == 1


def test_model_matches_reference_code(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("semantic_expansion.vision_header")
    from PIL import Image
    from safetensors.torch import save_file

    text = {
        "vocab_size": 151936, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 3, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "rope_theta": 5_000_000,
        "rope_scaling": {"rope_type": "default", "mrope_interleaved": True, "mrope_section": [4, 2, 2]},
    }  # fmt: skip
    vision = {
        "depth": 3, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4, "out_hidden_size": 32,
        "num_position_embeddings": 64, "deepstack_visual_indexes": [0, 1, 2],
    }  # fmt: skip
    config = transformers.Qwen3VLConfig(text_config=text, vision_config=vision, tie_word_embeddings=False)
    torch.manual_seed(0)
    model = transformers.Qwen3VLForConditionalGeneration(config).eval()
    model.lm_head.weight = torch.nn.Parameter(model.model.language_model.embed_tokens.weight.detach().clone())
    state = {
        k.replace("model.language_model.", "model."): v.contiguous().clone()
        for k, v in model.state_dict().items()
        if k != "lm_head.weight"
    }
    file = tmp_path / "encoder.safetensors"
    save_file(state, file)
    save_file({k: v for k, v in state.items() if "merger" not in k}, tmp_path / "cut.safetensors")
    with pytest.raises(RuntimeError, match="Missing key"):
        s.load_model(tmp_path / "cut.safetensors", "cpu", torch.float32, text, vision)
    loaded = s.load_model(file, "cpu", torch.float32, text, vision)

    class Tokenizer:
        def __call__(self, value, add_special_tokens=False):
            return type("Encoding", (), {"input_ids": [ord(c) for c in value]})

    rng = np.random.default_rng(0)
    images = [Image.fromarray(rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)) for _ in range(3)]
    questions = [{"concept_id": "x", "order": list(s.LEVELS), "text": "is it?"}]
    got = list(s.answer(loaded, Tokenizer(), images, questions, batch_size=2))

    ids, positions = s.model_inputs(Tokenizer(), "is it?", 64, 96)
    grid = torch.tensor([[1, 4, 6]])
    mask = (ids == s.IMAGE_PAD).int()[None]
    if "mm_token_type_ids" in model.model.get_rope_index.__code__.co_varnames:
        expected, _ = model.model.get_rope_index(ids[None], mm_token_type_ids=mask, image_grid_thw=grid)
    else:
        expected, _ = model.model.get_rope_index(ids[None], image_grid_thw=grid)
    assert torch.equal(expected[:, 0], positions)
    for i, image in enumerate(images):
        with torch.no_grad():
            logits = model(
                input_ids=ids[None], position_ids=expected, pixel_values=torch.from_numpy(s.image_patches(image)), image_grid_thw=grid
            ).logits[0, -1]
        p = logits.softmax(-1)[[ord(c) for c in s.LETTERS]].double()
        np.testing.assert_allclose(got[0][i, :4], (p / p.sum()).numpy(), rtol=1e-4)


def test_patches_match_reference_processor():
    pytest.importorskip("transformers")
    pytest.importorskip("torchvision")
    from PIL import Image
    from transformers import Qwen2VLImageProcessor

    image = Image.fromarray(np.random.default_rng(1).integers(0, 256, (64, 96, 3), dtype=np.uint8))
    processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3, do_resize=False)
    expected = np.asarray(processor(images=[image], return_tensors="np")["pixel_values"])
    np.testing.assert_allclose(s.image_patches(image), expected, atol=1e-5)


def test_run_resumes_and_compare_reads_it(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("semantic_expansion.vision_header")
    from PIL import Image

    fixed, runs = tmp_path / "set", tmp_path / "runs/a/images"
    fixed.mkdir()
    runs.mkdir(parents=True)
    index = []
    for n in range(2):
        file = runs / f"{n}.png"
        Image.new("RGB", (64, 64), (n, 0, 0)).save(file)
        index.append({"image_id": f"q{n}", "png_sha256": s.hashlib.sha256(file.read_bytes()).hexdigest(), "sha256": "", "hierarchy_id": "landforms"})
    (fixed / "images.jsonl").write_text("".join(json.dumps(i) + "\n" for i in index))
    questions = [{"concept_id": "landforms.fjord", "order": list(order), "text": ""} for order in s.ORDERS]
    (fixed / "questions.json").write_text(json.dumps({"landforms": questions}))
    model = tmp_path / "model.safetensors"
    model.write_bytes(b"x")
    (tmp_path / "tokenizer").mkdir()
    asked = []

    def fake(model, tokenizer, images, questions, batch_size, stop=False):
        for question in questions:
            asked.append(question["order"][0])
            row = [0.7, 0.1, 0.1, 0.1, 0.9]
            yield np.array([row] * len(images))
            if stop:
                raise KeyboardInterrupt

    monkeypatch.setattr(s, "load_model", lambda *a: None)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    args = type("Args", (), {"set": fixed, "images": [tmp_path / "runs"], "output": tmp_path / "out", "model": model,
                             "tokenizer": tmp_path / "tokenizer", "device": "cpu", "batch_size": 2})  # fmt: skip
    monkeypatch.setattr(s, "answer", lambda *a: fake(*a, stop=True))
    with pytest.raises(KeyboardInterrupt):
        s.command_run(args)
    with (args.output / "raw.jsonl").open("a") as handle:
        handle.write('{"hierarchy_id": "landf')
    monkeypatch.setattr(s, "answer", fake)
    s.command_run(args)
    assert asked == ["confirmed", "absent"]
    records = s.read_jsonl(args.output / "answers.jsonl")
    assert [r["image_id"] for r in records] == ["q0", "q1", "blank-landforms"]
    assert records[0]["levels"]["landforms.fjord"] == pytest.approx([0.4, 0.1, 0.1, 0.4])
    args.batch_size = 1
    with pytest.raises(ValueError, match="other settings"):
        s.command_run(args)


def test_compare_on_perfect_answers(tmp_path):
    index = s.read_jsonl(SET / "images.jsonl")
    key = json.loads((SET / "key.json").read_text())
    concepts = {h: [q["concept_id"] for q in qs[::2]] for h, qs in json.loads((SET / "questions.json").read_text()).items()}
    lines = []
    for item in index:
        source = key[item["image_id"]]
        label = {r["image_id"]: r for r in s.read_jsonl(ROOT / source["labels"])}[source["image_id"]]
        levels = {c: [float(s.reference_level(label, c) == level) for level in s.LEVELS] for c in concepts[item["hierarchy_id"]]}
        lines.append({"image_id": item["image_id"], "levels": levels})
    (tmp_path / "answers.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    args = type("Args", (), {"set": SET, "answers": tmp_path, "output": tmp_path / "out.json", "root": ROOT})
    s.command_compare(args)
    result = json.loads(args.output.read_text())
    assert all(result["passed"].values()) and not result["disagreements"]
