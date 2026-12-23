import pytest
from PIL import Image

from semantic_expansion import baseline, generate, records
from tests.test_records import hierarchy, make_run


def plants():
    h = hierarchy(names=("fern", "palm", "banana plant", "orchid"))
    h["generic_paraphrases"] = ["jungle plants"]
    h["concepts"][0]["aliases"] = ["tree fern"]
    return h


def test_named_concepts_uses_aliases_plurals_and_word_boundaries():
    h = plants()
    assert baseline.named_concepts("Tree ferns beside banana plants", h) == ["plants.fern", "plants.banana plant"]
    assert baseline.named_concepts("a palmistry sign", h) == []


def test_prompts_cover_all_conditions():
    h = hierarchy(names=("fern", "palm", "banana", "orchid"))
    profile = baseline.Profile(4, 2, 3, 1, 2, max_concepts=2)
    rows = [{"seed": s, "text": f"lush fern {s}", "source": "x"} for s in range(2)]
    prompts = baseline.build_prompts([h], profile, {"plants": rows})
    by = {p["prompt_id"]: p for p in prompts}
    assert by["plants.generic"]["seeds"] == [0, 1, 2, 3] and by["plants.generic"]["named_concepts"] == []
    assert by["plants.explicit.fern"]["concept_id"] == "plants.fern"
    assert by["plants.incategory.fern"]["text"] == "plants, fern"
    assert len(by["plants.oracle.0"]["named_concepts"]) == 3
    assert by["plants.expander.1"]["named_concepts"] == ["plants.fern"]
    assert sum(p["condition"] == "explicit" for p in prompts) == 4
    assert prompts == baseline.build_prompts([h], profile, {"plants": rows})
    with pytest.raises(records.RecordError, match="no frozen expansion"):
        baseline.build_prompts([h], profile, {"plants": rows[:1]})


def test_generic_prompt_must_not_name_a_concept():
    h = hierarchy(names=("fern", "palm", "banana", "orchid"))
    h["generic_paraphrases"] = ["palms and other plants"]
    with pytest.raises(records.RecordError, match="name listed concepts"):
        baseline.build_prompts([h], baseline.PROFILES["pilot"], {})


def test_only_documented_arms_are_native():
    assert [n for n, a in baseline.ARMS.items() if a.native] == ["raw-native", "turbo-native"]


def test_run_resumes_and_keeps_model_failures(tmp_path):
    manifest, prompt, _ = make_run(tmp_path / "template", seeds=(1, 2, 3))
    calls = []

    def sampler(texts, seeds, stop=False):
        calls.append(list(seeds))
        if stop and 3 in seeds:
            raise RuntimeError("out of memory")
        return [None if s == 2 else Image.new("RGB", (8, 8), (s, 0, 0)) for s in seeds]

    run = tmp_path / "run"
    with pytest.raises(RuntimeError, match="out of memory"):
        generate.run(run, manifest, [prompt], lambda t, s: sampler(t, s, stop=True), 2)
    assert generate.run(run, {**manifest, "created_at": "2026-02-02T00:00:00Z"}, [prompt], sampler, 2) == 1
    assert calls == [[1, 2], [3], [3]]
    status = {i["seed"]: i["status"] for i in records.load("image", run / "images.jsonl")}
    assert status == {1: "ok", 2: "failed", 3: "ok"}
    with pytest.raises(records.RecordError, match="different run"):
        generate.run(run, {**manifest, "code_commit": "b" * 40}, [prompt], sampler, 2)
    generate.contact_sheet(run, run / "sheets")
    assert len(list((run / "sheets").iterdir())) == 1
