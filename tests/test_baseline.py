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
    assert by["plants.namefirst.fern"]["text"] == "fern, plants"
    assert len(by["plants.oracle.0"]["named_concepts"]) == 3
    assert by["plants.expander.1"]["named_concepts"] == ["plants.fern"]
    assert sum(p["condition"] == "explicit" for p in prompts) == 6
    assert prompts == baseline.build_prompts([h], profile, {"plants": rows})
    with pytest.raises(records.RecordError, match="no frozen expansion"):
        baseline.build_prompts([h], profile, {"plants": rows[:1]})


def test_gap_check_uses_new_seeds_and_leaves_out_withheld_concepts():
    h = hierarchy(names=("fern", "palm", "banana", "orchid"))
    h["concepts"][1]["withheld"] = True
    prompts = baseline.build_prompts([h], baseline.PROFILES["gap-check"], {})
    by = {p["prompt_id"]: p["seeds"] for p in prompts}
    assert by.pop("plants.generic") == list(range(16, 40))
    assert by == {f"plants.incategory.{n}": [16, 17] for n in ("fern", "banana", "orchid")}
    used = {s for p in baseline.build_prompts([h], baseline.PROFILES["pilot"], {}) for s in p["seeds"]}
    assert not used & set(range(16, 40))


def test_designs_give_each_hierarchy_its_own_profile(capsys):
    import json

    argv = ["plan", "--label", "replication", "--designs", "landforms=gap-check", "tropical-plants=gap-wording"]
    assert baseline.main(argv) == 0
    counts = {"generic/bare": 24, "explicit/in-category": 32, "generic_paraphrase/bare": 24}
    assert json.loads(capsys.readouterr().out)["by_condition"] == counts
    for wrong in (argv[:1] + argv[3:], argv[:-1] + ["birds=gap-check"], argv[:-1] + ["landforms=pilot"]):
        with pytest.raises(SystemExit):
            baseline.main(wrong)


def test_setting_phrases_extend_the_generic_prompt():
    h = hierarchy(names=("fern", "palm", "banana", "orchid"))
    profile = baseline.PROFILES["scene-settings"]
    prompts = baseline.build_prompts([h], profile, {})
    assert {p["context_id"]: p["seeds"] for p in prompts} == {c: list(range(16, 24)) for c, _ in profile.phrases}
    assert all(p["condition"] == "generic" and p["text"].startswith(h["generic_prompt"] + " ") for p in prompts)
    h["concepts"][0]["prompt_name"] = "greenhouse"
    with pytest.raises(records.RecordError, match="names listed concepts"):
        baseline.build_prompts([h], profile, {})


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
    text = (run / "progress.txt").read_text()
    assert "stopped by RuntimeError" in text and "images: 2 of 3 (66%), saved 2 at a time" in text
    assert generate.run(run, {**manifest, "created_at": "2026-02-02T00:00:00Z"}, [prompt], sampler, 2) == 1
    assert calls == [[1, 2], [3], [3]]
    assert "finished\nimages: 3 of 3 (100%)" in (run / "progress.txt").read_text()
    summary = generate.collect(run, tmp_path / "results")
    assert summary["by_condition"] == {"generic/bare": {"ok": 2, "failed": 1}}
    collected = {f.name for f in (tmp_path / "results" / "e" / "run").iterdir()}
    assert collected == {"manifest.json", "prompts.jsonl", "images.jsonl", "run_summary.json"}
    status = {i["seed"]: i["status"] for i in records.load("image", run / "images.jsonl")}
    assert status == {1: "ok", 2: "failed", 3: "ok"}
    with pytest.raises(records.RecordError, match="different run"):
        generate.run(run, {**manifest, "code_commit": "b" * 40}, [prompt], sampler, 2)
    generate.contact_sheet(run, run / "sheets")
    assert len(list((run / "sheets").iterdir())) == 1


def test_resume_regenerates_a_partially_written_record(tmp_path):
    manifest, prompt, _ = make_run(tmp_path / "template", seeds=(1, 2))

    def sampler(texts, seeds):
        return [Image.new("RGB", (8, 8)) for _ in seeds]

    run = tmp_path / "run"
    generate.run(run, manifest, [prompt], sampler, 1)
    file = run / "images.jsonl"
    file.write_bytes(file.read_bytes()[:-20])
    assert generate.run(run, manifest, [prompt], sampler, 1) == 1


def test_all_arms_run_in_one_command(tmp_path, monkeypatch):
    import json

    import torch

    concepts = tmp_path / "concepts"
    concepts.mkdir()
    (concepts / "plants.json").write_text(json.dumps(hierarchy()))
    template = make_run(tmp_path / "template")[0]

    class FakeSampler:
        def __init__(self, arm, weights, text_encoder, tokenizer, vae, allow_download):
            assert not allow_download
            self.arm = arm

        def __call__(self, texts, seeds):
            return [Image.new("RGB", (8, 8)) for _ in seeds]

        def manifest(self, run_id, seeds, root):
            return {**template, "run_id": run_id, "seeds": list(seeds)}

    monkeypatch.setattr(baseline, "Krea2Sampler", FakeSampler)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    argv = ["run", "--arms", "turbo-native", "raw-native", "--raw", "r", "--turbo", "t", "--text-encoder", "e", "--vae", "v"]
    argv += [f"--{n}={tmp_path / n}" for n in ("concepts", "expansions", "runs", "results")]
    assert baseline.main(argv) == 0
    assert len(list((tmp_path / "results").glob("*/*/run_summary.json"))) == 2
    with pytest.raises(SystemExit):
        baseline.main(["run", "--arms", "raw-then-turbo", "--turbo", "t", "--text-encoder", "e", "--vae", "v", f"--concepts={concepts}"])


def test_names_only_profile_makes_one_image_per_concept():
    prompts = baseline.build_prompts([hierarchy()], baseline.PROFILES["names-only"], {})
    assert [(p["condition"], p["context_id"], p["seeds"]) for p in prompts] == [("explicit", "bare", [0])] * 4


def test_core_profile_pools_two_wordings_to_eight_images():
    prompts = baseline.build_prompts([hierarchy()], baseline.PROFILES["core"], {})
    named = [p for p in prompts if p["concept_id"] == "plants.a"]
    assert {p["context_id"] for p in named} == {"bare", "in-category"}
    assert sum(len(p["seeds"]) for p in named) == 8


def test_generic_only_profile_has_only_the_generic_prompt():
    prompts = baseline.build_prompts([hierarchy()], baseline.PROFILES["generic-only"], {})
    assert [(p["condition"], p["seeds"]) for p in prompts] == [("generic", list(range(8)))]
