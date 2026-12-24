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
        def __init__(self, arm, weights, text_encoder, tokenizer, vae, allow_download, adapter=None, states=None):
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


def test_stage0_profiles_use_registered_seeds(tmp_path, monkeypatch, capsys):
    from semantic_expansion import contract

    for profile, images in {"stage0-dev": 4, "stage0-screen": 16, "stage0-reference": 8, "stage0-confirm": 32}.items():
        assert baseline.main(["plan", "--profile", profile, "--hierarchies", "tropical-plants"]) == 0
        assert f'"images_per_arm": {images}' in capsys.readouterr().out
    wrong = baseline.replace(baseline.PROFILES["stage0-screen"], first_seed=16)
    monkeypatch.setitem(baseline.PROFILES, "stage0-screen", wrong)
    with pytest.raises(contract.ContractError, match="seed 16"):
        baseline.main(["plan", "--profile", "stage0-screen", "--hierarchies", "tropical-plants"])


def test_reference_lists_name_no_withheld_concept():
    h = next(h for h in baseline.load_hierarchies(baseline.Path("concepts"), ["development"]) if h["hierarchy_id"] == "tropical-plants")
    withheld = {c["concept_id"] for c in h["concepts"] if c["withheld"]}
    prompts = baseline.build_prompts([h], baseline.PROFILES["stage0-reference"], {})
    assert len(prompts) == 8 and all(len(p["named_concepts"]) == 3 and not withheld & set(p["named_concepts"]) for p in prompts)


def test_adapter_arm_needs_a_file():
    argv = ["run", "--arms", "turbo-sda", "--turbo", "t", "--text-encoder", "e", "--vae", "v", "--profile", "stage0-dev"]
    with pytest.raises(SystemExit):
        baseline.main([*argv, "--hierarchies", "tropical-plants"])


@pytest.fixture
def tiny_sampler(monkeypatch, tmp_path):
    """The real sampling code with small random transformers, and without a text encoder or image decoder."""
    import torch
    from diffusers import Krea2Transformer2DModel

    from semantic_expansion.backends import krea2 as k2
    from tests.test_krea2_backend import TINY, adapter_state, conditioning

    calls = []

    def load(path, device, dtype):
        torch.manual_seed({"r": 1, "t": 2}[path])
        model = Krea2Transformer2DModel(**TINY).eval().to(dtype)
        model.register_forward_pre_hook(lambda m, args, kw: calls.append((path, float(kw["timestep"][0]))), with_kwargs=True)
        return model

    class Text:
        def encode(self, texts):
            c = conditioning(len(texts[0]), 7)
            return k2.TextConditioning(c.embeds.expand(len(texts), -1, -1, -1).bfloat16(), c.mask.expand(len(texts), -1))

    class Decoder:
        def decode(self, latents, config):
            return list(latents)

    record = {"name": "n", "source": "local:n", "sha256": "0" * 64, "precision": "bf16", "compute_dtype": "bfloat16"}
    monkeypatch.setattr(k2, "local_model", lambda path, *a, **k: tmp_path)
    monkeypatch.setattr(k2, "resolve_weight_files", lambda path: [])
    monkeypatch.setattr(k2, "component_record", lambda name, *a, **k: {**record, "name": name})
    monkeypatch.setattr(k2, "load_transformer", load)
    monkeypatch.setattr(k2.TextEncoder, "load", lambda *a, **k: Text())
    monkeypatch.setattr(k2.Decoder, "load", lambda *a, **k: Decoder())
    small = {n: baseline.replace(c, width=64, height=64, mu=c.resolved_mu) for n, c in k2.NATIVE_CONFIGS.items()}
    monkeypatch.setattr(k2, "NATIVE_CONFIGS", small)

    def make(arm, **kwargs):
        sampler = baseline.Krea2Sampler(baseline.ARMS[arm], {"raw": "r", "turbo": "t"}, "e", "k", "v", device="cpu", **kwargs)
        calls.clear()
        return sampler

    make.calls, make.adapter_state = calls, adapter_state
    return make


def test_handover_arms_share_raw_states(tiny_sampler, tmp_path):
    import json

    import torch

    plain = {arm: tiny_sampler(arm)(["a", "a"], [1, 2]) for arm in ("raw-then-turbo", "raw-then-turbo-2")}
    states = tmp_path / "states"
    late = tiny_sampler("raw-then-turbo-2", states=states)
    assert all(map(torch.equal, late(["a", "a"], [1, 2]), plain["raw-then-turbo-2"]))
    assert [c[0] for c in tiny_sampler.calls] == ["r"] * 24 + ["t"] * 6
    early = tiny_sampler("raw-then-turbo", states=states)
    assert all(map(torch.equal, early(["a", "a"], [1, 2]), plain["raw-then-turbo"]))
    assert [c[0] for c in tiny_sampler.calls] == ["t"] * 7
    rows = [json.loads(line) for line in (states / "handovers.jsonl").read_text().splitlines()]
    assert [(r["arm_handover"], r["seed"], r["loaded"]) for r in rows] == [
        (2, 1, False), (2, 2, False), (2, 1, False), (2, 2, False), (1, 1, True), (1, 2, True)]  # fmt: skip
    assert rows[0]["sha256"] == rows[4]["sha256"] != rows[1]["sha256"]
    # Another batch composition never reuses a state.
    early(["a"], [1])
    assert "r" in [c[0] for c in tiny_sampler.calls]
    extra = late.manifest("krea2-baseline.x", [1, 2], baseline.Path("."))["sampling"]["extra"]
    assert extra["evaluations_per_image"] == 30
    assert extra["first_segment"]["inserted_sigmas"] == [extra["first_segment"]["sigmas"][6], extra["sigmas"][0]]
    assert extra["sigmas"][0] == pytest.approx(0.904531, abs=1e-6)


def test_adapter_and_annealed_arms_act_only_in_their_steps(tiny_sampler, tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file

    from semantic_expansion.backends import krea2 as k2
    from semantic_expansion.backends import lora

    base = tiny_sampler("turbo-native")
    file = tmp_path / "a.safetensors"
    save_file(tiny_sampler.adapter_state(base.transformer), file)
    monkeypatch.setitem(lora.KNOWN, k2.sha256_file(file), "test")
    sda = tiny_sampler("turbo-sda", adapter=str(file))
    noise = k2.initial_noise([1], sda.config, sda.dtype, "cpu")
    cond, sigmas = sda.text.encode(["a"]), sda.config.sigmas()
    with sda.adapter.active():
        head = k2.denoise(sda.transformer, noise, sigmas[:3], sda.config, cond)
    expected = k2.denoise(sda.transformer, head, sigmas[2:], sda.config, cond)
    assert torch.equal(sda(["a"], [1])[0], expected[0]) and not torch.equal(expected[0], base(["a"], [1])[0])
    manifest = sda.manifest("krea2-baseline.x", [1], baseline.Path("."))
    assert manifest["model"]["adapters"][0]["strength"] == 1.0 and manifest["sampling"]["extra"]["adapter_steps"] == 2

    shared = tiny_sampler("turbo-cads-shared")
    shared.match_annealing("a", [1, 2])
    assert not torch.equal(shared(["a"], [1])[0], base(["a"], [1])[0])
    record = shared.manifest("krea2-baseline.x", [1], baseline.Path("."))["sampling"]["extra"]["annealing"]
    assert record["gamma"][:3] == [0, 0, 0] and record["gamma"][6:] == [1, 1] and record["match"]["matched_steps"] == [3, 4, 5]


@pytest.mark.parametrize("profile", ["core", "full"])
def test_unfinished_profile_without_evaluation_cannot_run(profile):
    from semantic_expansion import contract

    argv = ["--profile", profile, "--hierarchies", "tropical-plants"]
    assert baseline.main(["plan", *argv]) == 0
    with pytest.raises(contract.ContractError, match="no evaluation block"):
        baseline.main(["run", *argv, "--arms", "turbo-native", "--turbo", "t", "--text-encoder", "e", "--vae", "v"])


def test_every_profile_is_finished_or_has_an_evaluation():
    open_profiles = {n for n, p in baseline.PROFILES.items() if not p.evaluation} - baseline.FINISHED
    assert open_profiles == {"core", "full"} and baseline.FINISHED <= baseline.PROFILES.keys()
