"""Contract tests for images from rebuilt states on tiny random models. They say nothing about Krea 2."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from semantic_expansion import contract, records
from semantic_expansion.slots import learned_feedback, loop, rebuilt, teacher, train, transfer
from tests.test_slot_learned_feedback import SMALL
from tests.test_slot_transfer import Text, tiny_sampler
from tests.test_slots import encoder_model

PROMPT = "a wild flower"
PLAN = {**json.loads(rebuilt.PLAN.read_text()), "prompt": PROMPT, "plants": {"one": "big red rose", "two": "small wet blue lily"}}


@pytest.fixture
def sampler():
    return tiny_sampler(Text(encoder_model()))


def test_the_plan_uses_reserved_seeds_and_four_plants():
    plan = json.loads(rebuilt.PLAN.read_text())
    contract.check_plan(plan["evaluation"])
    assert len(plan["plants"]) == 4 and len(plan["evaluation"]["image_seeds"]) == 2


def test_exact_states_give_the_image_of_the_name(sampler):
    """The rows behind the projector replace the tokens of the name completely."""
    text, names, k2 = sampler.text, list(PLAN["plants"].values()), rebuilt.krea2
    second = loop.SecondPass(train.Encoder(text, sampler.transformer.text_fusion))
    found, counts, _ = second.names([f"{PROMPT},"] * 2, names)
    states = [x[:n] for x, n in zip(found, counts.tolist())]
    cond, rows = rebuilt.conditions(text, PROMPT, states)
    assert [r.stop - r.start for r in rows] == [3, 4] and cond.mask.sum(1).tolist() == [4 + 3 + 2, 4 + 4 + 2]
    noise = k2.initial_noise([5], sampler.config, sampler.dtype, "cpu")
    run = lambda c, x: k2.denoise(sampler.transformer, x, sampler.config.sigmas(), sampler.config, c)  # noqa: E731
    with rebuilt.placed(sampler.transformer, states, rows):
        made = run(cond, noise.repeat(2, 1, 1))
    assert not sampler.transformer.text_fusion.projector._forward_hooks
    for i, name in enumerate(names):
        named = text.encode([f"{PROMPT}, {name}"])
        named.embeds[:, -2:] = text.encode([PROMPT]).embeds[:, -2:]
        torch.testing.assert_close(made[i], run(named, noise)[0], atol=1e-4, rtol=1e-4)
    assert not torch.allclose(made[0], run(cond, noise.repeat(2, 1, 1))[0], atol=1e-3)


def test_the_random_error_has_the_length_of_the_other_error():
    exact, other, std = torch.randn(3, 16), torch.randn(3, 16), torch.rand(16) + 0.1
    made = rebuilt.disturbed(exact, other, std, 1)
    torch.testing.assert_close((made - exact).norm(dim=1), (other - exact).norm(dim=1))
    assert torch.nn.functional.cosine_similarity(made - exact, other - exact).abs().max() < 0.95


@pytest.fixture
def folders(sampler, tmp_path):
    encoder = train.Encoder(sampler.text, sampler.transformer.text_fusion)
    entries = [teacher.Entry("x", f"a {p}", [f"{p}{i}" for i in range(4)], "train") for p in "ab"] + [teacher.Entry("x", PROMPT, list(PLAN["plants"].values()), "near")]
    s = learned_feedback.read_states(encoder, entries, lambda _: None)
    learned_feedback.save_states(s, tmp_path / "states.pt")
    own = [i for i, k in enumerate(s.keys) if k in PLAN["plants"].values()]
    exact = [s.states[i, : s.counts[i]].float() * s.std + s.mean for i in own]
    torch.save({"names": [s.keys[i] for i in own], "prompts": [PROMPT] * 2, "states": {"exact": exact, "all": [x + 0.1 for x in exact], "512": [x + 0.3 for x in exact]}}, tmp_path / "closed-form-states.pt")
    torch.save({"512": torch.randn(len(s.keys), 512)}, tmp_path / "inputs.pt")
    second = loop.SecondPass(encoder, s.mean, s.std)
    module = learned_feedback.start_constructor(SMALL, second, SimpleNamespace(basis=torch.empty(1, 128)), s, 512)
    torch.save({"settings": asdict(SMALL), "module": module.state_dict()}, tmp_path / "constructor-512.pt")
    return tmp_path


def test_the_run_draws_every_arm_and_the_labels_are_scored(sampler, folders, monkeypatch):
    from semantic_expansion import baseline

    sampler.manifest = lambda *a: {}
    monkeypatch.setattr(baseline, "Krea2Sampler", lambda *a, **k: sampler)
    validate = records.validate
    monkeypatch.setattr(records, "validate", lambda kind, r, *a: r if kind == "run_manifest" else validate(kind, r, *a))
    args = SimpleNamespace(minutes=600, out=folders / "out", weights="w", text_encoder="t", tokenizer="k", vae="v", base=folders, widths=folders, device="cpu")
    assert rebuilt.run(args, PLAN) == 0
    folder = folders / "out" / rebuilt.RUN_ID
    rows = records.load("image", folder / "images.jsonl")
    assert len(rows) == 2 * (1 + 2 * 5) and {r["status"] for r in rows} == {"ok"}
    checks = json.loads((folder / "states.json").read_text())
    for c in checks.values():
        assert c["exact states read again"] < 1e-3 and c["relative error"]["random"] == pytest.approx(c["relative error"]["rule-512"], abs=1e-3)
    with pytest.raises(FileExistsError):
        rebuilt.run(args, PLAN)
    transfer.pack(folder, folders / "blind.zip", size=32)
    assert len(json.loads((folder / "key.json").read_text())["images"]) == 22


def test_the_result_needs_exact_states_and_no_plant_without_a_name():
    plan = json.loads(rebuilt.PLAN.read_text())
    places = [("generic", s) for s in plan["evaluation"]["image_seeds"]] + [(f"{p}.{a}", s) for p in plan["plants"] for a in rebuilt.ARMS for s in plan["evaluation"]["image_seeds"]]
    key = {"images": {f"i{k}": {"prompt_id": p, "seed": s} for k, (p, s) in enumerate(places)}}

    def labels(right):
        out = []
        for k, (p, s) in enumerate(places):
            plant, _, arm = p.partition(".")
            out.append({"image_id": f"i{k}", "confirmed": right(plant, arm, s), "probable": [], "ambiguous": []})
        return out

    good = lambda p, a, s: [p] if a in ("exact", "rule-512") else ["clover"] if a == "random" and p == "robin" else []  # noqa: E731
    found = rebuilt.score(labels(good), key, plan)["confirmed"]
    assert found["images for each arm"] == 8 and found["another plant of the four"]["random"] == 2
    assert found["verdict"] == {"exact": "draws the plant", "rule-all": "does not draw it", "rule-512": "draws the plant", "rows-512": "does not draw it", "random": "does not draw it"}
    # A plant that appears without a name is left out. With two of them, nothing is read.
    shown = lambda n: lambda p, a, s: ["clover", "smoke"][:n] if p == "generic" else good(p, a, s)  # noqa: E731
    assert rebuilt.score(labels(shown(1)), key, plan)["confirmed"]["images for each arm"] == 6
    assert set(rebuilt.score(labels(shown(2)), key, plan)["confirmed"]["verdict"].values()) == {"not read"}


def test_the_description_knows_exact_doubled_and_other_rows(folders):
    s = learned_feedback.load_states(folders / "states.pt")
    codes = loop.Codes.fit(loop.Codes.pool(s.states.float(), s.counts), s.category, 2, 2)
    own = {p: next(i for i, k in enumerate(s.keys) if k == n) for p, n in PLAN["plants"].items()}
    exact = {p: s.states[i, : s.counts[i]].float() * s.std + s.mean for p, i in own.items()}
    one, two = exact["one"], exact["two"]
    states = {"one": dict.fromkeys(rebuilt.ARMS, one) | {"rows-512": one[[0, 1, 1, 2]], "rule-512": two}, "two": dict.fromkeys(rebuilt.ARMS, two)}
    found = rebuilt.explain(s, learned_feedback.Bank(s, codes, torch.device("cpu"), short=len(s.keys)), states, PLAN, sizes=(4, s.states.shape[2]))["plants"]["one"]
    assert found["exact"]["right"] and found["exact"]["distance"] < 1e-3
    assert found["rows-512"]["right"] and found["rows-512"]["tokens of each row"] == [[0], [1], [1], [2]]
    assert not found["rule-512"]["right"] and found["rule-512"]["share inside"][str(s.states.shape[2])] == pytest.approx(1)
