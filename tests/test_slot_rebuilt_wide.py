"""Contract tests for the wider image test on tiny random models. They say nothing about Krea 2."""

import gzip
import json
from types import SimpleNamespace

import pytest
import torch

from semantic_expansion import contract, records
from semantic_expansion.slots import learned_feedback, loop, rebuilt, teacher, train, transfer
from semantic_expansion.slots import rebuilt_wide as wide
from tests.test_slot_learned_feedback import SMALL
from tests.test_slot_rebuilt import PROMPT, sampler  # noqa: F401

PLAN = json.loads(wide.PLAN.read_text())
SEEDS = PLAN["evaluation"]["image_seeds"]


def test_the_plan_is_what_the_rule_selects():
    contract.check_plan(PLAN["evaluation"])
    with gzip.open(wide.MEASURED, "rt") as file:
        found = wide.select(json.load(file), PLAN["domains"])
    assert {k: PLAN[k] for k in found} == found
    assert len(PLAN["names"]) == 20 and all(sorted(wide.band(n["ratio"]) for n in PLAN["names"] if str(n["category"]) == c) == [0, 1, 2, 3] for c in PLAN["categories"])
    assert len({x["domain"] for x in PLAN["categories"].values()}) == 5
    controls = {f"{p}.constructor-closing": (0, 0) for p in PLAN["controls"]["plants"]} | {f"{p}.exact-doubled": (0, None) for p in PLAN["controls"]["doubled"]}
    states = {n["id"]: dict.fromkeys(wide.ARMS, 0) for n in PLAN["names"]}
    assert sum(len(j["arms"]) for j in wide.jobs_of(PLAN, states, controls)) == 55


@pytest.fixture
def tiny(sampler, tmp_path):  # noqa: F811
    from dataclasses import asdict

    plan = {**PLAN, "categories": {"1": {"domain": "x", "part": "near names", "prompt": "a hat"}, "2": {"domain": "y", "part": "far names", "prompt": "a tool"}},
            "names": [{"id": f"n{k}", "name": n, "category": c, "tokens": t, "ratio": r, "nearest": n} for k, (n, c, t, r) in enumerate([("top hat", 1, 2, 0.5), ("big red cap", 1, 3, 0.9), ("iron saw", 2, 2, 0.6), ("small wood saw", 2, 3, 0.8)])],
            "controls": {"prompt": PROMPT, "seeds": SEEDS[:2], "plants": {"one": "big red rose"}, "doubled": ["one"]}}  # fmt: skip
    encoder = train.Encoder(sampler.text, sampler.transformer.text_fusion)
    entries = [teacher.Entry("x", f"a {p}", [f"{p}{i}" for i in range(4)], "train") for p in "ab"]
    entries += [teacher.Entry("x", "a hat", ["top hat", "big red cap"], "near"), teacher.Entry("x", "a tool", ["iron saw", "small wood saw"], "far"), teacher.Entry("x", PROMPT, ["big red rose"], "near")]
    s = learned_feedback.read_states(encoder, entries, lambda _: None)
    learned_feedback.save_states(s, tmp_path / "states.pt")
    own = [i for i, k in enumerate(s.keys) if not s.used[i]]
    exact = [s.states[i, : s.counts[i]].float() * s.std + s.mean for i in own]
    torch.save({"names": [s.keys[i] for i in own], "prompts": [s.entries[int(s.category[i])].prompt for i in own], "states": {"exact": exact, "all": exact, "512": [x + 0.3 for x in exact]}}, tmp_path / "closed-form-states.pt")
    torch.save({"512": torch.randn(len(s.keys), 512)}, tmp_path / "inputs.pt")
    second = loop.SecondPass(encoder, s.mean, s.std)
    module = learned_feedback.start_constructor(SMALL, second, SimpleNamespace(basis=torch.empty(1, 128)), s, 512)
    torch.save({"settings": asdict(SMALL), "module": module.state_dict()}, tmp_path / "constructor-512.pt")
    return plan, tmp_path, s


def test_the_run_draws_all_jobs(sampler, tiny, monkeypatch):  # noqa: F811
    from semantic_expansion import baseline

    plan, folder, _ = tiny
    sampler.manifest = lambda *a: {}
    monkeypatch.setattr(baseline, "Krea2Sampler", lambda *a, **k: sampler)
    validate = records.validate
    monkeypatch.setattr(records, "validate", lambda kind, r, *a: r if kind == "run_manifest" else validate(kind, r, *a))
    args = SimpleNamespace(minutes=600, out=folder / "out", weights="w", text_encoder="t", tokenizer="k", vae="v", base=folder, widths=folder, device="cpu")
    assert wide.run(args, plan) == 0
    done = folder / "out" / wide.RUN_ID
    rows = records.load("image", done / "images.jsonl")
    assert len(rows) == 2 * 2 + 2 + 8 and {r["status"] for r in rows} == {"ok"}
    assert max(json.loads((done / "read-again.json").read_text()).values()) < 1e-3
    assert not sampler.transformer.text_fusion.projector._forward_hooks
    transfer.pack(done, folder / "blind.zip", size=32)
    key = json.loads((done / "key.json").read_text())
    assert len(key["images"]) == 14 and len(wide.pairs(key, plan)) == 8


def test_closing_rows_reach_the_image_model(sampler):  # noqa: F811
    """Exact rows with the closing rows of the name give the image of the complete written name."""
    text, k2 = sampler.text, rebuilt.krea2
    second = loop.SecondPass(train.Encoder(text, sampler.transformer.text_fusion))
    found, counts, closing = second.names([f"{PROMPT},"], ["big red rose"])
    states = [found[0, : counts[0]]]
    cond, rows = rebuilt.conditions(text, PROMPT, states)
    noise = k2.initial_noise([5], sampler.config, sampler.dtype, "cpu")
    run = lambda c: k2.denoise(sampler.transformer, noise, sampler.config.sigmas(), sampler.config, c)  # noqa: E731
    last = cond.mask.shape[1]
    with rebuilt.placed(sampler.transformer, states, rows), rebuilt.placed(sampler.transformer, [closing[0]], [slice(last - closing.shape[1], last)]):
        made = run(cond)
    torch.testing.assert_close(made, run(text.encode([f"{PROMPT}, big red rose"])), atol=1e-4, rtol=1e-4)


def test_geometry_and_the_token_count(tiny):
    plan, folder, s = tiny
    s, states = wide.states_of(folder, folder, plan)
    codes = loop.Codes.fit(loop.Codes.pool(s.states.float(), s.counts), s.category, 2, 2)
    bank = learned_feedback.Bank(s, codes, torch.device("cpu"), short=len(s.keys))
    same = {k: {"exact": x["exact"], "rule-512": x["exact"]} for k, x in states.items()}
    assert all(g["nearest is right"] and g["relative error"] == 0 for g in wide.geometry(s, bank, same, plan).values())
    assert all(g["relative error"] > 0 for g in wide.geometry(s, bank, states, plan).values())
    assert set(wide.count_forecast(s, torch.randn(len(s.keys), 512), plan)["names"]) == {n["id"] for n in plan["names"]}


def test_the_score_keeps_exact_failures_apart():
    ids = [n["id"] for n in PLAN["names"]]
    prompts = [(f"generic-{c}", PLAN["seed"]) for c in PLAN["categories"]] + [(f"{i}.{a}", PLAN["seed"]) for i in ids for a in wide.ARMS]
    prompts += [(f"{p}.constructor-closing", s) for p in PLAN["controls"]["plants"] for s in PLAN["controls"]["seeds"]] + [(f"{p}.exact-doubled", s) for p in PLAN["controls"]["doubled"] for s in PLAN["controls"]["seeds"]]
    assert len(prompts) == 55
    key = {"images": {f"i{k}": {"prompt_id": p, "seed": s} for k, (p, s) in enumerate(prompts)}}
    good = {n["id"] for n in PLAN["names"] if n["ratio"] <= wide.LIMIT}
    failed = {ids[0], ids[3]}

    def label(image, where):
        name, _, arm = where["prompt_id"].partition(".")
        right = (arm == "exact" and name not in failed) or (arm == "rule-512" and name in good) or arm == "exact-doubled"
        return {"image_id": image, "confirmed": [name] if right else [], "probable": [], "ambiguous": [], "identity": "target" if right else "none"}

    shapes = {n["id"]: {"nearest is right": True, "ratio": n["ratio"], "distance": n["ratio"], "relative error": 0.2, "error in main directions": 0.5, "tokens": n["tokens"]} for n in PLAN["names"]}
    found = wide.score([label(i, w) for i, w in key["images"].items()], key, PLAN, shapes)["confirmed"]
    assert found["exact"]["right"] == 18 and found["rule, unconditional"]["right"] == 10
    assert found["rule, where exact works"] | {"interval": None} == {"right": 9, "of": 18, "share": 0.5, "interval": None}
    assert found["limit"]["below"]["share"] == 1 and found["limit"]["above"]["share"] == 0 and found["limit"]["p, one-sided"] < 0.001
    assert found["forecasts"]["ratio"]["area"] == 1 and found["forecasts"]["relative error"]["area"] == 0.5
    w = PLAN["band shares"]["all unseen names"]
    assert found["weighted"]["all unseen names"]["rule"]["share"] == pytest.approx(w[0] + w[1], abs=1e-3)
    assert found["controls"]["exact-doubled"] == {"clover": [True, True], "robin": [True, True]} and not any(found["controls"]["constructor-closing"]["robin"])


def test_the_statistics_on_known_values():
    assert wide.wilson(5, 10) == [0.237, 0.763] and wide.wilson(0, 0) is None
    assert wide.fisher(3, 0, 0, 3) == 0.05
    assert wide.forecast([1, 2], [True, True]) is None
