"""Contract tests for learned slots on tiny random models and synthetic states. They say nothing about Krea 2."""

import copy
import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import DynamicCache, Qwen3VLTextModel
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

from semantic_expansion import contract
from semantic_expansion.backends import krea2
from semantic_expansion.slots import evaluate as ev
from semantic_expansion.slots import inventory, train
from semantic_expansion.slots.baselines import Transition
from semantic_expansion.slots.modules import EncoderSlots, fused
from semantic_expansion.slots.statistics import Moments, summary
from semantic_expansion.slots.objective import assign, assignment_loss, cosine_cost, lowest_cost_columns, random_pair_loss

ROOT = Path(__file__).resolve().parents[1]
FUSION = dict(
    in_channels=64, num_layers=1, attention_head_dim=16, num_attention_heads=2, num_key_value_heads=1,
    intermediate_size=32, timestep_embed_dim=16, text_hidden_dim=16, num_text_layers=12, text_num_attention_heads=2,
    text_num_key_value_heads=2, text_intermediate_size=16, axes_dims_rope=(4, 6, 6),
)  # fmt: skip


def encoder_model():
    settings = {**krea2.QWEN3_VL_4B_TEXT, "vocab_size": 128, "hidden_size": 16, "intermediate_size": 32,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
                "rope_scaling": {"rope_type": "default", "mrope_interleaved": True, "mrope_section": [2, 1, 1]}}  # fmt: skip
    torch.manual_seed(0)
    return Qwen3VLTextModel(Qwen3VLTextConfig(**settings)).eval()


def fusion_model():
    from diffusers import Krea2Transformer2DModel

    torch.manual_seed(1)
    return Krea2Transformer2DModel(**FUSION).eval().text_fusion


class Text:
    """One token per word, with a short template."""

    PREFIX, SUFFIX = "describe : ", " end answer"

    def __init__(self, model):
        self.text_encoder, self.words = model, {}

    def tokenizer(self, text):
        spaced = text.replace(",", " ,").split()
        return type("Tokens", (), {"input_ids": [self.words.setdefault(w, len(self.words) + 1) for w in spaced]})


@pytest.fixture
def encoder():
    return train.Encoder(Text(encoder_model()), fusion_model())


def tiny_splits():
    def make(prompt, n):
        return inventory.Category("x", f"a {prompt}", tuple(f"{prompt}{i}" for i in range(n)))

    return {"train": [make(p, 6) for p in "abcd"], "dev": [make("e", 4), make("f", 4)], "near": [make("g", 4), make("h", 4)],
            "far": [make("i", 4), make("j", 4)]}  # fmt: skip


# Word lists

def test_no_protected_concept_is_a_target():
    splits, removed = inventory.load()
    names = [n for categories in splits.values() for c in categories for n in c.names]
    assert contract.protected_names(names, contract.load_hierarchies().values()) == {}
    phrases = inventory.protected_phrases(contract.load_hierarchies().values())
    assert not [n for n in names if inventory.conflicts(n, phrases)] and not removed
    # Relatives of listed plants would mix training on a family with a general effect.
    for h in contract.load_hierarchies().values():
        if h["split"] == "development":
            assert contract.names_listed(", ".join(names), h) == [], h["hierarchy_id"]
    for name in ("a saguaro", "moth orchids", "blue jay feather", "eagle", "Rocking Chair"):
        assert inventory.conflicts(name, phrases), name
    assert not inventory.conflicts("violin", phrases)


def test_splits_share_no_category_and_far_domains_are_unseen():
    splits, _ = inventory.load()
    prompts = [c.prompt for categories in splits.values() for c in categories]
    assert len(prompts) == len(set(prompts))
    assert {k: len(v) for k, v in splits.items()} == {"near": 12, "dev": 12, "train": 102, "far": 12}
    assert inventory.overlapping() <= {c.prompt for c in splits["train"]}
    seen = {c.domain for k in ("train", "dev", "near") for c in splits[k]}
    assert not seen & set(inventory.FAR_DOMAINS)


def test_wordings():
    words = lambda prompt: inventory.wordings(inventory.Category("x", prompt, ()))  # noqa: E731
    assert words("a berry")[-1] == "berries" and words("a knife")[-1] == "knives" and words("a dress")[-1] == "dresses"
    assert len(words("a loaf of bread")) == 3


def test_plan_follows_the_contract():
    plan = json.loads((ROOT / "experiments" / "semantic-slots.json").read_text("utf-8"))
    assert all(train.Settings(**arm) for arm in plan["arms"].values())
    names = [n for categories in inventory.load()[0].values() for c in categories for n in c.names]
    contract.check_plan({**plan["evaluation"], "fit_names": names})


# Objective

def test_every_target_gets_the_same_number_of_seeds():
    cost = torch.rand(12, 4, generator=torch.Generator().manual_seed(0))
    chosen = assign(cost)
    assert chosen.bincount(minlength=4).tolist() == [3, 3, 3, 3]
    # A seed that prefers one target strongly gets it.
    cost[5] = torch.tensor([9.0, 9.0, 0.0, 9.0])
    assert assign(cost)[5] == 2
    with pytest.raises(ValueError):
        assign(torch.rand(5, 4))


def test_assignment_has_the_lowest_total_cost():
    from itertools import permutations

    for seed in range(30):
        cost = np.random.default_rng(seed).normal(size=(6, 6))
        best = min(sum(cost[i, j] for i, j in enumerate(p)) for p in permutations(range(6)))
        columns = lowest_cost_columns(cost)
        assert sorted(columns) == list(range(6)) and cost[range(6), columns].sum() == pytest.approx(best)


def test_assignment_separates_seeds_and_random_pairs_average_them():
    targets = torch.eye(4)[:, None]
    result = {}
    for name in ("assignment", "random"):
        g = torch.Generator().manual_seed(0)
        slots = torch.nn.Parameter(0.25 + 0.01 * torch.randn(16, 1, 4, generator=g))
        optimizer = torch.optim.Adam([slots], lr=0.02)
        for _ in range(400):
            loss = assignment_loss(slots, targets) if name == "assignment" else random_pair_loss(slots, targets, g)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        result[name] = cosine_cost(slots.detach(), targets).min(1).values.max()
    assert result["assignment"] < 0.01 and result["random"] > 0.3


# Stop rule

def hierarchy(categories=6, names=12, dim=256):
    g = torch.Generator().manual_seed(0)
    centres = torch.randn(categories, 1, dim, generator=g)
    states = (centres + torch.randn(categories, names, dim, generator=g)).flatten(0, 1)[:, None]
    labels = [(f"{c}/{i}", str(c)) for c in range(categories) for i in range(names)]
    return ev.Bank(states, *zip(*labels)), centres


def test_an_average_is_nearer_to_the_names_than_a_name_but_is_no_hit():
    bank, _ = hierarchy()
    own, others = bank.states[:1], ev.Bank(bank.states[1:], bank.names[1:], bank.categories[1:])
    average = bank.states[1:12].mean(0, keepdim=True)
    assert cosine_cost(average, others.states).min() < cosine_cost(own, others.states).min()
    centre = torch.zeros(256)
    summary = ev.summarize(ev.read(average, others, centre), "0", ev.Limits())
    assert summary["on_category"] == 1 and summary["hit_rate"] == 0 and summary["unlisted_rate"] == 0
    new = ev.summarize(ev.read(own, others, centre), "0", ev.Limits())
    assert new["hit_rate"] == 0 and new["unlisted_rate"] == 1
    copy = ev.summarize(ev.read(bank.states[:3] + 0.1, bank, centre), "0", ev.Limits())
    assert copy["hit_rate"] == 1 and copy["names"] == 3


def test_verdicts():
    def table(hit, names, unlisted=0.0):
        return {str(i): {"hit_rate": hit, "names": names, "unlisted_rate": unlisted} for i in range(12)}

    none, usual = table(0.0, 0), table(0.0, 0, 0.7)
    assert ev.verdict(table(0.5, 5), none, usual)["verdict"] == "pass"
    assert ev.verdict(table(0.5, 1), none, usual)["verdict"] == "fail"
    assert ev.verdict(table(0.5, 5), table(0.5, 5), usual)["verdict"] == "fail"
    assert ev.verdict(table(0.0, 0, 0.7), none, usual)["verdict"] == "fail"
    assert ev.verdict(table(0.0, 0, 0.95), none, usual)["verdict"] == "undecided"


def test_margin_calibration_rejects_an_inseparable_bank():
    good = [ev.Reading(str(i), "c", 0.1, 1.0) for i in range(20)]
    assert ev.margin_limit(good, [r.name for r in good]) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        ev.margin_limit(good, ["other"] * 20)
    with pytest.raises(ValueError):
        ev.margin_limit([ev.Reading("a", "c", 0.95, 1.0)] * 20, ["a"] * 20)


# Modules

@pytest.mark.parametrize("rank", [0, 4])
@torch.no_grad()
def test_slot_path_reproduces_real_names_and_keeps_the_prompt(rank):
    model, ids, name = encoder_model(), torch.arange(1, 9)[None], torch.tensor([[20, 21, 22]])
    full = model(input_ids=torch.cat([ids, name], 1), output_hidden_states=True).hidden_states
    expected = torch.stack([full[i] for i in krea2.TAP_LAYERS], 2)
    before = model(input_ids=ids).last_hidden_state
    module = EncoderSlots(model, slots=4, rank=rank)
    # Real token vectors in place of learned ones must give the states of the real name.
    module.inputs = lambda seeds, count: model.embed_tokens(name).expand(len(seeds), -1, -1)
    prompt = module.prompt_cache(ids)
    taps = module(prompt, torch.zeros(2, 16), 3)
    torch.testing.assert_close(taps, expected[:, 8:].expand(2, -1, -1, -1), atol=1e-5, rtol=1e-4)
    for a in module.adapters:
        a.up += 0.1
    changed = module(prompt, torch.zeros(2, 16), 3)
    assert (changed - taps).abs().max() > 1e-3 if rank else torch.equal(changed, taps)
    assert torch.equal(model(input_ids=ids).last_hidden_state, before)
    assert len(module.adapters) == (35 * 7 if rank else 0)


@torch.no_grad()
def test_fused_equals_the_projector_output():
    fusion, taps, seen = fusion_model(), torch.randn(2, 5, 12, 16), {}
    hook = fusion.projector.register_forward_hook(lambda m, a, o: seen.update(x=o.squeeze(-1)))
    fusion(taps)
    hook.remove()
    torch.testing.assert_close(fused(fusion, taps), seen["x"])


def test_only_the_module_is_trained_and_seeds_change_the_output(encoder):
    module = EncoderSlots(encoder.model, rank=4)
    assert not any(k.startswith("_encoder") or ".base." in k for k in module.trainable())
    prompt = module.prompt_cache(torch.arange(1, 6)[None])
    taps = module(prompt, train.semantic_seeds(0, 3, 16), 2)
    fused(encoder.fusion, taps).square().mean().backward()
    assert all(p.grad is not None for k, p in module.trainable().items() if k != "length.weight")
    assert encoder.model.embed_tokens.weight.grad is None and encoder.fusion.projector.weight.grad is None
    assert not torch.allclose(taps[0], taps[1])


def test_fusion_loads_from_the_original_names(tmp_path):
    from safetensors.torch import save_file

    fusion = fusion_model()
    state = {f"text_fusion.{k}": v.contiguous() for k, v in fusion.state_dict().items()}
    save_file({**state, "img_in.weight": torch.ones(2)}, tmp_path / "model.safetensors")
    loaded = train.load_fusion(tmp_path / "model.safetensors", "cpu", torch.float32, FUSION)
    taps = torch.randn(1, 2, 12, 16)
    torch.testing.assert_close(fused(loaded, taps), fused(fusion, taps))


# Complete path

def test_withheld_names_never_reach_training(encoder):
    rows = train.encode(encoder, tiny_splits(), log=lambda _: None)
    row = rows["a a"]
    assert row["withheld"]
    for group in train.groups(row, "a a", 4).values():
        assert not set(group) & set(row["withheld"])
    mean, std = train.scale(rows)
    for r in rows.values():
        for n in r["withheld"] if r["split"] == "train" else r["names"]:
            r["names"][n] = {w: s + 100 for w, s in r["names"][n].items()}
    again = train.scale(rows)
    assert torch.equal(mean, again[0]) and torch.equal(std, again[1])


@pytest.mark.parametrize("settings", [dict(form="encoder"), dict(form="encoder", rank=2), dict(form="direct")])
def test_training_lowers_the_loss_and_the_report_is_complete(encoder, settings, monkeypatch):
    # Random tiny models do not separate names, so the calibration is replaced here and tested above.
    monkeypatch.setattr(train.Judge, "_margin", lambda self: 0.6)
    rows, lines = train.encode(encoder, tiny_splits(), log=lambda _: None), []
    trainer = train.Trainer(train.Settings(steps=60, categories=2, seeds=8, rate=3e-3, **settings), encoder, rows)

    def distance():
        """Loss over all training categories with fixed seeds."""
        total = 0.0
        for c in trainer.categories:
            for count, group in train.groups(rows[c], c, 4).items():
                targets = (torch.stack(list(group.values())) - trainer.mean) / trainer.std
                seeds = train.semantic_seeds(0, 2 * len(targets), 16)
                with torch.no_grad():
                    total += float(assignment_loss(trainer.slots(c, rows[c]["prompts"][c], seeds, count), targets))
        return total

    before = distance()
    trainer.fit(lines.append)
    assert distance() < before and "step 60/60" in lines[-1]
    result = train.report(rows, trainer, train.Judge(rows, 4), ["near", "far"])
    assert set(result) == {"settings", "limits", "seen", "seen_hit_rate", "trained", "loss_references", "properties", "withheld_names", "near", "far"}
    assert result["near"]["verdict"]["categories"] == 2
    json.dumps(result)


def test_transition_operator():
    g = torch.Generator().manual_seed(0)
    prompts, matrix = torch.randn(40, 8, generator=g), torch.randn(8, 6, generator=g)
    targets = [(p @ matrix + torch.randn(5, 6, generator=g))[:, None] for p in prompts]
    operator, new = Transition(prompts, targets, ridge=1e-6), torch.randn(8, generator=g)
    draw = lambda form, n: operator.sample(form, new, n, torch.Generator().manual_seed(1))  # noqa: E731
    assert (draw("mean", 1)[0, 0] - new @ matrix).norm() < 1.5
    deviations = draw("gaussian", 4000)[:, 0] - draw("mean", 1)[0, 0]
    pooled = operator.deviations.float()
    torch.testing.assert_close(deviations.T @ deviations / 4000, pooled.T @ pooled / len(pooled), atol=0.12, rtol=0)
    assert any(torch.equal(draw("dictionary", 1)[0], t) for ts in targets for t in ts)


def test_tap_statistics_match_a_direct_computation_and_leave_out_withheld_names(encoder):
    x = torch.randn(300, 12, 6, generator=torch.Generator().manual_seed(0)) * torch.arange(1, 7) + 2
    m = Moments()
    for part in x.split(70):
        m.add(part)
    result = m.result()
    torch.testing.assert_close(result["mean"], x.mean(0), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(result["std"], x.std(0, correction=0), atol=1e-4, rtol=1e-4)
    direct = torch.linalg.eigvalsh(torch.cov(x[:, 3].T, correction=0)).flip(0)
    torch.testing.assert_close(result["spectrum"][3], direct, atol=1e-3, rtol=1e-3)
    row = summary(result)[3]
    assert row["rows"] == 300 and 1 < row["rank"] < 6 and row["length_mean"] == pytest.approx(float(x[:, 3].norm(dim=1).mean()), rel=1e-4)

    moments = train.defaultdict(Moments)
    rows = train.encode(encoder, tiny_splits(), lambda _: None, moments)
    assert set(moments) == {"category", "name", "suffix-0", "suffix-1"}
    # Each name of the tiny lists is one token.
    used = sum((len(r["names"]) - len(r["withheld"])) * len(r["prompts"]) for r in rows.values() if r["split"] == "train")
    assert moments["name"].rows == used
    assert moments["suffix-0"].rows == sum(len(r["prompts"]) for r in rows.values() if r["split"] == "train")


def test_the_adapter_arm_contains_the_arm_without_adapter(encoder):
    """Equal start, seed and rate, so the adapter is the only difference between the two arms."""
    rows = train.encode(encoder, tiny_splits(), log=lambda _: None)
    plain = train.Trainer(train.Settings(form="encoder"), encoder, rows).module
    adapted = train.Trainer(train.Settings(form="encoder", rank=2), encoder, rows).module
    for (k, a), (_, b) in zip(plain.trainable().items(), adapted.trainable().items()):
        assert torch.equal(a, b), k
    arms = json.loads((ROOT / "experiments" / "semantic-slots.json").read_text("utf-8"))["arms"]
    assert next(iter(arms)) == "encoder-adapter" and arms["encoder-adapter"]["rate"] == arms["encoder-inputs"]["rate"]


def test_half_precision_path_gives_finite_gradients():
    model, fusion = encoder_model().to(torch.bfloat16), fusion_model().to(torch.bfloat16)
    model.rotary_emb = type(model.rotary_emb)(config=model.config)
    encoder = train.Encoder(Text(model), fusion)
    trainer = train.Trainer(train.Settings(form="encoder", rank=2, steps=2, categories=1, seeds=4), encoder, train.encode(encoder, tiny_splits(), lambda _: None))
    trainer.fit(lambda _: None)
    assert all(p.dtype == torch.float32 and p.isfinite().all() for p in trainer.module.trainable().values())


def test_gradient_check_on_a_half_precision_encoder(monkeypatch):
    monkeypatch.setattr(train.Judge, "_margin", lambda self: 1.0)
    model, fusion = encoder_model().to(torch.bfloat16), fusion_model().to(torch.bfloat16)
    model.rotary_emb = type(model.rotary_emb)(config=model.config)
    encoder = train.Encoder(Text(model), fusion)
    rows = train.encode(encoder, tiny_splits(), lambda _: None)
    result = train.check_gradients(train.Settings(form="encoder", rank=2, categories=2, seeds=8), encoder, rows, lambda _: None)
    # The adapter starts at zero, so its first factor has no gradient before the first update.
    assert result["steps"][0]["gradient"]["adapter_down"] == 0 < result["steps"][2]["gradient"]["adapter_down"]
    assert result["frozen_before"] == result["frozen_after"] and result["frozen_gradients"] == 0
    for row in result["precision"]["groups"].values():
        assert min(abs(v - 1) for v in row["finite_difference"].values()) < 0.05
    assert model.embed_tokens.weight.dtype == torch.bfloat16
    befores = [v["before"] for v in result["updates"].values()]
    assert max(befores) == min(befores), "every trial update starts from the same state"
    assert not [f for f in result["failures"] if "float32" not in f and "real name" not in f]
    broken = {**result, "frozen_after": "x", "real_names_found": 0.5}
    assert {"frozen weights changed", "real name vectors in the slots do not give the states of the names"} <= set(train.gradients.failures(broken))


def test_properties_separate_averages_copies_and_collapse():
    bank, _ = hierarchy()
    banks, own = {1: bank}, bank.states[:12]
    noise = 0.2 * torch.randn(12, 1, 256, generator=torch.Generator().manual_seed(1))
    copies = ev.describe({1: own + noise}, banks, "0")
    average = ev.describe({1: own.mean(0, keepdim=True) + noise}, banks, "0")
    collapsed = ev.describe({1: own[:1] + noise}, banks, "0")
    assert copies["specificity"] == copies["compatibility"] == 1 and copies["names_effective"] == pytest.approx(12)
    assert average["compatibility"] == 1 and average["specificity"] == 0 and average["spread_of_seeds"] < 0.2
    assert collapsed["specificity"] == 1 and collapsed["names_effective"] == pytest.approx(1) and collapsed["spread_of_seeds"] < 0.2
    assert ev.describe({1: bank.states[12:24]}, banks, "0")["compatibility"] == 0


def test_order_of_the_commands(tmp_path):
    arms = {"first": {"form": "encoder"}, "second": {"form": "direct"}}
    order = lambda command, arm, final=False, plan=arms: train.check_order(command, arm, final, plan, tmp_path)  # noqa: E731

    def write(arm, trained, kind="dev"):
        settings = train.asdict(train.Settings(**arms[arm]))
        (tmp_path / f"{arm}.{kind}.json").write_text(json.dumps({"trained": trained, "settings": settings}))

    def refused(*args, **kwargs):
        with pytest.raises(train.OrderError):
            order(*args, **kwargs)

    refused("train", "first")
    (tmp_path / "gradients.json").write_text(json.dumps({"failures": []}))
    (tmp_path / "baselines.dev.json").write_text(json.dumps({"moved": {"verdict": "pass"}}))
    refused("train", "first")
    (tmp_path / "baselines.dev.json").write_text(json.dumps({"moved": {"verdict": "fail"}}))
    order("train", "first")
    refused("train", "second")
    refused("evaluate", "first", True)
    write("first", False)
    refused("train", "second")
    refused("evaluate", "first", True)
    write("first", True)
    order("train", "second")
    order("evaluate", "first", True)
    refused("evaluate", "first", True, {**arms, "first": {"form": "encoder", "steps": 8000}})
    (tmp_path / "final-settings.json").write_text(json.dumps(arms))
    write("first", True, "final")
    refused("train", "first")
    refused("evaluate", "first", True)
    refused("train", "second", plan={**arms, "second": {"form": "direct", "rate": 1.0}})
    order("train", "second")


@pytest.mark.parametrize("settings", [dict(form="encoder", rank=2), dict(form="direct")])
def test_a_resumed_training_equals_an_uninterrupted_one(encoder, settings, monkeypatch, tmp_path):
    monkeypatch.setattr(train, "SAVE_EVERY", 10)
    rows = train.encode(encoder, tiny_splits(), log=lambda _: None)
    # The adapter wraps the layers of the encoder, so every run needs its own copy.
    fresh = lambda: train.Trainer(train.Settings(steps=30, categories=2, seeds=8, rate=3e-3, **settings), copy.deepcopy(encoder), rows)  # noqa: E731
    plain, whole, first, second = fresh(), fresh(), fresh(), fresh()
    curves = {name: [] for name in ("plain", "whole", "first", "second")}
    strip = lambda curve: [(r["step"], r["loss"], r["gradient_norm"]) for r in curve]  # noqa: E731
    plain.fit(lambda _: None, None, curves["plain"].append)
    whole.fit(lambda _: None, None, curves["whole"].append, save=lambda state: None)

    def save(state):
        torch.save(state, tmp_path / "state.pt")
        if state["step"] == 20:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        first.fit(lambda _: None, None, curves["first"].append, save=save)
    state = torch.load(tmp_path / "state.pt", weights_only=True)
    times = second.fit(lambda _: None, None, curves["second"].append, resume=state)
    assert strip(curves["plain"]) == strip(curves["whole"]) == strip(curves["first"] + curves["second"])
    for a, b, c in zip(plain.learned().values(), whole.learned().values(), second.learned().values(), strict=True):
        assert torch.equal(a, b) and torch.equal(a, c)
    assert times["training"] > state["seconds"]["training"] > 0
    with pytest.raises(ValueError, match="other settings"):
        fresh().fit(lambda _: None, resume={**state, "settings": {}})


def test_parts_leave_the_trained_module_unchanged(encoder, monkeypatch):
    monkeypatch.setattr(train.Judge, "_margin", lambda self: 0.6)
    rows = train.encode(encoder, tiny_splits(), log=lambda _: None)
    trainer = train.Trainer(train.Settings(form="encoder", rank=2, steps=10, categories=2, seeds=8, rate=3e-3, adapter_rate=3e-2), encoder, rows)
    trainer.fit(lambda _: None)
    before, category = trainer.learned(), trainer.categories[0]
    full = trainer.draw(category)
    with trainer.without_adapter():
        assert any(not torch.equal(a, b) for a, b in zip(full.values(), trainer.draw(category).values()))
    found = train.parts(rows, trainer, train.Judge(rows, 4), ["dev"])
    assert set(found) == {"trained", "without_adapter", "start"} and set(found["start"]) == {"seen", "dev"}
    assert all(torch.equal(before[k], v) for k, v in trainer.learned().items())


def test_commands_run_and_reload_the_chosen_step(encoder, monkeypatch, tmp_path):
    import sys

    monkeypatch.setattr(train.Judge, "_margin", lambda self: 0.6)
    monkeypatch.setattr(train.krea2.TextEncoder, "load", lambda *a, **k: Text(encoder_model()))
    monkeypatch.setattr(train, "load_fusion", lambda *a, **k: fusion_model())
    monkeypatch.setattr(train.inventory, "load", lambda: (tiny_splits(), {}))
    verdict = ev.verdict
    monkeypatch.setattr(train, "describe_run", lambda args: {})
    # Tiny random models do not learn, and the order has its own test.
    monkeypatch.setattr(train.ev, "Limits", partial(ev.Limits, hit_rate=0.0))
    monkeypatch.setattr(train.gradients, "failures", lambda result: [])
    monkeypatch.setattr(train.ev, "verdict", lambda *a, **k: {**verdict(*a, **k), "verdict": "fail"})
    # Fixed word ids, because each command builds its own tokenizer.
    words = {w: i + 1 for i, w in enumerate(["describe", ":", ",", "a", "photo", "of", "in", "soft", "morning", "light", "quiet", "library", "end", "answer"])}
    for p in "abcdefghij":
        for w in (p, f"{p}s", *(f"{p}{i}" for i in range(6))):
            words.setdefault(w, len(words) + 1)
    init = Text.__init__
    monkeypatch.setattr(Text, "__init__", lambda self, model: (init(self, model), self.words.update(words))[0])
    plan = tmp_path / "plan.json"
    evaluation = json.loads((ROOT / "experiments" / "semantic-slots.json").read_text("utf-8"))["evaluation"]
    plan.write_text(json.dumps({"evaluation": evaluation, "arms": {"x": dict(form="encoder", rank=2, steps=20, check_every=10, categories=1, seeds=4)}}))
    common = ["--plan", str(plan), "--weights", "w", "--text-encoder", "e", "--tokenizer", "t", "--out", str(tmp_path), "--device", "cpu"]
    for command in (["encode"], ["explain"], ["check"], ["train", "--arm", "x"], ["evaluate", "--arm", "x"], ["evaluate", "--arm", "x", "--final"]):
        monkeypatch.setattr(sys, "argv", ["train", *command, *common])
        assert train.main() == 0
    assert train.main() == 1, "the unseen categories are read once"
    assert [e["command"] for e in json.loads((tmp_path / "x.times.json").read_text())] == ["train", "evaluate", "evaluate --final"]
    assert set(json.loads((tmp_path / "x.final.json").read_text())["parts"]["trained"]) == {"seen", "near", "far"}
    assert {"run.json", "gate.json", "baselines.dev.json", "tap-statistics.json", "tap-statistics.pt", "gradients.json", "x.curve.json", "x.final-states.pt"} <= {p.name for p in tmp_path.iterdir()}
    assert json.loads((tmp_path / "x.dev.json").read_text())["step"] in (10, 20)
    assert set(json.loads((tmp_path / "x.final.json").read_text())) >= {"near", "far"}
    before, after = (json.loads((tmp_path / f).read_text()) for f in ("baselines.dev.json", "x.dev.json"))
    assert before["moved"] == after["dev"]["moved"] and before["dictionary"] == after["dev"]["dictionary"]
    history = json.loads((tmp_path / "x.history.json").read_text())
    assert json.loads((tmp_path / "x.dev.json").read_text())["dev"]["verdict"]["hit_rate"] == max(h["hit_rate"] for h in history)
