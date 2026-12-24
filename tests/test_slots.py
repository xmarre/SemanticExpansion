"""Contract tests for learned slots on tiny random models and synthetic states. They say nothing about Krea 2."""

import json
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

    PREFIX = "describe : "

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
    assert {k: len(v) for k, v in splits.items()} == {"near": 12, "dev": 12, "train": 105, "far": 12}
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
    assert set(result) == {"settings", "limits", "seen", "trained", "withheld_names", "near", "far"}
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


def test_commands_run_and_reload_the_chosen_step(encoder, monkeypatch, tmp_path):
    import sys

    monkeypatch.setattr(train.Judge, "_margin", lambda self: 0.6)
    monkeypatch.setattr(train.krea2.TextEncoder, "load", lambda *a, **k: Text(encoder_model()))
    monkeypatch.setattr(train, "load_fusion", lambda *a, **k: fusion_model())
    monkeypatch.setattr(train.inventory, "load", lambda: (tiny_splits(), {}))
    # Fixed word ids, because each command builds its own tokenizer.
    words = {w: i + 1 for i, w in enumerate(["describe", ":", ",", "a", "photo", "of", "in", "soft", "morning", "light", "quiet", "library"])}
    for p in "abcdefghij":
        for w in (p, f"{p}s", *(f"{p}{i}" for i in range(6))):
            words.setdefault(w, len(words) + 1)
    init = Text.__init__
    monkeypatch.setattr(Text, "__init__", lambda self, model: (init(self, model), self.words.update(words))[0])
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"arms": {"x": dict(form="encoder", rank=2, steps=20, check_every=10, categories=1, seeds=4)}}))
    common = ["--plan", str(plan), "--weights", "w", "--text-encoder", "e", "--tokenizer", "t", "--out", str(tmp_path), "--device", "cpu"]
    for command in (["encode"], ["train", "--arm", "x"], ["evaluate", "--arm", "x"], ["evaluate", "--arm", "x", "--final"]):
        monkeypatch.setattr(sys, "argv", ["train", *command, *common])
        train.main()
    assert json.loads((tmp_path / "x.dev.json").read_text())["step"] in (10, 20)
    assert set(json.loads((tmp_path / "x.final.json").read_text())) >= {"near", "far"}
    history = json.loads((tmp_path / "x.history.json").read_text())
    assert json.loads((tmp_path / "x.dev.json").read_text())["dev"]["verdict"]["hit_rate"] == max(h["hit_rate"] for h in history)
