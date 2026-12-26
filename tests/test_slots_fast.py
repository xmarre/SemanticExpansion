"""The fast path must repeat the reference on tiny random models. Speed and GPU rounding are not tested here.

Random models amplify rounding, so in float32 an error of the method and a rounding difference look alike. These tests run
both paths in float64, where equal mathematics leaves almost no difference.
"""

import copy
import json
from contextlib import nullcontext
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import torch

from torch._dynamo.utils import counters
from torch.overrides import TorchFunctionMode

from semantic_expansion.slots import benchmark, inventory, modules, train
from semantic_expansion.slots.fast import FastTrainer, Options, PrecisionLowRank, remove_adapters, solve
from semantic_expansion.slots.modules import LowRank
from semantic_expansion.slots.objective import assign, cosine_cost, lowest_cost_columns
from tests.test_slots import Text, encoder_model, fusion_model

SETTINGS = dict(form="encoder", rank=2, steps=4, categories=5, seeds=8, rate=3e-3, adapter_rate=3e-3)


class Exact(TorchFunctionMode):
    """Turn every conversion to float32 inside the models into one to float64."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.float:
            func = torch.Tensor.double
        elif func is torch.Tensor.to:
            args = [torch.float64 if a is torch.float32 else a for a in args]
            kwargs = {k: torch.float64 if a is torch.float32 else a for k, a in (kwargs or {}).items()}
        return func(*args, **(kwargs or {}))


@pytest.fixture
def exact(monkeypatch):
    # A recomputation in the backward pass would leave the float64 mode. It has its own test.
    monkeypatch.setattr(modules, "checkpoint", lambda run, *args, **_: run(*args))
    with Exact():
        yield


def splits():
    """Prompts and names of different token counts, and groups of different sizes."""
    def make(prompt, singles, doubles, triples):
        names = [f"{prompt[-1]}{i}" for i in range(singles)]
        names += [f"{prompt[-1]}{i} two" for i in range(doubles)] + [f"{prompt[-1]}{i} three words" for i in range(triples)]
        return inventory.Category("x", prompt, tuple(names))

    return {"train": [make("a", 7, 5, 0), make("a long b", 0, 6, 5), make("a very long wide c", 9, 0, 0), make("a d", 4, 4, 8)],
            "dev": [make("e", 4, 0, 0)]}  # fmt: skip


@pytest.fixture(scope="module")
def data():
    encoder = train.Encoder(Text(encoder_model().double()), fusion_model().double())
    with Exact():
        return encoder, train.encode(encoder, splits(), log=lambda _: None)


def single(encoder):
    """A float32 copy."""
    encoder = copy.deepcopy(encoder)
    encoder.model.float(), encoder.fusion.float()
    return encoder


def pair(data, options=Options(), **settings):
    """Reference and fast trainer with equal weights. The adapter is not zero, so all its gradients count."""
    encoder, rows = data
    s = train.Settings(**{**SETTINGS, **settings})
    slow, fast = train.Trainer(s, copy.deepcopy(encoder), rows), FastTrainer(s, copy.deepcopy(encoder), rows, options)
    state = slow.learned()
    g = torch.Generator().manual_seed(5)
    for k in state:
        if k.endswith(".up"):
            state[k] = 0.1 * torch.randn(state[k].shape, generator=g)
    for t in (slow, fast):
        t.module.double()
    slow.load(state)
    fast.load(state)
    return slow, fast


def gradients(trainer):
    return {k: p.grad for k, p in trainer.module.trainable().items()}


def assert_same_step(slow, fast, tolerance=1e-6):
    a, b = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    for _ in range(3):
        assert fast.accumulate(b) == pytest.approx(slow.accumulate(a), abs=1e-9)
        assert torch.equal(a.get_state(), b.get_state()), "both consume the same random numbers"
    x, y = gradients(slow), gradients(fast)
    for k in x:
        assert (x[k] - y[k]).norm() <= tolerance * x[k].norm() + 1e-12, k


@pytest.mark.parametrize("options", [Options(together=1), Options(together=2), Options(together=5), Options(together=4, static=True),
                                     Options(together=5, solver="python")], ids=str)  # fmt: skip
@pytest.mark.usefixtures("exact")
def test_one_pass_gives_the_loss_and_gradients_of_the_reference(data, options):
    assert_same_step(*pair(data, options))


@pytest.mark.usefixtures("exact")
def test_the_random_pair_objective_also_matches(data):
    assert_same_step(*pair(data, objective="random"))


@pytest.mark.usefixtures("exact")
def test_costs_and_assignments_match_the_reference_one_by_one(data, monkeypatch):
    slow, fast = pair(data)
    seen, original = [], train.assignment_loss

    def loss(slots, targets):
        cost = cosine_cost(slots, targets).detach()
        seen.append((slots.shape[1], cost, assign(cost)))
        return original(slots, targets)

    monkeypatch.setattr(train, "assignment_loss", loss)
    slow.accumulate(torch.Generator().manual_seed(1))
    fast.accumulate(torch.Generator().manual_seed(1))
    assert len({count for count, _, _ in seen}) > 1, "the batch mixes token counts"
    for (_, cost, chosen), new in zip(seen, fast.last, strict=True):
        torch.testing.assert_close(new["cost"], cost, atol=1e-9, rtol=0)
        assert torch.equal(new["chosen"], chosen)


@pytest.mark.usefixtures("exact")
def test_padding_cannot_reach_the_result(data):
    _, fast = pair(data)
    draws = fast.sample(torch.Generator().manual_seed(1))
    whole = fast.states(draws)
    for c, d in enumerate(draws):
        alone = fast.states([d])[0]
        torch.testing.assert_close(whole[c, : len(d.seeds), : d.count], alone[:, : d.count], atol=1e-8, rtol=1e-8)


@pytest.mark.usefixtures("exact")
def test_several_steps_and_a_resumed_run_follow_the_reference(data, monkeypatch, tmp_path):
    monkeypatch.setattr(train, "SAVE_EVERY", 2)
    slow, fast = pair(data)
    slow.fit(lambda _: None)
    fast.fit(lambda _: None, save=lambda s: torch.save(s, tmp_path / f"{s['step']}.pt"))
    start = pair(data)[0].learned()
    a, b = slow.learned(), fast.learned()
    moved = torch.cat([(a[k] - start[k]).flatten() for k in a])
    gap = torch.cat([(a[k] - b[k]).flatten() for k in a])
    assert gap.norm() < 1e-4 * moved.norm()
    _, again = pair(data)
    again.fit(lambda _: None, resume=torch.load(tmp_path / "2.pt", weights_only=True))
    assert all(torch.equal(x, y) for x, y in zip(again.learned().values(), b.values(), strict=True))


@pytest.mark.usefixtures("exact")
def test_evaluation_and_saved_states_are_interchangeable(data):
    slow, fast = pair(data)
    assert slow.learned().keys() == fast.learned().keys()
    for switch in (nullcontext, lambda: fast.without_adapter()):
        with switch():
            fast.draw("a")
    torch.testing.assert_close(slow.draw("a"), fast.draw("a"))


def test_half_precision_adapter_shares_float32_parameters_and_stays_close():
    g = torch.Generator().manual_seed(0)
    base = torch.nn.Linear(64, 48, bias=False).requires_grad_(False)
    plain = LowRank(base, 8)
    with torch.no_grad():
        plain.up.copy_(torch.randn(48, 8, generator=g))
    half, x, found = PrecisionLowRank(plain, torch.bfloat16), torch.randn(5, 64, generator=g), []
    assert half.up is plain.up and half.down is plain.down and half.state_dict().keys() == plain.state_dict().keys()
    assert torch.equal(half(x), base(x)), "it starts switched off"
    for layer in (plain, half):
        layer.active = True
        inputs = x.clone().requires_grad_()
        out = layer(inputs)
        found.append([out, *torch.autograd.grad(out.square().sum(), [inputs, plain.up, plain.down])])
    for a, b in zip(*found, strict=True):
        assert b.dtype == torch.float32 and 0 < (a - b).norm() < 0.02 * a.norm()


def test_recomputing_the_fusion_changes_nothing(data):
    encoder, rows = data
    found = []
    for keep in (False, True):
        trainer = FastTrainer(train.Settings(**SETTINGS), single(encoder), rows, Options(checkpoint=keep))
        found.append([trainer.accumulate(torch.Generator().manual_seed(1)), *gradients(trainer).values()])
    assert found[0][0] == found[1][0] and all(torch.equal(a, b) for a, b in zip(found[0][1:], found[1][1:]))


def test_every_adapter_changes_precision(data):
    encoder, rows = data
    fast = FastTrainer(train.Settings(**SETTINGS), single(encoder), rows, Options(adapter_dtype="bfloat16", fused_optimizer=True))
    assert len(fast.module.adapters) == 35 * 7 and all(isinstance(a, PrecisionLowRank) for a in fast.module.adapters)
    used = [m for m in fast.encoder.model.modules() if isinstance(m, LowRank)]
    assert {id(m) for m in used} == {id(a) for a in fast.module.adapters}


@pytest.mark.usefixtures("exact")
def test_frozen_weights_and_prompt_caches_do_not_change(data):
    _, fast = pair(data)
    digest = lambda: train.gradients.digest(fast.encoder.model) + train.gradients.digest(fast.encoder.fusion)  # noqa: E731
    before = digest()
    fast.accumulate(torch.Generator().manual_seed(3))
    caches = {w: c.clone() for w, c in fast.prompts.items()}
    fast.fit(lambda _: None)
    assert digest() == before and not any(a.active for a in fast.module.adapters)
    assert caches and all(torch.equal(fast.prompts[w], old) for w, old in caches.items())
    remove_adapters(fast.encoder.model)
    assert not any(isinstance(m, LowRank) for m in fast.encoder.model.modules())


@pytest.mark.parametrize("solver", ["scipy", "python"])
def test_solver_is_exact_with_ties_and_repeated_targets(solver):
    if solver == "scipy":
        pytest.importorskip("scipy")
    for seed, (targets, repeats) in product(range(20), [(1, 4), (3, 2), (6, 1), (4, 8)]):
        g = np.random.default_rng(seed)
        smooth = g.random((targets * repeats, targets)).astype(np.float32)
        for cost in (smooth, np.round(smooth, 1), np.zeros_like(smooth)):
            chosen, rows = solve(cost, solver), np.arange(len(cost))
            assert (np.bincount(chosen, minlength=targets) == repeats).all()
            best = np.tile(cost.astype(float), (1, repeats))
            assert cost[rows, chosen].sum(dtype=float) == pytest.approx(best[rows, lowest_cost_columns(best)].sum(), abs=1e-6)
        # Without ties the solution is unique, so both solvers must return the same targets.
        assert (solve(smooth, solver) == solve(smooth, "python")).all()
    for bad in (np.zeros((5, 4)), np.full((4, 4), np.nan)):
        with pytest.raises(ValueError):
            solve(bad, solver)


def test_options_are_checked():
    for bad in (dict(together=0), dict(compile="default"), dict(solver="greedy")):
        with pytest.raises(ValueError):
            Options(**bad)


@pytest.mark.parametrize("whole", [False, True])
def test_compiled_path_reads_new_prompts_and_new_weights(data, whole):
    """A graph must not keep the prompt, the seeds or the adapter of its first call."""
    torch.compiler.reset()
    counters.clear()
    encoder, rows = data
    s, options = train.Settings(**{**SETTINGS, "rank": 1}), Options(together=5, static=True)
    plain, compiled = (FastTrainer(s, single(encoder), rows, o) for o in (options, replace(options, compile="default", whole=whole)))
    found = {}
    for sign in (1, -1):
        for t in (plain, compiled):
            g = torch.Generator().manual_seed(5)
            with torch.no_grad():
                for a in t.module.adapters:
                    a.up.copy_(sign * 0.02 * torch.randn(a.up.shape, generator=g))
            for batch in (1, 2):
                t.module.zero_grad(set_to_none=True)
                loss = t.accumulate(torch.Generator().manual_seed(batch))
                found[t is compiled, sign, batch] = loss, torch.cat([p.grad.flatten() for p in t.module.trainable().values()])
    # One graph for the path, or one for all layers and one for the fusion. More would mean a recompilation.
    assert counters["stats"]["unique_graphs"] == (1 if whole else 2)
    # Random models amplify float32 rounding. A stale input would give the values of another case.
    for sign, batch in product((1, -1), (1, 2)):
        (x, a), (y, b) = found[False, sign, batch], found[True, sign, batch]
        assert x == pytest.approx(y, abs=1e-4) and (a - b).norm() < 0.03 * a.norm()
        for other in product((1, -1), (1, 2)):
            if other != (sign, batch):
                assert (a - found[True, *other][1]).norm() > 0.3 * a.norm()


# Benchmark

def test_campaign_reports_every_variant_and_leaves_the_encoder_clean(data, monkeypatch, tmp_path):
    encoder, rows = data
    encoder, s = single(encoder), train.Settings(**{**SETTINGS, "rank": 1, "categories": 3})
    saved = {}
    train.Trainer(replace(s, steps=2), encoder, rows).fit(lambda _: None, save=saved.update)
    remove_adapters(encoder.model)
    monkeypatch.setattr(benchmark, "BATCHES", (11,))
    monkeypatch.setattr(benchmark, "scaling", lambda *_: {})
    monkeypatch.setitem(benchmark.VARIANTS, "broken", Options(together=2, attention="NO_SUCH_BACKEND"))
    run = lambda: benchmark.campaign(s, encoder, rows, saved, tmp_path, ["reference", "together-8", "broken"], 1, 1, 2, 0.1, log=lambda _: None)  # noqa: E731
    found = run()
    assert found["frozen_unchanged"] and not any(isinstance(m, LowRank) for m in encoder.model.modules())
    reference, fast = found["variants"]["reference"], found["variants"]["together-8"]
    assert reference["compare"]["fixed"]["cost"] == 0 and reference["compare"]["free"]["cosine_update"] == pytest.approx(1)
    assert reference["movement"]["relative_distance"] == 0 and fast["movement"]["cosine"] > 0.5
    assert {"forward", "assignment", "backward"} == set(fast["stages"]) == set(reference["stages"])
    assert reference["trace"]["operations"] > 2 * fast["trace"]["operations"] > 0 and reference["flops"] > 0
    assert found["variants"]["broken"]["error"]["type"] == "AttributeError"
    assert {"combined", "combined-half-adapter"} <= found["variants"].keys() and found["fastest_validated"]
    before = found["variants"]["together-8"]["seconds_per_step"]
    assert run()["variants"]["together-8"]["seconds_per_step"] == before, "finished variants are kept"


@pytest.mark.parametrize("fused", [False, True])
def test_a_saved_optimizer_continues_in_every_implementation(data, fused):
    encoder, rows = data
    trainer = FastTrainer(train.Settings(**SETTINGS), single(encoder), rows, Options(fused_optimizer=fused))
    saved = {}
    trainer.fit(lambda _: None, save=saved.update)
    made = benchmark.optimizer_for(trainer, saved)
    assert all(bool(g["fused"]) is fused for g in made.param_groups)
    assert all(int(state["step"]) == SETTINGS["steps"] for state in made.state.values())
    trainer.accumulate(torch.Generator().manual_seed(1))
    benchmark.take_step(trainer, made)


def test_combination_takes_only_validated_gains():
    row = lambda seconds, failures=(): {"seconds_per_step": seconds, "failures": list(failures)}  # noqa: E731
    found = {"together-8": row(1.0), "together-4": row(1.5), "static-8": row(1.1), "static-8-cudnn": row(0.9),
             "static-8-efficient": row(0.5, ["wrong"]), "compiled-8": row(0.8), "compiled-8-graphs": {"error": {}},
             "together-8-fused-optimizer": row(0.99), "together-8-half-adapter": row(0.1)}  # fmt: skip
    assert benchmark.combine(found) == Options(together=8, static=True, attention="CUDNN_ATTENTION", compile="default")
    assert benchmark.combine({**found, "static-8-cudnn": row(1.2), "compiled-8": row(1.3)}) == Options(together=8)
    failed = {**found, "together-8": row(1.0, ["wrong"]), "static-8-cudnn": row(1.09)}
    assert benchmark.combine(failed) == Options(together=8, static=True, compile="default"), "the fixed shape is judged for itself"


def test_watching_does_not_change_the_reference(data):
    encoder, rows = data
    trainer = train.Trainer(train.Settings(**SETTINGS), single(encoder), rows)
    plain = trainer.accumulate(torch.Generator().manual_seed(1)), gradients(trainer)
    trainer.module.zero_grad(set_to_none=True)
    original = train.assignment_loss
    with benchmark.watched(trainer) as seen:
        again = trainer.accumulate(torch.Generator().manual_seed(1)), gradients(trainer)
    assert plain[0] == again[0] and all(torch.equal(plain[1][k], again[1][k]) for k in plain[1])
    assert len(seen) == SETTINGS["categories"] and train.assignment_loss is original and "slots" not in vars(trainer)


def test_gate_rejects_a_wrong_gradient_and_accepts_rounding():
    usual = {"fixed": {"loss": 1e-4, "cost": 1e-3, "gradient_inputs": 0.02, "cosine_inputs": 0.9998}, "free": {"equal_assignments": 0.97}}
    changed = lambda equal=0.96, **new: {"fixed": {**usual["fixed"], **new}, "free": {"equal_assignments": equal}}  # noqa: E731
    assert benchmark.gate(changed(cost=2e-3), usual, usual) == []
    for bad in (dict(gradient_inputs=0.1), dict(cosine_inputs=0.9), dict(cost=1e-2), dict(loss=1e-2), dict(equal=0.8)):
        assert len(benchmark.gate(changed(**bad), usual, usual)) == 1, bad


def test_trace_summary():
    kernel = lambda ts, dur, name="k": {"cat": "kernel", "ts": ts, "dur": dur, "name": name}  # noqa: E731
    found = benchmark.read_trace([kernel(0, 10), kernel(5, 10), kernel(80, 20), {"cat": "gpu_memcpy", "ts": 30, "dur": 5, "name": "DtoH", "args": {"bytes": 64}},
                                  {"cat": "cuda_runtime", "ts": 0, "dur": 7, "name": "cudaStreamSynchronize"}, {"ph": "M", "name": "process"}])
    assert found["kernels"] == 3 and found["waits"] == 1 and found["copied_bytes"] == {"DtoH": 64}
    assert found["gpu_idle_share"] == pytest.approx(0.6) and found["wait_seconds"] == pytest.approx(7e-6)


def test_environment_record_holds_no_path(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["benchmark", "environment", "--out", str(tmp_path / "new")])
    assert benchmark.main() == 0
    text = (tmp_path / "new" / "environment.json").read_text()
    found = json.loads(text)
    assert found["torch"] == torch.__version__ and found["precision"]["tf32_matmul"] is False
    assert str(tmp_path) not in text and "/home/" not in text
