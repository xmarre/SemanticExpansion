"""Contract tests on tiny randomly initialised models. They show that the tools do what they claim, not that Krea 2
responds in any particular way."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from semantic_expansion import records
from semantic_expansion.backends import krea2 as k2
from semantic_expansion.interventions import amplify, attention, checks, compile, components, design, geometry, namespace, probe, recheck, run, score
from semantic_expansion.interventions.rows import PromptRows, plan_rows, stack_plans
from semantic_expansion.interventions.session import AttentionCut, Capture, Session, Site, StateEdit, donor_lookup
from semantic_expansion.interventions.values import row_writer, tap_permutation
from tests.test_krea2_backend import TINY

PAIR = design.Pair("plants.heliconia", "tropical plants", "a heliconia", "a bicycle", "a plant")
CONFIG = k2.SamplingConfig(steps=3, guidance=0.0, mu=1.15, width=64, height=64)
GUIDED = replace(CONFIG, guidance=2.0)
VOCAB: dict[str, int] = {}


class Tokenizer:
    """One token for each word or comma."""

    def __call__(self, text):
        ids = [VOCAB.setdefault(w, len(VOCAB)) for w in text.replace(",", " ,").split()]
        return type("Encoding", (), {"input_ids": ids})


CHECK_CONTRACT = run.check_contract


@pytest.fixture(autouse=True)
def plans_without_contract(monkeypatch):
    """Let the tests use small plans. ``test_new_plans_need_the_current_contract`` tests the check itself."""
    monkeypatch.setattr(run, "check_contract", lambda path: None)


@pytest.fixture(scope="module")
def transformer():
    from diffusers import Krea2Transformer2DModel

    torch.manual_seed(0)
    model = Krea2Transformer2DModel(**{**TINY, "num_layers": 4}).eval()
    # The modulation tables start at zero, which would make every block nearly inactive.
    for parameter in model.parameters():
        if parameter.abs().max() == 0:
            torch.nn.init.normal_(parameter, std=0.5)
    return model


rows_of = run.token_reader(Tokenizer())


def encode(texts):
    """A causal encoder: the state of a token depends on it and on earlier tokens."""
    table = torch.randn(200, 3, 8, generator=torch.Generator().manual_seed(9))
    embeds, masks = torch.zeros(len(texts), 512, 3, 8), []
    for i, text in enumerate(texts):
        context = next((c for c in ("a library", PAIR.generic) if c in text), text)
        rows = rows_of(context, text)
        ids = [*Tokenizer()(text).input_ids, 190, 191, 192, 193, 194]
        state = torch.zeros(3, 8)
        for row, token in zip(sorted(row for group in ("category", "name", "suffix") for row in rows.rows(group)), ids):
            state = torch.tanh(0.7 * state + table[token])
            embeds[i, row] = state
        embeds[i, ~rows.mask()] = 7.0
        masks.append(rows.mask())
    return k2.TextConditioning(embeds, torch.stack(masks))


UNCOND = encode([PAIR.generic + ", x"])
ROWS = {role: rows_of(PAIR.generic, PAIR.text(role)) for role in PAIR.prompt_ids}


def sample(transformer, text, seeds=(1, 2), config=CONFIG):
    noise = k2.initial_noise(seeds, config, torch.float32, "cpu")
    return k2.denoise(transformer, noise, config.sigmas(), config, encode([text] * len(seeds)), UNCOND)


def edited(transformer, record, seeds=(1, 2), config=CONFIG):
    texts = [record["parameters"]["recipient_text"]] * len(seeds)
    return compile.denoise_with(
        record, transformer, encode, rows_of, texts, list(seeds), config, UNCOND, torch.float32, "cpu"
    )


def swap(site, recipient, donor, groups, **fields):
    return design.state_record(PAIR, ROWS, site, recipient, donor, groups, claim="none", role="control", **fields)


ALL_SITES = ["taps", "fusion.layerwise.0", "fusion.layerwise.1", "fusion.projector", "fusion.refiner.0",
             "fusion.refiner.1", "text_in", "block.00.text", "block.03.text"]  # fmt: skip


@pytest.mark.parametrize("config", [CONFIG, GUIDED], ids=["unguided", "guided"])
@pytest.mark.parametrize("site", ALL_SITES)
def test_identity_swap_is_exact_at_every_site(transformer, site, config):
    record = swap(site, "generic", "generic", ("category", "suffix"))
    assert torch.equal(edited(transformer, record, config=config), sample(transformer, PAIR.generic, config=config))


@pytest.mark.parametrize("site", ["taps", "fusion.layerwise.1", "fusion.projector", "fusion.refiner.0", "text_in"])
def test_full_replacement_before_block_0_reproduces_the_donor(transformer, site):
    record = swap(site, "generic", "name", ("all",))
    expected = sample(transformer, PAIR.text("name"), config=GUIDED)
    torch.testing.assert_close(edited(transformer, record, config=GUIDED), expected)
    assert not torch.allclose(expected, sample(transformer, PAIR.generic, config=GUIDED), atol=1e-4)


@pytest.mark.parametrize("site", ["taps", "fusion.refiner.0", "text_in", "block.01.text"])
def test_all_groups_together_equal_full_replacement(transformer, site):
    parts = edited(transformer, swap(site, "generic", "name", ("category", "name", "suffix")))
    torch.testing.assert_close(parts, edited(transformer, swap(site, "generic", "name", ("all",))))


def test_sufficiency_and_necessity_are_the_same_cell_seen_from_both_runs(transformer):
    add_name = edited(transformer, swap("taps", "generic", "name", ("name",)))
    lose_suffix = edited(transformer, swap("taps", "name", "generic", ("suffix",)))
    torch.testing.assert_close(add_name, lose_suffix)
    add_suffix = edited(transformer, swap("taps", "generic", "name", ("suffix",)))
    torch.testing.assert_close(add_suffix, edited(transformer, swap("taps", "name", "generic", ("name",))))
    assert not torch.allclose(add_name, add_suffix, atol=1e-4)


def test_category_swap_is_a_null_only_before_text_tokens_mix(transformer):
    generic = sample(transformer, PAIR.generic)
    for site in ("taps", "fusion.projector"):
        assert torch.equal(edited(transformer, swap(site, "generic", "name", ("category",))), generic)
    assert not torch.allclose(edited(transformer, swap("text_in", "generic", "name", ("category",))), generic, atol=1e-4)


def test_swaps_are_equal_at_sites_that_treat_tokens_separately(transformer):
    for sites in (["taps", "fusion.layerwise.0", "fusion.layerwise.1", "fusion.projector"], ["fusion.refiner.1", "text_in"]):
        first, *others = [edited(transformer, swap(s, "generic", "name", ("suffix",))) for s in sites]
        for other in others:
            torch.testing.assert_close(first, other)


def test_text_order_and_padding_do_not_matter_after_the_encoder(transformer):
    cond = encode([PAIR.text("name")])
    noise = k2.initial_noise([1], CONFIG, torch.float32, "cpu")
    order = torch.randperm(512, generator=torch.Generator().manual_seed(3))
    trimmed = k2.TextConditioning(cond.embeds[:, cond.mask[0]], cond.mask[:, cond.mask[0]])
    shuffled = k2.TextConditioning(cond.embeds[:, order], cond.mask[:, order])
    expected = k2.denoise(transformer, noise, CONFIG.sigmas(), CONFIG, cond)
    for other in (trimmed, shuffled):
        torch.testing.assert_close(k2.denoise(transformer, noise, CONFIG.sigmas(), CONFIG, other), expected, rtol=1e-4, atol=1e-5)


def test_text_states_depend_on_the_seed_only_after_block_0(transformer):
    cond = encode([PAIR.generic] * 2)
    names = ["taps", "text_in", "block.00.text"]
    with Session(transformer, cond, captures=[Capture(n) for n in names]) as session:
        k2.denoise(session, k2.initial_noise([1, 2], CONFIG, torch.float32, "cpu"), CONFIG.sigmas(), CONFIG, cond)
    valid = cond.mask[0]
    for name in names:
        first, second = session.states[name, "cond", 0][:, valid]
        assert torch.allclose(first, second, atol=1e-6) == (name != "block.00.text")
        steps_equal = torch.equal(session.states[name, "cond", 0][:, valid], session.states[name, "cond", 2][:, valid])
        assert steps_equal == (name != "block.00.text")


def test_edit_changes_only_its_steps_and_branch(transformer):
    cond, seen = encode([PAIR.generic]), []

    def change(state, context):
        seen.append((context.branch, context.step))
        return state + 1

    noise = k2.initial_noise([1], GUIDED, torch.float32, "cpu")
    with Session(transformer, cond, UNCOND, edits=[StateEdit("text_in", change, steps=frozenset({1}))]) as session:
        k2.denoise(session, noise, GUIDED.sigmas(), GUIDED, cond, UNCOND)
    assert seen == [("cond", 1)]


def test_hooks_are_removed_and_do_not_affect_other_callers(transformer):
    def hooks():
        return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in transformer.modules())

    cond = encode([PAIR.generic])
    noise = k2.initial_noise([1], CONFIG, torch.float32, "cpu")
    plain = k2.denoise(transformer, noise, CONFIG.sigmas(), CONFIG, cond)
    edit = StateEdit("block.01.text", lambda s, c: s + 1, mask=cond.mask)
    with Session(transformer, cond, edits=[edit]) as outer:
        assert hooks() > 0
        assert torch.equal(k2.denoise(transformer, noise, CONFIG.sigmas(), CONFIG, cond), plain)
        with Session(transformer, cond) as inner:
            assert torch.equal(k2.denoise(inner, noise, CONFIG.sigmas(), CONFIG, cond), plain)
        assert not torch.allclose(k2.denoise(outer, noise, CONFIG.sigmas(), CONFIG, cond), plain)
    assert hooks() == 0

    def fail(state, context):
        raise RuntimeError("edit failed")

    with pytest.raises(RuntimeError, match="edit failed"), Session(transformer, cond, edits=[StateEdit("taps", fail)]) as s:
        k2.denoise(s, noise, CONFIG.sigmas(), CONFIG, cond)
    with pytest.raises(ValueError, match="no transformer blocks"):
        Session(transformer, cond, edits=[edit], cuts=[AttentionCut((9,), "text", "image")]).__enter__()
    assert hooks() == 0
    assert torch.equal(k2.denoise(transformer, noise, CONFIG.sigmas(), CONFIG, cond), plain)


def test_session_rejects_misuse(transformer):
    cond, other = encode([PAIR.generic]), encode([PAIR.generic])
    noise = k2.initial_noise([1], CONFIG, torch.float32, "cpu")
    with Session(transformer, cond) as session:
        with pytest.raises(RuntimeError, match="neither"):
            k2.denoise(session, noise, CONFIG.sigmas(), CONFIG, other)
        k2.denoise(session, noise, CONFIG.sigmas(), CONFIG, cond)
        with pytest.raises(RuntimeError, match="new trajectory"):
            k2.denoise(session, noise, CONFIG.sigmas(), CONFIG, cond)
    with pytest.raises(RuntimeError, match="with block"):
        session(encoder_hidden_states=cond.embeds, timestep=torch.ones(1))
    with pytest.raises(RuntimeError, match="only once"):
        session.__enter__()
    bad = StateEdit("text_in", lambda s, c: s.double())
    with pytest.raises(ValueError, match="float64"), Session(transformer, cond, edits=[bad]) as session:
        k2.denoise(session, noise, CONFIG.sigmas(), CONFIG, cond)


def test_cut_of_text_from_image_keeps_text_independent_of_the_seed(transformer):
    cond = encode([PAIR.generic] * 2)
    noise = k2.initial_noise([1, 2], CONFIG, torch.float32, "cpu")
    site = "block.03.text"
    cut = AttentionCut((0, 1, 2, 3), "text", "image")
    with Session(transformer, cond, cuts=[cut], captures=[Capture(site)]) as session:
        latents = k2.denoise(session, noise, CONFIG.sigmas(), CONFIG, cond)
    first, second = session.states[site, "cond", 0][:, cond.mask[0]]
    torch.testing.assert_close(first, second)
    assert latents.isfinite().all()
    assert not torch.allclose(latents, sample(transformer, PAIR.generic), atol=1e-4)


def test_cut_of_every_text_key_removes_the_prompt_from_the_image(transformer):
    def output(text):
        cond = encode([text])
        cut = AttentionCut((0, 1, 2, 3), "image", cond.mask)
        with Session(transformer, cond, cuts=[cut]) as session:
            return k2.denoise(session, k2.initial_noise([1], CONFIG, torch.float32, "cpu"), CONFIG.sigmas(), CONFIG, cond)

    torch.testing.assert_close(output(PAIR.generic), output(PAIR.text("name")))


def test_same_prompt_donor_moves_states_between_seeds(transformer):
    record = swap("block.01.text", "generic", "generic", ("category", "suffix"), donor_seed_offset=5)
    changed, plain = edited(transformer, record), sample(transformer, PAIR.generic)
    assert not torch.allclose(changed, plain, atol=1e-5)
    assert record["held_fixed"]["model_state"] == "differs" and record["held_fixed"]["token_count"] == "matched"
    with pytest.raises(ValueError, match="does not depend on the seed"):
        swap("text_in", "generic", "generic", ("suffix",), donor_seed_offset=5)


def test_row_plan_handles_unequal_counts():
    generic, long, short = PromptRows("g", 2, 0), PromptRows("g, a b c", 2, 4), PromptRows("g, a", 2, 2)
    added = plan_rows(generic, long, ("name",))
    assert added.select.nonzero().flatten().tolist() == [2, 3, 4, 5] == added.added.nonzero().flatten().tolist()
    assert added.mask.sum() == long.count
    replaced = plan_rows(long, short, ("name",))
    assert replaced.select.nonzero().flatten().tolist() == [2, 3] and replaced.mask.sum() == short.count
    assert not replaced.added.any()
    removed = plan_rows(long, generic, ("name",))
    assert not removed.select.any() and torch.equal(removed.mask, generic.mask())
    with pytest.raises(ValueError, match="category"):
        plan_rows(generic, PromptRows("h", 3, 0), ("category",))
    with pytest.raises(ValueError, match="does not fit"):
        PromptRows("g", 500, 20)


def test_values(transformer):
    plan = stack_plans([plan_rows(ROWS["generic"], ROWS["name"], ("suffix",))] * 2)
    state, donor = torch.randn(2, 512, 3, 8), torch.randn(2, 512, 3, 8)
    context = None

    def write(**options):
        return row_writer(plan, lambda _: donor, **options)(state, context)

    keep = ~plan.select[0]
    for options in ({}, {"strength": 0.3}, {"mode": "random"}, {"mode": "tap_permuted"}, {"taps": [1]}):
        assert torch.equal(write(**options)[:, keep], state[:, keep])
    assert torch.equal(write()[:, -5:], donor[:, -5:])
    torch.testing.assert_close(write(strength=0.3)[:, -5:], state[:, -5:] + 0.3 * (donor - state)[:, -5:])
    noise = (write(mode="random") - state)[:, -5:]
    torch.testing.assert_close(noise.norm(dim=-1), (donor - state)[:, -5:].norm(dim=-1))
    assert torch.equal(write(taps=[1])[:, -5:, [0, 2]], state[:, -5:, [0, 2]])
    assert sorted(tap_permutation(12, 0).tolist()) == list(range(12))
    assert not (tap_permutation(12, 0) == torch.arange(12)).any()
    adding = stack_plans([plan_rows(ROWS["generic"], ROWS["name"], ("name",))] * 2)
    for options in ({"strength": 0.5}, {"taps": [0]}):
        with pytest.raises(ValueError, match="no recipient state"):
            row_writer(adding, lambda _: donor, **options)
    filled = row_writer(adding, lambda _: donor, mode="random")(state, context)
    torch.testing.assert_close(filled[:, 2:5].norm(dim=-1), donor[:, 2:5].norm(dim=-1))


def test_bfloat16_swap_copies_the_donor_exactly():
    plan = stack_plans([plan_rows(ROWS["generic"], ROWS["name"], ("suffix",))])
    state, donor = (torch.randn(1, 512, 8).to(torch.bfloat16) for _ in range(2))
    out = row_writer(plan, lambda _: donor)(state, None)
    assert out.dtype == torch.bfloat16 and torch.equal(out[:, -5:], donor[:, -5:])


def test_random_donor_draw_is_separate_from_noise_and_batching(transformer):
    names = ["a heliconia", "a banana tree", "a fern"]
    mean, random = design.mixture(PAIR, ROWS, "taps", names, semantic_seed=4)
    assert mean["randomness"]["type"] == "deterministic" and random["randomness"]["type"] == "stochastic"
    seeds = [1, 2, 3, 4]
    together = edited(transformer, random, seeds)
    for i, seed in enumerate(seeds):
        name = names[compile.donor_index(4, seed, 3)]
        single = {**random, "parameters": {**random["parameters"], "donor_texts": [f"{PAIR.generic}, {name}"], "donor_draw": "single"}}
        torch.testing.assert_close(together[i : i + 1], edited(transformer, single, [seed]), rtol=1e-4, atol=1e-5)
    assert len({compile.donor_index(4, s, 3) for s in range(20)}) == 3
    assert edited(transformer, mean, seeds).isfinite().all()


@pytest.mark.parametrize("site", ["taps", "text_in", "block.01.text"])
def test_factorial_records_are_complete_and_runnable(transformer, site):
    found = design.factorial(PAIR, ROWS, site)
    ids = {r["intervention_id"] for r in found}
    assert len(ids) == len(found)
    for record in found:
        assert all(c["intervention_id"] in ids for c in record["controls"])
        assert (record["role"] == "treatment") == (record["claim"] != "none")
        assert edited(transformer, record, [1]).isfinite().all()
    claims = [r["claim"] for r in found if r["role"] == "treatment"]
    groups = len(design.separable_groups(Site.parse(site)))
    assert claims.count("necessity") == groups
    assert claims.count("sufficiency") == groups + (site.startswith("block"))


def test_cut_records_run(transformer):
    for record in design.cuts(PAIR, blocks=4):
        assert edited(transformer, record, [1]).isfinite().all()


def test_unequal_control_tokens_are_rejected():
    rows = {**ROWS, "filler": rows_of(PAIR.generic, PAIR.generic + ", a lush green plant")}
    with pytest.raises(records.RecordError, match="equal token counts"):
        design.factorial(PAIR, rows, "taps")


def test_prompt_rows_reject_other_forms():
    with pytest.raises(ValueError, match="start with"):
        rows_of(PAIR.generic, "a heliconia, tropical plants")


def test_checks_pass_on_a_working_model_and_find_a_broken_one(transformer):
    result = checks.run_checks(transformer, encode, rows_of, PAIR, CONFIG, torch.float32, "cpu")
    assert checks.failures(result) == []

    def bidirectional(texts):
        cond = encode(texts)
        return k2.TextConditioning(cond.embeds + 0.1 * cond.embeds[:, -5:].mean(1, keepdim=True), cond.mask)

    failed = checks.failures(checks.run_checks(transformer, bidirectional, rows_of, PAIR, CONFIG, torch.float32, "cpu"))
    assert "encoder_category_rows" in failed and "name_and_suffix.taps" in failed


def test_probe_finds_signal_and_accepts_noise():
    rng = np.random.default_rng(0)
    labels = np.repeat(["a", "b", "c"], 20)
    noise = rng.normal(size=(60, 300))
    signal = noise + 1.5 * np.eye(3)[np.repeat([0, 1, 2], 20)] @ rng.normal(size=(3, 300))
    found = probe.predict(signal, labels, permutations=200)
    assert found["balanced_accuracy"] > 0.9 and found["p_value"] < 0.01
    assert probe.predict(noise, labels, permutations=200)["p_value"] > 0.05
    few = probe.predict(signal[:23], labels[:23])
    assert few["balanced_accuracy"] is None and few["dropped"] == {"b": 3}
    assert probe.predict(signal, labels, groups=np.arange(60) // 4)["p_value"] is None


def test_probe_left_out_prediction_matches_refitting():
    rng = np.random.default_rng(1)
    x, y, groups = rng.normal(size=(12, 5)), rng.normal(size=(12, 1)), np.arange(12) // 3
    y = np.abs(y)
    actual = probe._held_out_scores(x, y, groups, 1.0)(y)
    for g in range(4):
        out, rest = groups == g, groups != g
        z = (x - x[rest].mean(0)) / x[rest].std(0)
        kernel = z @ z.T
        kernel = kernel / (np.trace(kernel[np.ix_(rest, rest)]) / rest.sum()) + 100.0
        weights = np.linalg.solve(kernel[np.ix_(rest, rest)] + np.eye(rest.sum()), y[rest] / y[rest].sum(0))
        np.testing.assert_allclose(actual[out], kernel[np.ix_(out, rest)] @ weights, atol=1e-6)
    with pytest.raises(ValueError, match="two groups"):
        probe._held_out_scores(x, y, np.zeros(12), 1.0)


def test_probe_prediction_uses_only_training_samples():
    rng = np.random.default_rng(2)
    x, y, groups = rng.normal(size=(12, 5)), np.eye(3)[np.arange(12) % 3], np.arange(12) // 3
    before = probe._held_out_scores(x, y, groups, 1.0)(y)
    # Another image of the left-out group and its label must not change the prediction for its neighbor.
    x[1], y[1] = 1e3 * rng.normal(size=5), [1, 0, 0]
    after = probe._held_out_scores(x, y, groups, 1.0)(y)
    np.testing.assert_allclose(after[[0, 2]], before[[0, 2]], rtol=1e-9)
    assert not np.allclose(after[3:], before[3:])


def test_probe_storage_keeps_large_values(tmp_path):
    states = {("block.00.text", "cond", 0): torch.tensor([[[1.0, 2.0]], [[1e6, 2.0]]])}
    for index, dtype in ((0, np.float16), (1, np.float32)):
        probe.save(states, tmp_path / f"{index}.npz", index)
        stored = np.load(tmp_path / f"{index}.npz")["block.00.text@0"]
        assert stored.dtype == dtype and np.array_equal(stored, states["block.00.text", "cond", 0][index].numpy())


def test_image_pooling_keeps_position():
    state = torch.zeros(1, 64, 2)
    state[0, :4] = 1.0
    pooled = probe.pool_image(state)
    assert pooled.shape == (1, 16, 2) and pooled[0, :2].min() > 0 and pooled[0, 2:].max() == 0


def write_plan(tmp_path, **changes):
    row = {"hierarchy_id": "tropical-plants", "concept_id": "tropical-plants.heliconia",
           "unrelated": "a rusty old bicycle", "filler": "a lush green leafy plant"}  # fmt: skip
    plan = {"pairs": [{**row, **changes}], "sites": ["taps"], "seeds": 2, "evidence": []}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path


def test_plan_rejects_withheld_and_leaking_names(tmp_path):
    root = run.Path(run.__file__).resolve().parents[2]
    hierarchies = run.load_hierarchies(root / "concepts", ["development"])
    _, pairs = run.load_plan(write_plan(tmp_path), hierarchies)
    assert pairs[0][0].name == "a Heliconia plant"
    assert run.prompt_records(*pairs[0])["name"]["named_concepts"] == ["tropical-plants.heliconia"]
    with pytest.raises(records.RecordError, match="withheld"):
        run.load_plan(write_plan(tmp_path, concept_id="tropical-plants.caladium"), hierarchies)
    with pytest.raises(records.RecordError, match="filler text names"):
        run.load_plan(write_plan(tmp_path, filler="a banana plant"), hierarchies)


def test_execute_writes_resumable_run_records(transformer, tmp_path):
    from types import SimpleNamespace

    from PIL import Image

    hierarchies = run.load_hierarchies(run.Path(run.__file__).resolve().parents[2] / "concepts", ["development"])
    _, [(pair, hierarchy)] = run.load_plan(write_plan(tmp_path), hierarchies)
    prompts = run.prompt_records(pair, hierarchy)
    rows = {role: PromptRows(pair.text(role), 3, 0 if role == "generic" else 6, name_first=role == "name_first") for role in pair.prompt_ids}
    component = {"name": "x", "source": "x", "sha256": None, "precision": "f32", "compute_dtype": "float32"}
    calls = []

    class Sampler:
        record = design.factorial(pair, rows, "taps")[0]

        def __call__(self, texts, seeds):
            calls.append((tuple(texts), tuple(seeds)))
            return [Image.new("RGB", (8, 8)) for _ in seeds]

        def manifest_for(self, experiment_id, run_id, seeds, root):
            return {
                "schema_version": "1.0", "run_id": run_id, "experiment_id": experiment_id,
                "created_at": "2026-01-01T00:00:00+00:00", "code_commit": "0" * 40,
                "model": {"family": "krea2", "variant": "turbo", "transformer": component, "text_encoder": component,
                          "vae": component, "adapters": []},
                "sampling": {"sampler": "euler", "scheduler": "x", "steps": 1, "width": 8, "height": 8,
                             "guidance": {"value": 0, "convention": "cond_plus_g_diff", "standard_cfg_scale": 1},
                             "native_config": False, "justification": "test"},
                "runtime": {"engine": "x", "engine_version": "x", "torch": "x", "device": "cpu", "noise_device": "cpu",
                            "noise_dtype": "float32"},
                "seeds": list(seeds), "intervention_id": self.record["intervention_id"],
            }  # fmt: skip

    args = SimpleNamespace(runs=tmp_path / "runs", results=tmp_path / "results", batch_size=2)
    sampler = Sampler()
    for _ in range(2):
        run.execute(sampler, run.EXPERIMENT_ID, "r", [prompts["generic"]], [0, 1, 2], args, tmp_path)
    assert calls == [((pair.generic,) * 2, (0, 1)), ((pair.generic,), (2,))]
    assert records.load("intervention", args.results / run.EXPERIMENT_ID / "r" / "intervention.json") == [sampler.record]
    identity = sampler.record["intervention_id"]
    prefix = run.run_prefix({}, "turbo")
    for run_id in (f"{prefix}.{pair.pair_id}.reference", f"{prefix}.{identity}"):
        run.execute(sampler, run.EXPERIMENT_ID, run_id, [prompts["generic"]], [0, 1], args, tmp_path)
    with Image.open(run.comparison_sheet(args.runs, prefix, pair.pair_id, [identity], columns=2, thumb=8)) as sheet:
        assert sheet.size == (16, 56)
    sampler.record = design.factorial(pair, rows, "taps")[1]
    with pytest.raises(records.RecordError, match="different intervention"):
        run.execute(sampler, run.EXPERIMENT_ID, "r", [prompts["generic"]], [0, 1, 2], args, tmp_path)


def test_run_refuses_a_plan_without_evidence_before_loading_models(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run.main(["run", "--variant", "turbo", "--weights", "missing", "--text-encoder", "missing", "--vae", "missing",
                  "--plan", str(write_plan(tmp_path))])  # fmt: skip
    assert "no evidence" in capsys.readouterr().err


def test_new_plans_need_the_current_contract(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "check_contract", CHECK_CONTRACT)
    experiments = run.Path(run.__file__).parents[2] / "experiments"
    for name in run.FINISHED_PLANS:
        run.check_contract(experiments / f"{name}.json")
    plan = json.loads((experiments / "place-minimum.json").read_text("utf-8"))
    path = tmp_path / "plan.json"
    flags = [f for name in ("weights", "text-encoder", "vae") for f in (f"--{name}", "x")]

    def refused(**evaluation):
        path.write_text(json.dumps({**plan, **evaluation}), "utf-8")
        with pytest.raises(SystemExit):
            run.main(["place", "--variant", "turbo", *flags, "--plan", str(path)])
        return capsys.readouterr().err

    current = {"contract": run.contract.VERSION, "experiment": "krea2-place", "purpose": "development", "hierarchies": ["tropical-plants"], "image_seeds": [16, 17]}
    assert "needs an evaluation block" in refused()
    assert "needs contract '1.0'" in refused(evaluation={**current, "contract": "1.0"})
    assert "not in the registry" in refused(evaluation={**current, "image_seeds": [999999]})
    assert "cannot shape an intervention" in refused(evaluation={**current, "fit_names": ["saguaro"]})
    path.write_text(json.dumps({**plan, "evaluation": current}), "utf-8")
    run.check_contract(path)


def test_commands_need_local_files(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run.main(["plan", "--tokenizer", "Qwen/Qwen3-VL-4B-Instruct", "--plan", str(write_plan(tmp_path))])
    assert "not a local folder" in capsys.readouterr().err
    with pytest.raises(FileNotFoundError, match="downloads are disabled"):
        run.main(["check", "--variant", "turbo", "--weights", "missing", "--vae", "Qwen/Qwen-Image",
                  "--text-encoder", "Qwen/Qwen3-VL-4B-Instruct", "--plan", str(write_plan(tmp_path))])  # fmt: skip


def test_checks_and_arms_run_in_bfloat16(transformer):
    import copy

    model = copy.deepcopy(transformer).to(torch.bfloat16)

    def encode16(texts):
        cond = encode(texts)
        return k2.TextConditioning(cond.embeds.to(torch.bfloat16), cond.mask)

    result = checks.run_checks(model, encode16, rows_of, PAIR, CONFIG, torch.bfloat16, "cpu")
    assert checks.failures(result) == []
    text = PAIR.generic
    for record in (swap("text_in", "generic", "name", ("suffix",), strength=0.5), swap("block.01.text", "generic", "name", ("suffix",), mode="random")):
        out = compile.denoise_with(record, model, encode16, rows_of, [text], [1], CONFIG, None, torch.bfloat16, "cpu")
        assert out.dtype == torch.bfloat16 and out.isfinite().all()


def judgment(image_id, concepts):
    entities = [{"resolution": "concept" if c else "category_only", "concept_id": c, "group_id": None, "label": None,
                 "confidence": 1.0, "prominence": p} for c, p in concepts]  # fmt: skip
    return {"schema_version": "1.0", "image_id": image_id, "judge_id": "j", "judge_version": "1",
            "hierarchy_id": "tropical-plants", "blinded": True, "abstained": False, "identity": {"entities": entities},
            "fidelity": None, "context": None, "hybrid": None, "quality": None}  # fmt: skip


def image(run_id, prompt_id, seed, status="ok"):
    ok = status == "ok"
    return {"schema_version": "1.0", "image_id": f"{run_id}.s{seed}", "run_id": run_id, "prompt_id": prompt_id,
            "seed": seed, "status": status, "failure": None if ok else "non-finite output", "path": "x.png" if ok else None,
            "sha256": "0" * 64 if ok else None, "batch_id": "b", "batch_size": 1, "batch_index": 0, "wall_time_s": 1.0}  # fmt: skip


@pytest.mark.parametrize("p", [(0.4, 0.3, 0.1, 0.2), (0.05, 0.6, 0.05, 0.3), (0.1, 0.1, 0.1, 0.7), (0.0, 0.5, 0.0, 0.5)])
def test_paired_interval_covers_the_true_difference(p):
    """Exact coverage at 16 seeds, from every possible table. ``p`` holds both, first only, second only, neither."""
    from math import factorial

    n, covered = 16, 0.0
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for c in range(n + 1 - a - b):
                d = n - a - b - c
                weight = factorial(n) / (factorial(a) * factorial(b) * factorial(c) * factorial(d))
                weight *= p[0] ** a * p[1] ** b * p[2] ** c * p[3] ** d
                first = [True] * (a + b) + [False] * (c + d)
                second = [True] * a + [False] * b + [True] * c + [False] * d
                found = score.paired_difference(first, second)
                covered += weight * (found["low"] <= p[1] - p[2] <= found["high"])
    assert covered >= 0.93


def test_paired_interval_of_equal_arms_contains_zero():
    same = score.paired_difference([True, False] * 8, [True, False] * 8)
    assert same["low"] <= 0 <= same["high"]


def test_score_uses_crops_and_keeps_failures(tmp_path):
    pair_id = "plants.heliconia"
    records_ = {r["intervention_id"]: r for r in design.factorial(PAIR, ROWS, "taps")}
    treatment = next(r for r in records_.values() if r["claim"] == "sufficiency")
    control = records_[treatment["controls"][2]["intervention_id"]]

    def write(run_id, prompt_id, shown, failed=()):
        folder = tmp_path / run_id
        records.append("image", folder / "images.jsonl", [image(run_id, prompt_id, s, "failed" if s in failed else "ok") for s in range(4)])
        rows = [judgment(f"{run_id}.s{s}", [(None, "primary"), (pair_id if s in shown else None, "secondary")]) for s in range(4) if s not in failed]
        records.append("judgment", folder / "judgments" / "j.jsonl", rows)
        return folder

    write(f"p.{pair_id}.reference", f"{pair_id}.generic", ())
    for record, shown, failed in ((treatment, (0, 1, 2), (3,)), (control, (0,), ())):
        folder = write(f"p.{record['intervention_id']}", f"{pair_id}.generic", shown, failed)
        (folder / "intervention.json").write_text(json.dumps(record))
    result = score.score_pair(tmp_path, "p", pair_id, "j")
    arm = result["arms"][treatment["intervention_id"]]
    assert (arm["shown"], arm["n"]) == (3, 4) and arm["minus_unchanged"]["estimate"] == 0.75
    assert [c["difference"]["estimate"] for c in arm["minus_controls"]] == [0.5]
    assert len(arm["missing_controls"]) == len(treatment["controls"]) - 1
    (tmp_path / f"p.{control['intervention_id']}" / "judgments" / "j.jsonl").write_text("")
    with pytest.raises(records.RecordError, match="no judgment"):
        score.score_pair(tmp_path, "p", pair_id, "j")


def test_screen_keeps_the_unchanged_cells_and_the_sufficiency_arms(tmp_path):
    full = {r["intervention_id"]: r for r in run.arms({"sites": ["taps"]}, PAIR, ROWS)}
    screen = run.arms({"sites": ["taps"], "screen": "name-and-suffix"}, PAIR, ROWS)
    assert [r["parameters"]["groups"] for r in screen] == [["name"], ["suffix"]]
    assert all(full[r["intervention_id"]] == r for r in screen)
    assert run.run_prefix({"screen": "name-and-suffix"}, "turbo") != run.run_prefix({}, "turbo")
    root = run.Path(run.__file__).resolve().parents[2]
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"pairs": [], "sites": ["taps"], "seeds": 2, "screen": "name-and-suffix", "cuts": True}))
    with pytest.raises(records.RecordError, match="no cuts"):
        run.load_plan(path, [])
    plan, pairs = run.load_plan(root / "experiments" / "swaps-screen.json", run.load_hierarchies(root / "concepts", ["development"]))
    assert plan["screen"] and len(pairs) == 2


def test_run_command_executes_a_screen_and_reports_total_progress(tmp_path, monkeypatch):
    from types import SimpleNamespace

    calls = []

    class Sampler:
        def __init__(self, *args):
            self.transformer = SimpleNamespace(transformer_blocks=range(28))

        def rows_of(self, generic, text):
            return PromptRows(text, 3, 0 if text == generic else 6)

    def execute(sampler, experiment, run_id, prompts, seeds, args, root):
        calls.append((experiment, run_id, sampler.record, [p["prompt_id"] for p in prompts], seeds))
        rows = [{**image(run_id, p["prompt_id"], s), "wall_time_s": 6.0, "batch_size": 2} for p in prompts for s in seeds]
        records.append("image", args.runs / run_id / "images.jsonl", rows)

    monkeypatch.setattr(run, "InterventionSampler", Sampler)
    monkeypatch.setattr(run, "execute", execute)
    monkeypatch.setattr(run, "comparison_sheet", lambda *a: None)
    failed = ["identity.taps"]
    monkeypatch.setattr(run, "check_pair", lambda *a: failed)
    plan = write_plan(tmp_path)
    plan.write_text(json.dumps({**json.loads(plan.read_text()), "screen": "name-and-suffix", "first_seed": 100}))
    (tmp_path / "tokenizer").mkdir()
    command = ["run", "--variant", "turbo", "--weights", "w", "--text-encoder", "t", "--vae", "v", "--tokenizer",
               str(tmp_path / "tokenizer"), "--plan", str(plan), "--runs", str(tmp_path / "runs")]  # fmt: skip
    assert run.main(command) == 1 and not calls
    # Rounding can break a claim about the encoder. That does not concern the tool.
    failed[:] = ["encoder_category_rows", "identity.block.00.text"]
    assert run.main(command) == 0
    pair_id = "tropical-plants.heliconia"
    assert calls[0][1:] == (f"{run.SCREENS['name-and-suffix']}.turbo.{pair_id}.reference", None, [f"{pair_id}.generic", f"{pair_id}.name"], [100, 101])
    assert [c[1] for c in calls[1:]] == [f"{run.SCREENS['name-and-suffix']}.turbo.{c[2]['intervention_id']}" for c in calls[1:]] and len(calls) == 3
    text = (tmp_path / "runs" / f"{run.SCREENS['name-and-suffix']}.turbo.progress.txt").read_text()
    assert "images: 8 of 8" in text and "speed: 3.00 s" in text and "time left: 0:00:00" in text


@pytest.mark.parametrize("named, own, other, wins, verdict", [
    (10, 8, 0, 8, "carries"), (10, 2, 0, 8, "partial"), (10, 8, 8, 8, "undecided"), (10, 8, 0, 7, "undecided"),
    (10, 1, 0, 6, "not_shown"), (0, 8, 0, 8, "not_tested"),
])  # fmt: skip
def test_screen_decision(tmp_path, named, own, other, wins, verdict):
    """The gains of the target score: named prompt, own donor in the first ``wins`` seeds, donor of the second concept."""
    target, second = "plants.heliconia", "plants.monstera"
    order = [second, target, "plants.fern"]
    donor = design.Pair(second, PAIR.generic, PAIR.name, PAIR.unrelated, PAIR.filler)

    def write(run_id, prompts, seeds=8):
        folder = tmp_path / run_id
        for prompt_id, gain in prompts.items():
            names = [f"{run_id}.{prompt_id}.s{s}" for s in range(8)]
            records.append("image", folder / "images.jsonl", [{**image(run_id, prompt_id, s), "image_id": n} for s, n in enumerate(names)])
            rows = [judgment(n, [(None, "primary")]) for n in names]
            for s, row in enumerate(rows):
                # Only the second view shows the plant. The other columns must not matter.
                row["extra"] = {"view_scores": [[50.0, -20.0, 50.0], [0.0, -10.0 + s + (gain if s < seeds else -1), 0.0]]}
            records.append("judgment", folder / "judgments" / "j.jsonl", rows)
        return folder

    for pair, gain, seeds in ((PAIR, own, wins), (donor, other, 8)):
        write(f"p.{pair.pair_id}.reference", {f"{pair.pair_id}.generic": 0, f"{pair.pair_id}.name": named})
        for record in run.arms({"sites": ["taps"], "screen": "name-and-suffix"}, pair, ROWS):
            folder = write(f"p.{record['intervention_id']}", {f"{pair.pair_id}.generic": gain}, seeds)
            (folder / "intervention.json").write_text(json.dumps(record))
    found = score.screen_report(tmp_path, "p", [target, second], "j", order)[target]["groups"]
    assert {g["verdict"] for g in found.values()} == {verdict} and set(found) == {"name@taps", "suffix@taps"}
    with pytest.raises(records.RecordError, match="raw scores"):
        score.screen_report(tmp_path, "p", [target, second], "j", order[:2])


def test_sign_test_needs_every_one_of_8_seeds():
    assert score.sign_test([1.0] * 8) == pytest.approx(2 / 256)
    assert score.sign_test([1.0] * 7 + [None]) > 0.05 and score.sign_test([0.0] * 8) == 1.0


def test_name_first_prompts_carry_the_name_in_their_category_tokens(transformer):
    rows = ROWS["name_first"]
    assert rows.rows("name") == [0, 1, 2] and rows.rows("category") == [3, 4]
    assert rows.rows("suffix") == ROWS["generic"].rows("suffix") and rows.mask().sum() == ROWS["name"].mask().sum()
    generic, donor = encode([PAIR.generic]).embeds[0], encode([PAIR.text("name_first")]).embeds[0]
    plan = plan_rows(ROWS["generic"], rows, ("category",))
    assert torch.equal(plan.mask, ROWS["generic"].mask()) and not plan.added.any()
    assert (generic[plan.select] - donor[plan.source[plan.select]]).abs().min(dim=0).values.max() > 0
    base = sample(transformer, PAIR.generic)
    control, category, both = design.category_screen(PAIR, ROWS, "taps")
    results = [edited(transformer, r) for r in (control, category, both)]
    assert all(not torch.allclose(x, base) for x in results)
    assert not torch.allclose(results[0], results[1]) and not torch.allclose(results[1], results[2])
    assert category["held_fixed"]["token_count"] == "matched" and category["held_fixed"]["token_positions"] == "differs"
    # Every generic row comes from the donor, so only its name rows are missing.
    name = swap("taps", "name_first", "name_first", ("all",))
    torch.testing.assert_close(edited(transformer, name), sample(transformer, PAIR.text("name_first")))


def test_name_first_needs_equal_category_tokens():
    class Merging(Tokenizer):
        def __call__(self, text):
            return super().__call__(text.replace("\ntropical", " x-tropical"))

    with pytest.raises(ValueError, match="do not end with"):
        PromptRows.of(Merging(), "", "tropical plants", "a fern,\ntropical plants")


@pytest.mark.parametrize("named, own, random, other, verdict", [
    (8, 5, 0, 0, "carries"), (8, 4, 0, 0, "undecided"), (8, 8, 6, 0, "undecided"), (8, 8, 0, 6, "undecided"),
    (8, 1, 0, 0, "not_shown"), (6, 8, 0, 0, "not_tested"),
])  # fmt: skip
def test_label_decision_of_the_category_screen(tmp_path, named, own, random, other, verdict):
    target, second = "plants.heliconia", "plants.monstera"
    donor, labels = design.Pair(second, PAIR.generic, PAIR.name, PAIR.unrelated, PAIR.filler), []

    def write(run_id, prompts, record=None):
        folder = tmp_path / run_id
        for prompt_id, count in prompts.items():
            rows = [{**image(run_id, prompt_id, s), "image_id": f"{run_id}.{prompt_id}.s{s}"} for s in range(8)]
            records.append("image", folder / "images.jsonl", rows)
            labels.extend({"image_id": r["image_id"], "clear": [target] if r["seed"] < count else []} for r in rows)
        if record:
            (folder / "intervention.json").write_text(json.dumps(record))

    for pair, count in ((PAIR, own), (donor, other)):
        write(f"p.{pair.pair_id}.reference", {f"{pair.pair_id}.generic": 0, f"{pair.pair_id}.name-first": named})
        for record in run.arms({"sites": ["taps"], "screen": "category"}, pair, ROWS):
            shown = random if record["parameters"]["mode"] == "random" else count
            write(f"p.{record['intervention_id']}", {f"{pair.pair_id}.generic": shown}, record)
    path = tmp_path / "labels.jsonl"
    path.write_text("\n".join(map(json.dumps, labels)))
    found = score.label_report(tmp_path, "p", [target, second], path)[target]["groups"]
    assert found["category@taps"]["verdict"] == verdict and set(found) == {"category@taps", "category+suffix@taps"}
    assert set(found["category@taps"]["controls"]) == {"generic", f"{target}:random", f"{second}:donor"}
    path.write_text("\n".join(map(json.dumps, labels[1:])))
    with pytest.raises(records.RecordError, match="no label"):
        score.label_report(tmp_path, "p", [target, second], path)


def added(names, form, site="taps"):
    return design.added_record("plants.pool", PAIR.generic, "a library", names, form, site, {"x.control": "test"})


@pytest.mark.parametrize("site", ["taps", "fusion.layerwise.1", "text_in"])
def test_added_rows(transformer, site):
    fern, moss = {"plants.fern": "a green fern"}, {"plants.moss": "a wet moss"}
    results = {
        key: edited(transformer, added(names, form, site), config=GUIDED)
        for key, names, form in (("tokens", fern, "tokens"), ("compact", fern, "compact"), ("moss", moss, "compact"),
                                 ("set", fern | moss, "compact"), ("mean", fern | moss, "mean"))
    }  # fmt: skip
    results["generic"] = sample(transformer, PAIR.generic, config=GUIDED)
    keys = list(results)
    assert all(not torch.allclose(results[a], results[b]) for i, a in enumerate(keys) for b in keys[i + 1 :])
    # The order of the added tokens and the batch must not matter.
    swapped = edited(transformer, added(moss | fern, "compact", site), config=GUIDED)
    torch.testing.assert_close(swapped, results["set"], atol=1e-4, rtol=1e-4)
    single = edited(transformer, added(fern, "tokens", site), seeds=(2,), config=GUIDED)
    torch.testing.assert_close(single[0], results["tokens"][1], atol=1e-4, rtol=1e-4)


def test_added_tokens_from_the_same_context_restore_the_named_rows(transformer):
    """With the generic prompt as context, only the suffix states differ from the named prompt."""
    record = design.added_record("plants.pool", PAIR.generic, PAIR.generic, {"x.y": PAIR.name}, "tokens", "taps", {"x.control": "test"})
    expected = edited(transformer, swap("taps", "generic", "name", ("name",)))
    torch.testing.assert_close(edited(transformer, record), expected)


def test_compact_row_keeps_the_mean_length():
    state = torch.randn(2, 9, 3, 8)
    row = compile.compact_rows(state, [4, 6])
    assert row.shape == (2, 1, 3, 8)
    torch.testing.assert_close(row.norm(dim=-1)[:, 0], state[:, [4, 6]].norm(dim=-1).mean(1))
    torch.testing.assert_close(torch.cosine_similarity(row[:, 0], state[:, [4, 6]].mean(1), dim=-1), torch.ones(2, 3))


def test_added_token_plan():
    root = run.Path(run.__file__).resolve().parents[2]
    plan = json.loads((root / "experiments" / "added-tokens.json").read_text())
    jobs = run.added_jobs(plan, run.load_hierarchies(root / "concepts", ["development"]))
    assert sum(len(seeds) for *_, seeds in jobs) == 56 and len({name for name, *_ in jobs}) == len(jobs) == 11
    assert all(r is None or r["recipient_prompt_id"] == p["prompt_id"] for _, r, p, _ in jobs)
    with pytest.raises(records.RecordError, match="withheld"):
        run.added_jobs({**plan, "concept_ids": ["tropical-plants.caladium"]}, run.load_hierarchies(root / "concepts", ["development"]))


SPACE_PLAN = {
    "hierarchy_id": "plants", "concept_ids": ["plants.fern"], "names": {"plants.fern": "green fern"}, "context": "a library",
    "site": "taps", "sampled_tokens": 2, "semantic_seed": 3,
    "fit": {"plants": ["red oak", "wet moss", "old elm", "ivy"], "other": ["blue car", "tin cup", "big dog", "hat"]},
}  # fmt: skip


@pytest.fixture(scope="module")
def name_space():
    return namespace.NameSpace(encode, rows_of, "a library", SPACE_PLAN["fit"], ["green fern", "tall palm"])


def test_name_space_arms(transformer, name_space):
    def space(form, seeds=(1, 2), concept=None):
        record = design.space_record("plants.pool", PAIR.generic, SPACE_PLAN, form, concept, {"x.c": "test"})
        texts = [PAIR.generic] * len(seeds)
        return compile.denoise_with(
            record, transformer, encode, rows_of, texts, list(seeds), CONFIG, None, torch.float32, "cpu", name_space.added
        )

    results = {f: space(f, concept=None if f in namespace.UNNAMED else "plants.fern") for f in namespace.FORMS}
    results["generic"] = sample(transformer, PAIR.generic)
    keys = list(results)
    assert all(not torch.allclose(results[a], results[b]) for i, a in enumerate(keys) for b in keys[i + 1 :])
    single = space("sampled-plants", seeds=(2,))
    torch.testing.assert_close(single[0], results["sampled-plants"][1], atol=1e-4, rtol=1e-4)
    rows = encode(["a library, green fern"]).embeds[0, rows_of("a library", "a library, green fern").rows("name")[1:]]
    assert torch.equal(name_space.held_out["green fern"], rows)
    with pytest.raises(ValueError, match="does not fit"):
        design.space_record("plants.pool", PAIR.generic, SPACE_PLAN, "span", None, {"x.c": "test"})


def test_held_out_names_do_not_change_the_constructed_states(name_space):
    other = namespace.NameSpace(encode, rows_of, "a library", SPACE_PLAN["fit"], ["yellow rose"])
    for form in namespace.UNNAMED:
        assert torch.equal(other.unnamed(form, 2, 3, [1, 2]), name_space.unnamed(form, 2, 3, [1, 2]))
    assert all(torch.equal(a, b) for key in other.spans for a, b in zip(other.spans[key], name_space.spans[key]))
    with pytest.raises(ValueError, match="held out and in the fit"):
        namespace.NameSpace(encode, rows_of, "a library", SPACE_PLAN["fit"], ["red oak"])
    found = namespace.similarity(name_space, name_space.held_out["green fern"], ["green fern", "tall palm"])
    assert found["green fern"] == pytest.approx(1) and found["tall palm"] < 1


def test_random_control_keeps_lengths_and_mean_direction(name_space):
    plants, control = (name_space.unnamed(f, 2, 3, [1, 2]).double() for f in ("sampled-plants", "sampled-random"))
    torch.testing.assert_close(control.norm(dim=-1), plants.norm(dim=-1), atol=1e-5, rtol=1e-5)
    assert not torch.allclose(control, plants)
    fixed = name_space.unnamed("mean-plants", 2, 3, [1, 2])
    assert torch.equal(fixed[0], fixed[1])


@pytest.mark.parametrize("new, verdict", [
    ([{"a"}, {"b"}, {"c"}, {"a"}, {"b"}, set()], "works"),
    ([{"h"}] * 6 + [{"a"}, {"b"}, {"c"}], "mode_replacement"),
    ([{"h"}, {"h"}, {"a"}, {"b"}, {"c"}], "undecided"),
    ([{"a"}, set(), set()], "fails"),
])  # fmt: skip
def test_coverage_verdict_separates_variety_from_a_new_preference(new, verdict):
    assert score.coverage_verdict(new, {"h"})["verdict"] == verdict


def test_projection_and_sampling():
    generator = torch.Generator().manual_seed(0)
    tokens, new = torch.randn(6, 3, 20, generator=generator), torch.randn(4, 3, 20, generator=generator)
    span = namespace.affine_span(tokens)
    torch.testing.assert_close(namespace.project(tokens, span), tokens.double())
    torch.testing.assert_close(namespace.captured(tokens, {"x": span})["x"], torch.ones(3, dtype=torch.float64))
    once = namespace.project(new, span)
    torch.testing.assert_close(namespace.project(once, span), once)
    # Six points span 5 of 20 dimensions, so an unrelated token stays mostly outside.
    assert namespace.captured(new, {"x": span})["x"].max() < 0.7
    restored = namespace.with_length_of(once, new.double())
    torch.testing.assert_close(restored.norm(dim=-1), new.double().norm(dim=-1))
    blocks = torch.randn(5, 2, 3, 4, generator=generator)
    draws = torch.stack([namespace.draw(blocks, 0, seed) for seed in range(4000)])
    assert (draws.mean(0) - blocks.mean(0)).abs().max() < 0.1 and (draws.std(0) - blocks.std(0)).abs().max() < 0.1
    assert torch.equal(draws[7], namespace.draw(blocks, 0, 7)) and not torch.equal(draws[7], namespace.draw(blocks, 1, 7))


def test_encoder_report_finds_an_advantage_of_related_names():
    generator = torch.Generator().manual_seed(1)
    basis = torch.randn(3, 60, generator=generator)
    related = {f"p{i}": torch.randn(2, 1, 3, generator=generator) @ basis + 0.1 * torch.randn(2, 1, 60, generator=generator) for i in range(20)}
    unrelated = {f"o{i}": torch.randn(2, 1, 60, generator=generator) for i in range(20)}
    space = namespace.NameSpace.__new__(namespace.NameSpace)
    space.context, space.states = "c", {**related, **unrelated}

    def measure(plants, other):
        space.fit = {"plants": plants, "other": other}
        blocks = [[space.states[n] for n in names] for names in (plants, other)]
        space.spans = dict(zip(("plants", "other"), map(namespace.affine_span, namespace.matched_tokens(*blocks))))
        return namespace.report(space, [])

    assert measure(list(related), list(unrelated))["left_out_plants"]["p_value"] < 0.01
    names = list(unrelated)
    assert measure(names[:10], names[10:])["left_out_plants"]["p_value"] > 0.05


def test_name_space_plan():
    root = run.Path(run.__file__).resolve().parents[2]
    plan = json.loads((root / "experiments" / "name-space.json").read_text())
    hierarchies = run.load_hierarchies(root / "concepts", ["development"])
    jobs = run.name_space_jobs(plan, hierarchies)
    assert sum(len(seeds) for *_, seeds in jobs) == 80 and len({name for name, *_ in jobs}) == len(jobs) == 12
    ids = {name for name, *_ in jobs}
    assert all(c["intervention_id"] in ids for _, r, *_ in jobs for c in r["controls"])
    leaked = {**plan, "fit": {**plan["fit"], "plants": ["monstera", *plan["fit"]["plants"]]}}
    with pytest.raises(records.RecordError, match="listed concepts"):
        run.name_space_jobs(leaked, hierarchies)


def test_name_space_command_reports_and_generates(tmp_path, monkeypatch):
    done = []

    class Sampler:
        transformer, config, dtype, device, record, name_space = None, CONFIG, torch.float32, "cpu", None, None
        text = type("Text", (), {"encode": staticmethod(encode)})
        rows_of = staticmethod(run.token_reader(Tokenizer()))

        def __init__(self, *args):
            pass

    monkeypatch.setattr(run, "InterventionSampler", Sampler)
    monkeypatch.setattr(run, "check_pair", lambda *args: [])
    monkeypatch.setattr(run, "write_total_progress", lambda *args: None)

    def execute(sampler, experiment, run_id, prompts, seeds, args, root):
        shape = sampler.name_space.added(sampler.record["parameters"], seeds).shape
        done.append((experiment, run_id, len(seeds), shape[0]))

    monkeypatch.setattr(run, "execute", execute)
    plan = json.loads((run.Path(run.__file__).resolve().parents[2] / "experiments" / "name-space.json").read_text())
    names = {c: f"new kind{i}" for i, c in enumerate(plan["concept_ids"])}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({**plan, "context": "a library", "names": names, "fit": SPACE_PLAN["fit"]}))
    flags = [f for name in ("weights", "text-encoder", "vae") for f in (f"--{name}", "x")]
    code = run.main(["name-space", "--variant", "turbo", *flags, "--plan", str(path), "--runs", str(tmp_path), "--results", str(tmp_path)])
    found = json.loads((tmp_path / "krea2-name-space" / "encoder.turbo.json").read_text())
    assert found["left_out_plants"]["n"] == 4 and set(found["similarity_to_listed"]) == set(namespace.UNNAMED)
    assert code == 0 and len(done) == 12
    assert all(e == "krea2-name-space" and r.startswith("krea2-name-space.turbo.tropical-plants.") and n == b for e, r, n, b in done)


def test_added_report_counts_targets_and_other_plants(tmp_path):
    labels = []

    def write(name, record, clear):
        folder, run_id = tmp_path / f"p.{name}", f"p.{name}"
        rows = [image(run_id, "x.generic", s) for s in range(4)]
        records.append("image", folder / "images.jsonl", rows)
        labels.extend({"image_id": r["image_id"], "clear": c, "banana_like_plant": True} for r, c in zip(rows, clear))
        if record:
            (folder / "intervention.json").write_text(json.dumps(record))

    def record(concept, form):
        return design.added_record(concept, "tropical plants", "a library", {concept: "a fern"}, form, "taps", {"x.c": "test"})

    write("pool.reference", None, [["p.m"], [], [], []])
    for concept, tokens, compact in (("p.a", 4, 1), ("p.b", 2, 0)):
        for form, k in (("tokens", tokens), ("compact", compact)):
            write(f"{concept}.{form}", record(concept, form), [[concept, "p.m"]] * k + [[]] * (4 - k))
    path = tmp_path / "labels.jsonl"
    path.write_text("\n".join(map(json.dumps, labels)))
    result = score.added_report(tmp_path, "p", path)
    assert result["runs"]["pool.reference"]["others"] == {"p.m": 1}
    assert result["runs"]["p.a.tokens"]["target"] == {"p.a": 4} and result["runs"]["p.a.tokens"]["others"] == {"p.m": 4}
    assert result["rule"]["tokens"]["verdict"] == "works" and result["rule"]["compact"]["verdict"] == "fails"
    assert score.added_report(tmp_path, "p", path, ["p.m"])["runs"]["p.a.tokens"]["new"] == {}


def test_layout_is_compared_with_the_recipient_and_the_donor(tmp_path):
    from PIL import Image

    pair_id = PAIR.pair_id
    record = next(r for r in design.factorial(PAIR, ROWS, "taps") if r["claim"] == "sufficiency")
    rng = np.random.default_rng(0)
    pictures = {role: [rng.integers(0, 256, (32, 32), dtype=np.uint8) for _ in range(3)] for role in ("generic", "name")}

    def write(run_id, by_prompt):
        folder = tmp_path / run_id
        folder.mkdir()
        rows = []
        for prompt_id, images in by_prompt.items():
            for seed, picture in enumerate(images):
                name = f"{prompt_id}.{seed}.png"
                Image.fromarray(picture).save(folder / name)
                rows.append({**image(run_id, prompt_id, seed), "image_id": f"{run_id}.{prompt_id}.s{seed}", "path": name})
        records.append("image", folder / "images.jsonl", rows)
        return folder

    write(f"p.{pair_id}.reference", {f"{pair_id}.{role}": images for role, images in pictures.items()})
    # The arm keeps the recipient's layout at half the contrast.
    arm = write(f"p.{record['intervention_id']}", {f"{pair_id}.generic": [p // 2 for p in pictures["generic"]]})
    (arm / "intervention.json").write_text(json.dumps(record))
    result = score.layout_pair(tmp_path, "p", pair_id)
    found = result["arms"][record["intervention_id"]]
    assert found["to_recipient"] > 0.99 and abs(found["to_donor"]) < 0.3 and abs(found["between_seeds"]) < 0.3
    assert abs(result["generic_to_name"]) < 0.3
    Image.new("L", (32, 32), 7).save(tmp_path / "flat.png")
    assert not score.layout_vector(tmp_path / "flat.png").any()


def test_probe_report_asks_one_question_per_unit(tmp_path):
    rng, images, shown = np.random.default_rng(0), [], {}
    direction = rng.normal(size=40)
    for s in range(30):
        images.append(image("r", "g", s))
        shown[f"r.s{s}"] = ({"a"} if s % 2 else set()) | ({"b"} if s < 2 else set())
        np.savez(tmp_path / f"g.s{s}.npz", **{"block.00.text@0": rng.normal(size=40) + 3 * (s % 2) * direction})
    result = probe.report(tmp_path, shown, images, {"a": "a", "b": "b"}, permutations=100)
    assert result["tested"] == ["a"] and result["counts"] == {"a": 15, "b": 2}
    assert result["states"]["a"]["block.00.text@0"]["p_value"] < 0.05
    with pytest.raises(ValueError, match="no judgment"):
        probe.report(tmp_path, {}, images, {"a": "a"})


AMPLIFY_PLAN = {"first_step": 0, "last_step": 1, "first_reference_seed": 100, "reference_seeds": 6, "semantic_seed": 0}


@pytest.fixture(scope="module")
def references(transformer):
    return amplify.References(
        transformer, encode([PAIR.generic]), range(100, 106), ["block.01.text"], [0, 1], CONFIG, None, torch.float32, "cpu"
    )


def test_references_are_the_states_of_the_unchanged_prompt(transformer, references):
    cond = encode([PAIR.generic] * 6)
    noise = k2.initial_noise(range(100, 106), CONFIG, torch.float32, "cpu")
    with Session(transformer, cond, captures=[Capture("block.01.text")]) as session:
        k2.denoise(session, noise, CONFIG.sigmas(), CONFIG, cond)
    for step in (0, 1):
        expected = session.states["block.01.text", "cond", step][:, cond.mask[0]].mean(0)
        torch.testing.assert_close(references.mean["block.01.text", step], expected, atol=1e-5, rtol=1e-4)
        spread = references.spread["block.01.text", step]
        assert spread["deviation_over_length"] > 0 and spread["mean_cosine_between_seeds"] < 1


def test_amplify_arms_do_not_depend_on_the_batch(transformer, references):
    def run_arm(form, gain, seeds=(1, 2)):
        record = design.amplify_record("plants.pool", PAIR.generic, AMPLIFY_PLAN, "block.01.text", form, gain)
        return compile.denoise_with(
            record, transformer, encode, rows_of, [PAIR.generic] * len(seeds), list(seeds), CONFIG, None, torch.float32, "cpu",
            references=references,
        )  # fmt: skip

    plain = sample(transformer, PAIR.generic)
    torch.testing.assert_close(run_arm("amplified", 1.000001), plain, atol=1e-4, rtol=1e-4)
    arms = {form: run_arm(form, 5) for form in amplify.FORMS}
    assert not torch.allclose(arms["amplified"], plain) and not torch.allclose(arms["amplified"], arms["random"])
    for form, expected in arms.items():
        torch.testing.assert_close(run_arm(form, 5, seeds=(2,))[0], expected[1], atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="reference seed"):
        run_arm("amplified", 5, seeds=(100,))
    with pytest.raises(ValueError, match="after block 0"):
        design.amplify_record("plants.pool", PAIR.generic, AMPLIFY_PLAN, "taps", "amplified", 3)


def test_push_lengths_match():
    state, mean = torch.randn(2, 5, 16), torch.randn(5, 16)
    amplified, random = (amplify.push(state, mean, 4, form, ["a", "b"]) - state for form in amplify.FORMS)
    torch.testing.assert_close(amplified, 3 * (state - mean))
    torch.testing.assert_close(random.norm(dim=-1), amplified.norm(dim=-1))
    assert not torch.allclose(random[0] / random[0].norm(), random[1] / random[1].norm())


def test_amplify_command_generates_every_arm(tmp_path, monkeypatch):
    done = []

    class Sampler:
        dtype, device, config, uncond, record, references = torch.float32, "cpu", CONFIG, None, None, None
        text = type("Text", (), {"encode": staticmethod(encode)})

        def __init__(self, *args):
            pass

    def execute(sampler, experiment, run_id, prompts, seeds, args, root):
        done.append((run_id, len(seeds), sampler.record["parameters"]["gain"], sampler.references is not None))

    monkeypatch.setattr(run, "InterventionSampler", Sampler)
    monkeypatch.setattr(run, "check_pair", lambda *args: ["full_replacement.block.07.text"])
    monkeypatch.setattr(run, "write_total_progress", lambda *args: None)
    monkeypatch.setattr(run, "execute", execute)
    from diffusers import Krea2Transformer2DModel

    Sampler.transformer = Krea2Transformer2DModel(**{**TINY, "num_layers": 15}).eval()
    flags = [f for name in ("weights", "text-encoder", "vae") for f in (f"--{name}", "x")]
    assert run.main(["amplify", "--variant", "turbo", *flags, "--runs", str(tmp_path), "--results", str(tmp_path)]) == 0
    assert len({d[0] for d in done}) == 8 and sum(d[1] for d in done) == 64 and all(d[3] for d in done)
    spread = json.loads((tmp_path / "krea2-amplify" / "spread.turbo.json").read_text())
    assert len(spread["spread"]) == 4 and not set(spread["reference_seeds"]) & set(range(16, 24))


def test_amplify_verdict_needs_an_advantage_over_the_random_push():
    kinds = [{"a"}, {"b"}, {"c"}, {"a"}, {"b"}, {"d"}, set(), set()]
    arm = {("p", seed): k for seed, k in enumerate(kinds)}
    nothing = {key: set() for key in arm}
    assert score.amplify_verdict(arm, nothing, set())["verdict"] == "works"
    assert score.amplify_verdict(arm, arm, set())["verdict"] == "unspecific"
    assert score.amplify_verdict(nothing, arm, set())["verdict"] == "fails"


def place(site, first_step=0, last_step=None, groups=("all",)):
    places = [{"site": site, "first_step": first_step, "last_step": last_step, "groups": groups}, {"site": "taps", "first_step": 1, "last_step": 1}]
    return design.place_records(PAIR, ROWS, places)[0]


def test_place_swaps_move_the_named_run_into_the_generic_run(transformer):
    generic, named = (sample(transformer, PAIR.text(role)) for role in ("generic", "name"))
    # After the last block, only image rows reach the output.
    torch.testing.assert_close(edited(transformer, place("block.03.image")), named)
    assert torch.equal(edited(transformer, place("block.03.text")), generic)
    early = edited(transformer, place("block.01.image", 0, 1))
    for whole in (generic, named):
        assert not torch.allclose(early, whole, atol=1e-4)
    # The donor uses the seed of each image, so the batch does not matter.
    torch.testing.assert_close(edited(transformer, place("block.01.image", 0, 1), seeds=(2,)), early[1:])
    with pytest.raises(ValueError, match="token groups"):
        swap("block.01.image", "generic", "name", ("name",))


def test_place_steps_split_the_run(transformer):
    """Named text in the first steps and generic text afterwards equals a run whose prompt changes at that step."""
    noise, sigmas = k2.initial_noise([1, 2], CONFIG, torch.float32, "cpu"), CONFIG.sigmas()
    first, second = (encode([PAIR.text(role)] * 2) for role in ("name", "generic"))
    halfway = k2.denoise(transformer, noise, sigmas[:3], CONFIG, first)
    expected = k2.denoise(transformer, halfway, sigmas[2:], CONFIG, second)
    torch.testing.assert_close(edited(transformer, place("taps", 0, 1)), expected)


def test_place_command_and_score(tmp_path, monkeypatch):
    done = {}

    class Sampler:
        config, record = CONFIG, None

        def __init__(self, *args):
            pass

        def rows_of(self, generic, text):
            return rows_of(generic, text)

    def execute(sampler, experiment, run_id, prompts, seeds, args, root):
        done[run_id] = sampler.record
        folder = tmp_path / run_id
        folder.mkdir()
        images = [image(run_id, prompts[0]["prompt_id"], s) for s in seeds]
        (folder / "images.jsonl").write_text("".join(json.dumps(i) + "\n" for i in images), "utf-8")
        (folder / "intervention.json").write_text(json.dumps(sampler.record), "utf-8")
        sampler.application_file.write_text("{}\n", "utf-8")
        (args.results / experiment / run_id).mkdir(parents=True)

    monkeypatch.setattr(run, "InterventionSampler", Sampler)
    monkeypatch.setattr(run, "check_pair", lambda *args: ["full_replacement.block.07.text"])
    monkeypatch.setattr(run, "write_total_progress", lambda *args: None)
    monkeypatch.setattr(run, "execute", execute)
    flags = [f for name in ("weights", "text-encoder", "vae") for f in (f"--{name}", "x")]
    command = ["place", "--variant", "turbo", *flags, "--runs", str(tmp_path), "--results", str(tmp_path / "results")]
    assert run.main(command) == 0 and len(done) == 20
    rows = []
    for run_id, record in done.items():
        (target,) = record["parameters"]["donor_concept_ids"]
        hit = ".taps." in run_id and "steps0-1" in run_id or ("block.07" in run_id and "cacao" in run_id)
        for line in (tmp_path / run_id / "images.jsonl").read_text("utf-8").splitlines():
            rows.append({"image_id": json.loads(line)["image_id"], "clear": [target] if hit else [], "banana_like_plant": True})
    (tmp_path / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    rule = score.added_report(tmp_path, "krea2-place.turbo", tmp_path / "labels.jsonl")["rule"]
    assert {key: (r["shown"], r["n"], r["verdict"]) for key, r in rule.items()} == {
        "taps.steps0-1": (8, 8, "transfer"), "taps.steps2-7": (0, 8, "no transfer shown"),
        "block.07.text.steps0-1": (2, 8, "partial"), "block.14.text.steps0-1": (0, 8, "no transfer shown"),
        "block.14.image.steps0-1": (0, 8, "no transfer shown"),
    }  # fmt: skip
    monkeypatch.setattr(run, "check_pair", lambda *args: ["image_replacement"])
    done.clear()
    assert run.main(command) == 1 and not done


@pytest.mark.parametrize("site", ["taps", "block.01.text", "block.01.image"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_application_shows_that_the_donor_state_reached_the_next_module(transformer, site, dtype, monkeypatch):
    import copy

    model = copy.deepcopy(transformer).to(dtype)

    def encode_as(texts):
        cond = encode(texts)
        return k2.TextConditioning(cond.embeds.to(dtype), cond.mask)

    def sampled(application):
        texts = [PAIR.generic] * 2
        return compile.denoise_with(
            place(site, 0, 1), model, encode_as, rows_of, texts, [1, 2], CONFIG, None, dtype, "cpu", application=application
        )

    found = []
    assert torch.equal(sampled(found), sampled(None))
    assert [row["seed"] for row in found] == [1, 2]
    for row in found:
        assert row["steps"] == [0, 1] and row["residual_after"] == [0, 0] and min(row["intended_change"]) > 0.01
    # A hook that drops its result must stop the run.
    monkeypatch.setattr(Site, "write", lambda self, raw, state, context: raw)
    with pytest.raises(RuntimeError, match="not applied"):
        sampled([])
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in model.modules())


def test_geometry_separates_changes_inside_and_outside_the_natural_space(transformer, tmp_path):
    deviations = torch.zeros(3, 8, dtype=torch.float64)
    deviations[0, 0], deviations[1, 1], deviations[2, 0] = 1, 2, -1
    directions, ranks = geometry.principal(deviations)
    assert ranks["dimension"] == 2 and ranks["variance_shares"] == pytest.approx([2 / 3, 1 / 3])
    assert ranks["participation_ratio"] == pytest.approx(1.8)
    changes = torch.zeros(2, 8, dtype=torch.float64)
    changes[0, :2], changes[1, [0, 5]] = 1, 1
    assert geometry.share(changes, directions).tolist() == pytest.approx([1.0, 0.5])
    # A change at the first of two tokens can only meet the space there, so matching the tokens doubles the baseline.
    change = torch.zeros(2, 4, dtype=torch.float64)
    change[0, 3] = 5
    random = geometry.random_shares(change, directions, 4000, 0)
    assert random["isotropic"]["mean"] == pytest.approx(2 / 8, abs=0.02)
    assert random["token_matched"]["mean"] == pytest.approx(2 / 4, abs=0.02)

    sampler = type("Sampler", (), {
        "transformer": transformer, "text": type("Text", (), {"encode": staticmethod(encode)}), "rows_of": staticmethod(rows_of),
        "config": CONFIG, "uncond": None, "dtype": torch.float32, "device": "cpu",
    })  # fmt: skip
    plan = {"sites": ["block.00.text", "block.02.text"], "first_seed": 1000, "fit_seeds": 4, "name_seeds": 2}
    found = geometry.measure(sampler, PAIR.generic, [PAIR.name], plan, tmp_path / "states.pt")
    assert set(torch.load(tmp_path / "states.pt")["named"]) == {PAIR.name}
    assert found["fit_seeds"] == [1000, 1001, 1002, 1003] and found["name_seeds"] == [1004, 1005]
    assert {(p["site"], p["step"]) for p in found["places"]} == {(site, step) for site in plan["sites"] for step in range(3)}
    assert len(found["places"]) == 12
    for place in found["places"]:
        assert 1 <= place["participation_ratio"] <= place["dimension"] == 3
        values = place["named"][PAIR.name]
        assert len(values["share"]) == len(place["natural"]) == 2 and min(values["length"]) > 0
        assert all(0 <= v <= 1 + 1e-9 for v in (*values["share"], *place["natural"]))


def test_late_place_plan_measures_the_geometry_first(tmp_path, monkeypatch):
    order = []

    class Sampler:
        config, record = CONFIG, None

        def __init__(self, *args):
            pass

        rows_of = staticmethod(rows_of)

    def execute(sampler, experiment, run_id, prompts, seeds, args, root):
        order.append(run_id)
        (args.runs / run_id).mkdir()
        sampler.application_file.write_text("{}\n", "utf-8")
        (args.results / experiment / run_id).mkdir(parents=True)

    def measure(sampler, generic, names, plan, store):
        order.append(names)
        return {}

    monkeypatch.setattr(run, "InterventionSampler", Sampler)
    monkeypatch.setattr(run, "check_pair", lambda *args: [])
    monkeypatch.setattr(run, "write_total_progress", lambda *args: None)
    monkeypatch.setattr(run, "execute", execute)
    monkeypatch.setattr(geometry, "measure", measure)
    flags = [f for name in ("weights", "text-encoder", "vae") for f in (f"--{name}", "x")]
    plan = ["--plan", str(run.Path(run.__file__).parents[2] / "experiments" / "place-late.json")]
    assert run.main(["place", "--variant", "turbo", *flags, *plan, "--runs", str(tmp_path), "--results", str(tmp_path / "results")]) == 0
    assert len(order) == 21 and len(order[0]) == 5
    assert (tmp_path / "results" / "krea2-place" / "geometry.turbo.json").exists()


@pytest.mark.parametrize("groups", [("name",), ("category", "suffix")])
def test_application_watches_selected_tokens(transformer, groups):
    found = []
    record = place("block.01.text", 0, 1, groups)
    out = compile.denoise_with(
        record, transformer, encode, rows_of, [PAIR.generic] * 2, [1, 2], CONFIG, None, torch.float32, "cpu", application=found
    )
    assert not torch.allclose(out, edited(transformer, place("block.01.text", 0, 1)), atol=1e-4)
    assert len(found) == 2 and all(row["residual_after"] == [0, 0] and min(row["intended_change"]) > 0.01 for row in found)


def test_token_plan_builds_distinct_arms():
    plan = json.loads((run.Path(run.__file__).parents[2] / "experiments" / "place-tokens.json").read_text("utf-8"))
    records_ = design.place_records(PAIR, ROWS, plan["places"])
    assert len({r["intervention_id"] for r in records_}) == 5
    assert [r["parameters"]["groups"] for r in records_] == [["all"], ["all"], ["category", "suffix"], ["category", "suffix"], ["name"]]


def context_place(first, last, groups=("name",), **fields):
    plan = {"site": "block.01.text", "first_step": first, "last_step": last, "groups": groups, **fields}
    other = {"site": "taps", "first_step": 0, "last_step": 0}
    return design.place_records(PAIR, ROWS, [plan, other])[0]


def test_donor_reads_the_image_of_the_recipient(transformer):
    # Both runs start from the same noise, so the two donors are equal at the first step only.
    own, live = (edited(transformer, context_place(0, 0, **f)) for f in ({}, {"donor_image": "recipient"}))
    torch.testing.assert_close(live, own)
    own, live = (edited(transformer, context_place(0, 2, **f)) for f in ({}, {"donor_image": "recipient"}))
    assert (live - own).abs().max() > 1e-4
    # A late start reads the latents of the generic run at that step.
    sigmas, noise = CONFIG.sigmas(), k2.initial_noise([1, 2], CONFIG, torch.float32, "cpu")
    generic = encode([PAIR.generic] * 2)
    latents = k2.denoise(transformer, noise, sigmas[:2], CONFIG, generic)
    site, steps = "block.01.text", frozenset({0})
    with Session(transformer, encode([PAIR.text("name")] * 2), captures=[Capture(site)]) as donor:
        k2.denoise(donor, latents, sigmas[1:3], CONFIG, donor.cond)
    plan = stack_plans([plan_rows(ROWS["generic"], ROWS["name"], ("name",))] * 2)
    edit = StateEdit(site, row_writer(plan, donor_lookup(donor.states, site)), plan.mask, steps)
    with Session(transformer, generic, edits=[edit]) as recipient:
        latents = k2.denoise(recipient, latents, sigmas[1:3], CONFIG, generic)
    expected = k2.denoise(transformer, latents, sigmas[2:], CONFIG, generic)
    torch.testing.assert_close(edited(transformer, context_place(1, 1, donor_image="recipient")), expected)
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in transformer.modules())


@pytest.mark.parametrize("image_rows", ["own", "recipient"])
def test_name_states_from_another_context(transformer, image_rows):
    record = context_place(0, 1, donor_context="a library", donor_image=image_rows)
    assert record["parameters"]["donor_texts"] == [f"a library, {PAIR.name}"] and record["donor_prompt_id"] is None
    found = []
    out = compile.denoise_with(
        record, transformer, encode, rows_of, [PAIR.generic] * 2, [1, 2], CONFIG, None, torch.float32, "cpu", application=found
    )
    assert all(row["residual_after"] == [0, 0] and min(row["intended_change"]) > 0.01 for row in found) and len(found) == 2
    assert not torch.allclose(out, edited(transformer, context_place(0, 1, donor_image=image_rows)), atol=1e-4)
    with pytest.raises(ValueError, match="only its name tokens"):
        edited(transformer, context_place(0, 1, ("category", "suffix"), donor_context="a library", donor_image=image_rows))


def test_context_plan_builds_distinct_arms():
    plan = json.loads((run.Path(run.__file__).parents[2] / "experiments" / "place-context.json").read_text("utf-8"))
    made = design.place_records(PAIR, ROWS, plan["places"])
    assert len({r["intervention_id"] for r in made}) == 4
    for record in made:
        records.validate("intervention", record, record["intervention_id"])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_attention_parts_sum_to_the_module_output(transformer, dtype):
    import copy

    model, seen = copy.deepcopy(transformer).to(dtype), []
    attn, cond = model.transformer_blocks[1].attn, encode([PAIR.text("name")])
    cond = k2.TextConditioning(cond.embeds.to(dtype), cond.mask)
    n, valid = cond.embeds.shape[1], ROWS["name"]
    text = {g: valid.rows(g) for g in ("category", "name", "suffix")}

    def compare(module, args, kwargs, output):
        hidden = args[0]
        groups = {**text, "image": list(range(n, hidden.shape[1]))}
        weights, parts = attention.split_output(module, hidden, kwargs["attention_mask"], kwargs["image_rotary_emb"], groups, n)
        torch.testing.assert_close(sum(parts.values()), output[:, n:], atol=2e-2 if dtype == torch.bfloat16 else 1e-5, rtol=1e-3)
        assert float(sum(weights.values())) == pytest.approx(1, abs=1e-4)
        seen.append(1)

    handle = attn.register_forward_hook(compare, with_kwargs=True)
    try:
        k2.denoise(model, k2.initial_noise([1], CONFIG, dtype, "cpu"), CONFIG.sigmas(), CONFIG, cond)
    finally:
        handle.remove()
    assert len(seen) == len(CONFIG.sigmas()) - 1


@pytest.mark.parametrize("image_rows", ["own", "recipient"])
def test_recorder_reads_only_the_changed_run(transformer, image_rows):
    record = context_place(1, 2, donor_image=image_rows)
    groups = {g: ROWS["name"].rows(g) for g in ("category", "name", "suffix")}
    recorder = attention.AttentionRecorder(groups, [0, 2], [0, 1])
    arguments = (record, transformer, encode, rows_of, [PAIR.generic] * 2, [1, 2], CONFIG, None, torch.float32, "cpu")
    assert torch.equal(compile.denoise_with(*arguments, recorder=recorder), compile.denoise_with(*arguments))
    assert len(recorder.rows) == 2 * 2 * 4 * 2
    name = {(r["block"], r["step"]): r["weight"] for r in recorder.rows if r["group"] == "name" and r["sample"] == 0}
    # The name rows are padding before the swap, which acts after block 1 from step 1 on.
    assert name[0, 0] == name[0, 1] == name[2, 0] == 0 < name[2, 1]
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in transformer.modules())


def test_name_tokens_replace_suffix_tokens():
    plan = plan_rows(ROWS["generic"], ROWS["name"], ("name",), "suffix")
    count = ROWS["name"].n_name - 1
    assert torch.equal(plan.mask, ROWS["generic"].mask()) and not plan.added.any()
    assert plan.select.nonzero().flatten().tolist() == ROWS["generic"].rows("suffix")[:count]
    assert plan.source[plan.select].tolist() == ROWS["name"].rows("name")[1:]
    with pytest.raises(ValueError, match="only name tokens"):
        plan_rows(ROWS["generic"], ROWS["name"], ("suffix",), "suffix")


@pytest.mark.parametrize("fields", [
    {"strength": 4}, {"strength": 4, "mode": "random"}, {"groups": ("name",), "into": "suffix"},
])  # fmt: skip
def test_application_watches_stronger_and_moved_changes(transformer, fields, monkeypatch):
    def lengths(**extra):
        found, record = [], context_place(0, 1, **{"groups": ("category", "suffix"), "donor_image": "recipient", **extra})
        compile.denoise_with(
            record, transformer, encode, rows_of, [PAIR.generic] * 2, [1, 2], CONFIG, None, torch.float32, "cpu", application=found
        )
        assert all(row["residual_after"] == [0, 0] and min(row["token_length_after"]) > 0 for row in found)
        return [row["intended_change"][0] for row in found]

    changed = lengths(**fields)
    if "strength" in fields:
        assert min(changed) > 1.5 * max(lengths())
    monkeypatch.setattr(Site, "write", lambda self, raw, state, context: raw)
    with pytest.raises(RuntimeError, match="not applied"):
        lengths(**fields)


def test_attention_plan_compares_arms_with_the_unchanged_run(transformer, monkeypatch):
    sampler = type("Sampler", (), {
        "transformer": transformer, "text": type("Text", (), {"encode": staticmethod(encode)}), "rows_of": staticmethod(rows_of),
        "config": CONFIG, "uncond": None, "dtype": torch.float32, "device": "cpu",
    })  # fmt: skip
    plan = attention.AttentionPlan({"blocks": [0, 2], "steps": [1, 2]})
    assert plan.measure_unchanged(sampler, PAIR.generic, [1, 2])
    plan.measure_arm(sampler, context_place(1, 2, donor_image="recipient"), [1, 2])
    assert [(r["arm"], r["seed"]) for r in plan.records] == [("unchanged", 1), ("unchanged", 2), *((plan.records[2]["arm"], s) for s in (1, 2))]
    assert plan.records[0]["image_change"] == [0, 0] and plan.records[0]["application"] is None
    changed = plan.records[2]
    # The swap acts after block 1, so block 0 cannot differ at the first step.
    assert changed["image_change"][0] == 0 < changed["image_change"][1] and changed["application"]["seed"] == 1
    for groups in (r["groups"] for r in plan.records):
        for b in range(2):
            for s in range(2):
                assert sum(g["weight"][b][s] for g in groups.values()) == pytest.approx(1, abs=1e-4)
    assert all(r["verified"] and max(map(max, r["output_error"])) < 1e-4 for r in plan.records)
    assert len(changed["application"]["tokens_after"]) == 2 and len(changed["application"]["tokens_after"][0]) == ROWS["name"].n_name
    json.dumps(plan.records)
    # A part that is computed wrongly must not count as verified.
    real = attention.split_output
    monkeypatch.setattr(attention, "split_output", lambda attn, hidden, mask, rotary, *rest: real(attn, hidden, mask, None, *rest))
    plan.measure_arm(sampler, context_place(1, 2, donor_image="recipient"), [1, 2])
    assert not any(r["verified"] for r in plan.records[-2:])


def test_strength_plan_measures_attention_and_builds_distinct_arms(tmp_path, monkeypatch):
    order = []

    class Sampler:
        config, record, attention = CONFIG, None, None

        def __init__(self, *args):
            pass

        rows_of = staticmethod(rows_of)

    class Plan(attention.AttentionPlan):
        def measure_unchanged(self, sampler, generic, seeds):
            order.append("unchanged")
            return True

        def measure_arm(self, sampler, record, seeds):
            order.append("measured " + record["intervention_id"])

    def execute(sampler, experiment, run_id, prompts, seeds, args, root):
        assert sampler.attention is not None
        order.append(run_id)
        (args.runs / run_id).mkdir()
        sampler.application_file.write_text("{}\n", "utf-8")
        (args.results / experiment / run_id).mkdir(parents=True)

    monkeypatch.setattr(run, "InterventionSampler", Sampler)
    monkeypatch.setattr(run, "AttentionPlan", Plan)
    monkeypatch.setattr(run, "check_pair", lambda *args: [])
    monkeypatch.setattr(run, "write_total_progress", lambda *args: None)
    monkeypatch.setattr(run, "execute", execute)
    flags = [f for name in ("weights", "text-encoder", "vae") for f in (f"--{name}", "x")]
    plan = ["--plan", str(run.Path(run.__file__).parents[2] / "experiments" / "place-strength.json")]
    assert run.main(["place", "--variant", "turbo", *flags, *plan, "--runs", str(tmp_path), "--results", str(tmp_path / "results")]) == 0
    assert len(order) == len(set(order)) == 1 + 8 + 16
    assert (tmp_path / "results" / "krea2-place" / "attention.place-strength.turbo.json").read_text("utf-8") == "[]\n"


SCENE_PLAN = {
    "site": "taps", "first_step": 0, "last_step": 1, "first_seed": 1, "semantic_seed": 0, "random_matches": "scenes",
    "early_texts": {"scenes": ["a library", "a kitchen"], "plants": [f"{PAIR.generic}, red oak", f"{PAIR.generic}, ivy"]},
}  # fmt: skip


def matched_scenes():
    """Scene texts with the token count of the generic prompt."""
    words = PAIR.generic.split()
    return [" ".join(["quiet"] * len(words)), " ".join(["loud"] * len(words))]


def composition(**early):
    plan = {**SCENE_PLAN, "early_texts": {**SCENE_PLAN["early_texts"], "scenes": matched_scenes(), **early}}
    return design.composition_records("plants.pool", PAIR.generic, plan, rows_of)


def test_composition_replaces_only_the_first_steps(transformer):
    arms, results = composition(), {}
    sigmas, noise = CONFIG.sigmas(), k2.initial_noise([1, 2], CONFIG, torch.float32, "cpu")
    generic = encode([PAIR.generic] * 2)
    for arm, record in arms.items():
        found, latents = [], {}
        arguments = (record, transformer, encode, rows_of, [PAIR.generic] * 2, [1, 2], CONFIG, None, torch.float32, "cpu")
        results[arm] = compile.denoise_with(*arguments, application=found, latents_at=latents)
        assert all(r["residual_after"] == [0, 0] and r["restored_steps"] == [2] and min(r["intended_change"]) > 0.01 for r in found)
        # The later steps are the unchanged model on the changed latents.
        torch.testing.assert_close(k2.denoise(transformer, latents[2], sigmas[2:], CONFIG, generic), results[arm])
        if arm != "random":
            early = encode(record["parameters"]["donor_texts"])
            torch.testing.assert_close(k2.denoise(transformer, noise, sigmas[:3], CONFIG, early), latents[2], atol=1e-4, rtol=1e-4)
        # Each seed keeps its own text and direction when it runs alone.
        alone = compile.denoise_with(record, transformer, encode, rows_of, [PAIR.generic], [2], CONFIG, None, torch.float32, "cpu")
        torch.testing.assert_close(alone[0], results[arm][1], atol=1e-4, rtol=1e-4)
    assert not any(torch.allclose(results[a], results[b], atol=1e-4) for a, b in (("scenes", "random"), ("scenes", "plants")))
    with pytest.raises(records.RecordError, match="token count"):
        composition(scenes=["a very quiet library at night", "a kitchen"])


def test_random_control_matches_the_length_of_each_token_and_tap():
    scenes, generic = matched_scenes(), rows_of(PAIR.generic, PAIR.generic)
    plan = stack_plans([plan_rows(generic, rows_of(t, t), ("category", "suffix")) for t in scenes])
    state, donor = encode([PAIR.generic] * 2).embeds, encode(scenes).embeds
    write = {m: row_writer(plan, lambda _: donor, mode=m, sample_seeds=[1, 2])(state, None) - state for m in ("donor", "random")}
    rows = generic.mask()
    torch.testing.assert_close(write["random"].norm(dim=-1), write["donor"].norm(dim=-1), atol=1e-4, rtol=1e-3)
    unit = write["random"][:, rows] / write["random"][:, rows].norm(dim=-1, keepdim=True).clamp_min(1e-9)
    assert not torch.allclose(unit[0], unit[1], atol=1e-2) and not write["random"][:, ~rows].any()


def test_a_change_that_continues_stops_the_run(transformer, monkeypatch):
    monkeypatch.setattr(StateEdit, "active", lambda self, context: context.branch == "cond")
    record = composition()["scenes"]
    with pytest.raises((RuntimeError, KeyError)):
        compile.denoise_with(
            record, transformer, encode, rows_of, [PAIR.generic] * 2, [1, 2], CONFIG, None, torch.float32, "cpu", application=[]
        )


def test_composition_report(tmp_path):
    seeds, labels = range(16, 32), []
    kinds = ["a.orchid", "a.cacao", "a.papaya", "a.lantana"]
    for arm, record in composition().items():
        folder = tmp_path / f"x.{arm}"
        folder.mkdir()
        images = [image(f"x.{arm}", "plants.pool.generic", s) for s in seeds]
        (folder / "images.jsonl").write_text("".join(json.dumps(i) + "\n" for i in images), "utf-8")
        (folder / "intervention.json").write_text(json.dumps(record), "utf-8")
        for n, i in enumerate(images):
            shown = ["a.monstera", "a.fern"] + ([kinds[n % 4]] if arm == "scenes" and n < 8 else [])
            labels.append({"image_id": i["image_id"], "clear": shown})
    (tmp_path / "l.jsonl").write_text("".join(json.dumps(r) + "\n" for r in labels), "utf-8")
    (tmp_path / "u.json").write_text(json.dumps({s: ["a.fern"] for s in seeds}), "utf-8")
    report = score.composition_report(tmp_path, "x", tmp_path / "l.jsonl", tmp_path / "u.json", ["a.monstera"], [])
    rule = report["rule"]
    assert {a: rule[a]["verdict"] for a in ("scenes", "random", "plants")} == {"scenes": "works", "random": "fails", "plants": "fails"}
    assert rule["comparison"] == {"only_scenes": 8, "only_random": 0, "p_value": pytest.approx(1 / 256)}


def test_compose_command_checks_tokens_and_runs_every_arm(tmp_path, monkeypatch):
    done = []

    class Sampler:
        config, record = CONFIG, None

        def __init__(self, *args):
            done.append("model")

    def execute(sampler, experiment, run_id, prompts, seeds, args, root):
        assert sampler.compare_latents_at == 2 and seeds == list(range(16, 32))
        done.append(sampler.record["parameters"]["form"])
        (args.runs / run_id).mkdir()
        sampler.application_file.write_text("{}\n", "utf-8")
        (args.results / experiment / run_id).mkdir(parents=True)

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda path: Tokenizer())
    monkeypatch.setattr(run, "InterventionSampler", Sampler)
    monkeypatch.setattr(run, "check_pair", lambda *args: [])
    monkeypatch.setattr(run, "write_total_progress", lambda *args: None)
    monkeypatch.setattr(run, "execute", execute)
    plan = json.loads((run.Path(run.__file__).parents[2] / "experiments" / "early-composition.json").read_text("utf-8"))
    flags = [f for name in ("weights", "text-encoder", "vae") for f in (f"--{name}", "x")]
    command = ["compose", "--variant", "turbo", *flags, "--tokenizer", str(tmp_path), "--runs", str(tmp_path), "--results", str(tmp_path / "r")]
    # The test tokenizer counts words, so the scenes of the plan have one token too many.
    with pytest.raises(records.RecordError, match="token count"):
        run.main(command)
    assert not done
    plan["early_texts"]["scenes"] = [t.removeprefix("a ") for t in plan["early_texts"]["scenes"]]
    (tmp_path / "plan.json").write_text(json.dumps(plan), "utf-8")
    assert run.main([*command, "--plan", str(tmp_path / "plan.json")]) == 0
    assert done == ["model", "scenes", "random", "plants"]


def test_latent_distance_compares_with_the_unchanged_run(transformer):
    sampler = object.__new__(run.InterventionSampler)
    sampler.text = type("Text", (), {"encode": staticmethod(encode)})
    sampler.transformer, sampler.k2, sampler.config, sampler.uncond = transformer, k2, CONFIG, None
    sampler.dtype, sampler.device, sampler.compare_latents_at = torch.float32, "cpu", 2
    latents = {}
    compile.denoise_with(
        composition()["scenes"], transformer, encode, rows_of, [PAIR.generic] * 2, [1, 2], CONFIG, None, torch.float32, "cpu",
        application=[], latents_at=latents,
    )
    assert sampler._latent_distance([PAIR.generic] * 2, [1, 2], latents[0]) != [0, 0]
    assert min(sampler._latent_distance([PAIR.generic] * 2, [1, 2], latents[2])) > 0
    same = k2.denoise(transformer, latents[0], CONFIG.sigmas()[:3], CONFIG, encode([PAIR.generic] * 2))
    assert sampler._latent_distance([PAIR.generic] * 2, [1, 2], same) == [0, 0]


def test_last_name_tokens_are_selected():
    name = ROWS["name"].rows("name")
    added = plan_rows(ROWS["generic"], ROWS["name"], ("name",), last=1)
    assert added.source[added.select].tolist() == name[-1:] and int(added.mask.sum()) == ROWS["generic"].count + 1
    moved = plan_rows(ROWS["generic"], ROWS["name"], ("name",), "category", 1)
    assert moved.source[moved.select].tolist() == name[-1:] and torch.equal(moved.mask, ROWS["generic"].mask())
    for wrong in (0, len(name)):
        with pytest.raises(ValueError, match="last selects"):
            plan_rows(ROWS["generic"], ROWS["name"], ("name",), last=wrong)


def test_added_rows_close_after_a_block(transformer):
    def run_with(**fields):
        groups = {g: ROWS["name"].rows(g) for g in ("category", "name", "suffix")}
        recorder = attention.AttentionRecorder(groups, [1, 2, 3], [0, 1, 2])
        record = context_place(0, 1, site="block.00.text", donor_image="recipient", **fields)
        out = compile.denoise_with(
            record, transformer, encode, rows_of, [PAIR.generic] * 2, [1, 2], CONFIG, None, torch.float32, "cpu",
            application=[], recorder=recorder,
        )  # fmt: skip
        return out, {(r["block"], r["step"]): r["weight"] for r in recorder.rows if r["group"] == "name" and r["sample"] == 0}

    open_all, seen = run_with()
    assert min(seen[b, s] for b in (1, 2, 3) for s in (0, 1)) > 0
    closed, seen = run_with(until_block=2)
    assert min(seen[b, s] for b in (1, 2) for s in (0, 1)) > 0 and max(seen[3, s] for s in (0, 1, 2)) == 0 == seen[1, 2]
    assert not torch.allclose(open_all, closed, atol=1e-5)
    with pytest.raises(ValueError, match="can be closed"):
        run_with(until_block=0)


def test_minimum_plan_builds_distinct_arms():
    plan = json.loads((run.Path(run.__file__).parents[2] / "experiments" / "place-minimum.json").read_text("utf-8"))
    four = {"generic": PromptRows("g", 3, 0), "name": PromptRows("n", 3, 5)}
    made = design.place_records(PAIR, four, plan["places"])
    assert len({r["intervention_id"] for r in made}) == 4
    for record in made:
        records.validate("intervention", record, record["intervention_id"])


class ComponentSampler:
    """The parts of a sampler that the component measurement uses, on the tiny model."""

    config, dtype, device, uncond = CONFIG, torch.float32, "cpu", None
    text = type("Text", (), {"encode": staticmethod(encode)})
    rows_of = staticmethod(rows_of)

    def __init__(self, transformer):
        self.transformer = transformer
        self.decoder = type("Decoder", (), {"decode": staticmethod(self.decode)})
        self.decoded = 0

    def decode(self, latents, config):
        from PIL import Image

        self.decoded += len(latents)
        return [Image.fromarray((x[:, :3].sigmoid() * 255).byte().numpy()[None].repeat(2, 0)) for x in latents]

    def manifest_for(self, experiment, run_id, seeds, root):
        return {"run_id": run_id, "seeds": seeds}


def test_changes_equal_a_direct_comparison_on_equal_latents(transformer):
    """Compare the shortened passes with complete runs that change only one step."""
    names, seeds = ["a heliconia", "a bicycle"], [4, 5]
    reader = components.Reader(ComponentSampler(transformer), PAIR.generic, [2, 3], [1, 2])
    found = reader.changes(seeds, names, "block.01.text")
    assert set(found) == {(b, t) for b in (2, 3) for t in (1, 2)} and found[2, 1].shape[:2] == (2, 2)
    plain = generic_images(transformer, seeds)
    for k, name in enumerate(names):
        pair = design.Pair("plants.x", PAIR.generic, name, name, name)
        for step in (1, 2):
            place = {"site": "block.01.text", "first_step": step, "last_step": step, "groups": ["name"], "donor_image": "recipient"}
            record = design.place_records(pair, {"generic": rows_of(PAIR.generic, PAIR.generic), "name": rows_of(PAIR.generic, pair.text("name"))}, [place, {**place, "groups": ["category", "suffix"]}])[0]
            recorder = attention.AttentionRecorder({g: [] for g in ("category", "name", "suffix")}, [2, 3], [step])
            compile.denoise_with(
                record, transformer, encode, rows_of, [PAIR.generic] * 2, seeds, CONFIG, None, torch.float32, "cpu",
                application=[], recorder=recorder,
            )  # fmt: skip
            for block in (2, 3):
                expected = (recorder.images[block].float() - plain[block, step].float()).mean(1).double()
                torch.testing.assert_close(found[block, step][k], expected, atol=1e-5, rtol=1e-3)
                assert expected.norm() > 1e-4


def generic_images(transformer, seeds):
    noise, cond = k2.initial_noise(seeds, CONFIG, torch.float32, "cpu"), encode([PAIR.generic] * len(seeds))
    captures = [Capture(f"block.{b:02d}.image") for b in range(4)]
    with torch.no_grad(), Session(transformer, cond, captures=captures) as session:
        k2.denoise(session, noise, CONFIG.sigmas(), CONFIG, cond)
    return {(int(site[6:8]), step): state for (site, _, step), state in session.states.items()}


def test_directions_leave_out_the_common_change_and_compare_halves():
    generator = torch.Generator().manual_seed(0)
    common, own = torch.randn(1, 1, 32, generator=generator) * 50, torch.eye(3, 32)[:, None] * 4
    noise = torch.randn(3, 8, 32, generator=generator) * 0.05
    units, found = components.directions((common + own + noise).double())
    # Each contrast is its own axis minus half of the two others.
    expected = own[:, 0] - (own.sum(0) - own[:, 0]) / 2
    assert ((units * expected).sum(1) / expected.norm(dim=1)).min() > 0.99 and min(found["half_cosine"]) > 0.98
    assert found["length"] == pytest.approx(expected.norm(dim=1).tolist(), rel=0.05)
    along = torch.tensor(found["change_along"])
    assert along.shape == (3, 8, 3)
    assert found["mean_change_along"] == pytest.approx([float(along[k, :, k].mean()) for k in range(3)])
    # The whole change also holds what all names share. Only the contrasted change has the scale of the direction.
    assert found["mean_contrast_along_other_half"] == pytest.approx(found["length"], rel=0.05)
    assert recheck.contrast_along_other_half(found) == pytest.approx(found["mean_contrast_along_other_half"], rel=1e-6)
    assert min(found["raw_length"]) > 10 * max(found["length"])
    assert torch.tensor(found["raw_cosine_between_kinds"]).min() > 0.9 > 0 > torch.tensor(found["cosine_between_kinds"]).min()
    unrelated = torch.randn(3, 8, 400, generator=generator).double()
    noisy = components.directions(unrelated)[1]
    assert recheck.contrast_along_other_half(noisy) == pytest.approx(noisy["mean_contrast_along_other_half"], rel=1e-6)
    assert max(map(abs, components.directions(unrelated)[1]["half_cosine"])) < 0.4
    with pytest.raises(ValueError, match="no length"):
        components.directions(torch.ones(3, 8, 4).double())
    mean, highest = components.summary(torch.arange(100.0)[None, None], 0.05)
    assert mean.item() == 49.5 and highest.item() == 97


def test_contrast_couples_unrelated_kinds():
    changes = torch.eye(5, 32)[:, None].expand(5, 4, 32).double()
    assert components.contrast(changes).sum(0).abs().max() < 1e-12
    cosine = torch.tensor(components.directions(changes)[1]["cosine_between_kinds"])
    assert cosine[0, 1:].tolist() == pytest.approx([-1 / 4] * 4)


def test_highest_positions_separate_fixed_places_from_images():
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(6, 2, 400, generator=generator) * 0.1
    # The first kind has a border that is high in every image. One image has a high place inside.
    grid = values.view(6, 2, 20, 20)
    grid[:, 0, 0] += 50
    grid[2, 0, 5, 4:14] += 5
    found = components.positions(values, 0.025, (20, 20))
    highest, centered = components.summary(values, 0.025)[1], torch.tensor(found["highest_centered"])
    assert found["border_expected"] == pytest.approx(76 / 400)
    assert found["border_share"]["raw"][0] == 1 and found["border_share"]["raw"][1] < 0.5
    assert found["border_share"]["centered"][0] < 0.5
    assert centered[:, 0].argmax() == 2 and centered[2, 0] > 4 and centered[[0, 1, 3, 4, 5], 0].max() < 1
    assert highest[:, 0].min() > 49 and highest[2, 0] < 51
    for wrong in (values[:1], values[..., :-1]):
        with pytest.raises(ValueError, match="two seeds"):
            components.positions(wrong, 0.025, (20, 20))


def known_images(folder, sampler, seeds, size=2):
    """Write the records of generic images as a finished run leaves them."""
    folder.mkdir()
    rows = []
    for start in range(0, len(seeds), size):
        batch = seeds[start : start + size]
        noise = k2.initial_noise(batch, CONFIG, torch.float32, "cpu")
        latents = k2.denoise(sampler.transformer, noise, CONFIG.sigmas(), CONFIG, encode(["tropical plants"] * size))
        for index, (seed, picture) in enumerate(zip(batch, sampler.decode(latents, CONFIG))):
            picture.save(folder / "x.png")
            row = {**image("known", "tropical-plants.generic", seed), "batch_id": f"b{batch[0]}", "batch_size": size, "batch_index": index}
            rows.append({**row, "sha256": hashlib.sha256((folder / "x.png").read_bytes()).hexdigest()})
    (folder / "x.png").unlink()
    records.append("image", folder / "images.jsonl", rows)
    source = run.Path(run.__file__).parents[2] / "results" / "krea2-gap-check"
    prompt = json.loads((source / "prompts.jsonl").read_text("utf-8").splitlines()[0])
    (folder / "prompts.jsonl").write_text(json.dumps(prompt) + "\n", "utf-8")
    (folder / "manifest.json").write_text((source / "manifest.json").read_text("utf-8"), "utf-8")
    return rows


@pytest.mark.parametrize("matches", [True, False])
def test_components_measure_only_after_an_exact_replay(transformer, tmp_path, monkeypatch, matches):
    sampler = ComponentSampler(transformer)
    with torch.no_grad():
        rows = known_images(tmp_path / "known", sampler, [16, 17, 18, 19])
    if not matches:
        rows[2]["sha256"] = "0" * 64
        (tmp_path / "known" / "images.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    sampler.decoded = 0
    monkeypatch.setattr(run, "InterventionSampler", lambda *a: sampler)
    monkeypatch.setattr(run, "check_pair", lambda *a: [])
    plan = json.loads((run.Path(run.__file__).parents[2] / "experiments" / "latent-components.json").read_text("utf-8"))
    plan.update(site="block.00.text", blocks=[1, 3], steps=[1, 2], direction_seeds=[40, 41, 42, 43], batch_size=2)
    (tmp_path / "plan.json").write_text(json.dumps(plan), "utf-8")
    flags = [f for name in ("weights", "text-encoder", "vae") for f in (f"--{name}", "x")]
    paths = ["--plan", str(tmp_path / "plan.json"), "--known", str(tmp_path / "known"), "--runs", str(tmp_path / "runs"), "--results", str(tmp_path / "out")]
    assert run.main(["components", "--variant", "turbo", *flags, *paths]) == (0 if matches else 1)
    # Only the known images are decoded, and none is saved.
    assert sampler.decoded == 4 and not list(tmp_path.rglob("*.png"))
    out = tmp_path / "out" / "krea2-latent-kinds"
    found = json.loads((out / "components.turbo.json").read_text("utf-8"))
    assert [r["equal"] for r in found["replay"]] == [True, True, matches, True]
    progress = (tmp_path / "runs" / "krea2-latent-kinds.turbo.progress.txt").read_text("utf-8")
    if not matches:
        assert "cells" not in found and not list(out.glob("*.npz")) and "stopped" in progress
        return
    assert "finished" in progress and "done: 100%" in progress
    maps = np.load(out / "positions.turbo.npz")
    assert maps["axes"].tolist() == ["block", "step", "kind", "seed", "position"] and maps["projection"].shape == (2, 2, 7, 4, 16)
    cell = found["cells"][3]
    assert (cell["block"], cell["step"]) == (3, 2)
    assert maps["seed"].tolist() == [16, 17, 18, 19] and maps["grid"].tolist() == [4, 4] and maps["kind"].tolist() == list(plan["kinds"])
    values = maps["projection"][1, 1].swapaxes(0, 1)
    np.testing.assert_allclose(values.mean(-1), cell["components"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(values.max(-1), cell["highest"], rtol=1e-5)
    np.testing.assert_allclose((values - values.mean(0)).max(-1), cell["highest_centered"], rtol=1e-3, atol=1e-5)
    # The stored files give the same values again, with the labels of the images added.
    (tmp_path / "labels.json").write_text(json.dumps({"shown": [16, 18], "absent": [17, 19]}), "utf-8")
    command = [str(out / "components.turbo.json"), str(out / "positions.turbo.npz"), "--labels", str(tmp_path / "labels.json"), "--output", str(tmp_path / "again.json")]
    assert recheck.main(command) == 0
    again = json.loads((tmp_path / "again.json").read_text("utf-8"))["cells"][3]
    np.testing.assert_allclose(again["highest_centered"], cell["highest_centered"], atol=1e-3)
    assert again["border_share"]["raw"] == pytest.approx(cell["border_share"]["raw"], abs=1e-4)
    expected = cell["directions"]["mean_contrast_along_other_half"]
    np.testing.assert_allclose(again["mean_contrast_along_other_half"], expected, rtol=1e-3, atol=1e-3)
    area = np.mean([a > b for a in values[[0, 2], 0].mean(-1) for b in values[[1, 3], 0].mean(-1)])
    assert again["separation"]["mean"]["monstera"]["area"] == pytest.approx(area)
    # Rebuild one direction and one projection without the tool.
    changes = components.Reader(sampler, "tropical plants", [1, 3], [1, 2]).changes([40, 41, 42, 43], list(plan["kinds"].values()), "block.00.text")
    unit = components.contrast(changes[3, 2])[1]
    noise, cond = k2.initial_noise([18, 19], CONFIG, torch.float32, "cpu"), encode(["tropical plants"] * 2)
    with torch.no_grad(), Session(transformer, cond, captures=[Capture("block.03.image")]) as session:
        k2.denoise(session, noise, CONFIG.sigmas(), CONFIG, cond)
    expected = session.states["block.03.image", "cond", 2].double() @ (unit / unit.norm())
    np.testing.assert_allclose(values[2:, 1], expected.numpy(), rtol=1e-3, atol=1e-4)


def test_measured_latents_must_equal_the_replay(transformer):
    reader = components.Reader(ComponentSampler(transformer), PAIR.generic, [1], [1])
    reader.replay([1, 2])
    units = {(1, 1): torch.eye(2, transformer.config.attention_head_dim * transformer.config.num_attention_heads)}
    reader.projections([1, 2], units)
    reader.started[2, 1][0, 0] += 1e-3
    with pytest.raises(RuntimeError, match="seed 2"):
        reader.projections([1, 2], units)


def test_component_plan_uses_no_held_out_concept():
    root = run.Path(run.__file__).parents[2]
    plan = json.loads((root / "experiments" / "latent-components.json").read_text("utf-8"))
    batches = run.known_batches(root / "results" / "krea2-gap-check", "tropical-plants.generic", "tropical plants")
    assert [i["seed"] for b in batches for i in b] == list(range(16, 40)) and {len(b) for b in batches} == {4}
    assert not set(plan["direction_seeds"]) & set(range(16, 40))
    others = [json.loads(p.read_text("utf-8")) for p in (root / "concepts").glob("*.json")]
    closed = {c["prompt_name"] for h in others for c in h["concepts"] if h["split"] != "development" or c["withheld"]}
    assert not closed & set(plan["kinds"].values())
