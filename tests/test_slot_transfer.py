"""Contract tests for the tap transfer on tiny random models. They say nothing about Krea 2."""

import json
import zipfile
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import inventory, objectives, train, transfer
from tests.test_slots import FUSION, encoder_model, tiny_splits
from tests.test_slots import Text as Words

PLAN = json.loads((contract.ROOT / "experiments" / "tap-transfer.json").read_text())
LATE = transfer.positions(PLAN["late_taps"])


class Text(Words):
    """The tiny encoder with the padded layout ``[prompt | padding | suffix]`` of Krea 2."""

    prompt_template_encode_num_suffix_tokens = 2

    def encode(self, texts):
        (text,) = texts
        ids = self.tokenizer(self.PREFIX + text).input_ids
        tail = self.tokenizer(self.SUFFIX).input_ids
        before, length = len(self.tokenizer(self.PREFIX).input_ids), 16
        with torch.no_grad():
            out = self.text_encoder(input_ids=torch.tensor([ids + tail]), output_hidden_states=True).hidden_states
        taps = torch.stack([out[i] for i in krea2.TAP_LAYERS], dim=2)[:, before:]
        n = len(ids) - before
        embeds, mask = torch.zeros(1, length, *taps.shape[2:]), torch.zeros(1, length, dtype=torch.bool)
        embeds[:, :n], embeds[:, -2:] = taps[:, :n], taps[:, n:]
        mask[:, :n] = mask[:, -2:] = True
        return krea2.TextConditioning(embeds, mask)


@pytest.fixture
def text():
    return Text(encoder_model())


def test_the_plan_passes_the_contract_and_names_no_withheld_plant():
    contract.check_plan(PLAN["evaluation"])
    plants = {c["concept_id"].split(".")[-1].replace("-", " "): c for c in contract.load_hierarchies()["tropical-plants"]["concepts"]}
    assert set(PLAN["states"]) <= set(plants) and not any(plants[n]["withheld"] for n in PLAN["states"])
    prompts, interventions = transfer.definitions(PLAN)
    assert len(prompts) == len(interventions) == 8 and len({p["text"] for p in prompts}) == 1
    late = next(i for i in interventions if i["intervention_id"] == "cacao.late")["parameters"]
    assert late["name_layers"] == PLAN["late_taps"] and len(late["neutral_layers"]) == 8


def test_mixing_takes_each_tap_from_one_source():
    name, neutral = torch.ones(3, 12, 5), torch.zeros(3, 12, 5)
    late = transfer.mix(name, neutral, "late", LATE)
    assert late[:, LATE].eq(1).all() and late.sum() == 3 * 4 * 5
    assert torch.equal(late + transfer.mix(name, neutral, "early", LATE), name)
    assert torch.equal(transfer.mix(name, neutral, "name", LATE), name) and not transfer.mix(name, neutral, "neutral", LATE).any()


def test_arms_differ_only_in_the_added_rows(text):
    cond, rows = transfer.conditions(text, "tropical plants", "red cacao", "in general", LATE)
    assert rows == slice(3, 5) and cond.embeds.shape[:2] == (4, 16)
    assert (cond.mask == cond.mask[0]).all()
    same = torch.ones(16, dtype=torch.bool)
    same[rows] = False
    assert all(torch.equal(cond.embeds[0, same], e[same]) for e in cond.embeds)
    named, bare = text.encode(["tropical plants, red cacao"]), text.encode(["tropical plants"])
    assert torch.equal(cond.embeds[0, rows], named.embeds[0, rows])
    # The closing rows have not read the added words.
    assert torch.equal(cond.embeds[0, -2:], bare.embeds[0, -2:]) and not torch.equal(named.embeds[0, -2:], bare.embeds[0, -2:])


def test_unequal_token_counts_are_refused(text):
    plan = {"prompt": "tropical plants", "images": {"x": "red cacao"}, "states": [], "neutral": {"2": "in general"}}
    assert transfer.aligned(text.tokenizer, text.PREFIX, plan)["red cacao"]["neutral"] == "in general"
    for neutral in ({"3": "in general"}, {"2": "in"}):
        with pytest.raises(ValueError):
            transfer.aligned(text.tokenizer, text.PREFIX, {**plan, "neutral": neutral})


def test_consistency_notices_taps_from_two_sources():
    g = torch.Generator().manual_seed(0)
    lift = torch.randn(12, 6, 8, generator=g)
    make = lambda n: torch.einsum("nr,krd->nkd", torch.randn(n, 6, generator=g), lift)  # noqa: E731
    found = transfer.Consistency([make(2) for _ in range(120)], LATE, weight=1e-3)
    a, b = make(40), make(40)
    assert found.error(a).max() < 0.2 and found.natural.max() < 0.2
    assert found.error(transfer.mix(a, b, "late", LATE)).median() > 0.8


def test_group_effects_add_up_for_a_linear_reading():
    g = torch.Generator().manual_seed(1)
    weight, name, neutral = torch.randn(12, generator=g), torch.randn(2, 12, 64, generator=g), torch.randn(2, 12, 64, generator=g)
    linear = transfer.group_effects(lambda t: torch.einsum("nkd,k->nd", t.float(), weight), name, neutral, LATE)
    assert linear["interaction"] < 1e-5 and abs(linear["early"]["along_name"] + linear["late"]["along_name"] - 1) < 1e-5
    assert abs(sum(linear["one_tap_along_name"]) - 1) < 1e-5 and 0.8 < linear["late"]["size"] / linear["late"]["random_size"] < 1.25
    curved = transfer.group_effects(lambda t: torch.einsum("nkd,k->nd", t.float(), weight) ** 2, name, neutral, LATE)
    assert curved["interaction"] > 0.1


def test_states_of_all_forms_are_read(text, monkeypatch):
    from diffusers import Krea2Transformer2DModel

    monkeypatch.setattr(train.Judge, "_margin", lambda self: 0.6)
    torch.manual_seed(1)
    encoder = train.Encoder(text, Krea2Transformer2DModel(**FUSION).eval().text_fusion)
    judge = train.Judge(train.encode(encoder, tiny_splits(), log=lambda _: None), 4)
    plan = {"prompt": "tropical plants", "late_taps": PLAN["late_taps"], "states": ["u", "v", "w"], "neutral": {"1": "generally"}, "images": {}}
    natural = [(c.prompt, n) for c in tiny_splits()["train"] for n in c.names]
    found = transfer.StateTest(encoder, judge, plan, natural).run(transfer.aligned(encoder.tokenizer, encoder.prefix, plan))
    arms = found["names"]["u"]["arms"]
    assert arms["name"]["along_name"] == pytest.approx(1) and arms["neutral"]["along_name"] == pytest.approx(0)
    assert arms["name"]["distance_to_name"] == 0 and arms["neutral"]["distance_to_neutral"] == 0
    assert len(arms["late"]["tap_length_rank"]) == 12 and 0 <= found["mean"]["late"]["reads_as_the_name"] <= 1
    json.dumps(found)


def test_the_budget_counts_loading_and_the_longest_batch():
    now = [100.0]
    budget = transfer.Budget(10, started=0.0, reserve=40, clock=lambda: now[0])
    assert budget.allows_batch()
    budget.note(100)
    now[0] = 429
    assert budget.allows_batch()
    now[0] = 431
    assert not budget.allows_batch()


def tiny_sampler(text):
    from diffusers import Krea2Transformer2DModel

    torch.manual_seed(2)
    config = krea2.SamplingConfig(steps=2, guidance=0.0, mu=1.15, width=64, height=64)
    decoder = SimpleNamespace(decode=lambda x, c: [Image.new("RGB", (64, 64), tuple(int(v) for v in (i[:3, 0] * 40 + 128).clamp(0, 255))) for i in x])
    return SimpleNamespace(text=text, transformer=Krea2Transformer2DModel(**FUSION).eval(), config=config, dtype=torch.float32, device="cpu", decoder=decoder)


def test_images_come_in_complete_comparisons_and_the_copies_are_blind(text, tmp_path):
    words = {n: {"neutral": "generally"} for n in PLAN["images"].values()}
    sampler, prompts = tiny_sampler(text), transfer.definitions(PLAN)[0]
    calls = []
    budget = SimpleNamespace(allows_batch=lambda: len(calls) < 3, note=calls.append, elapsed=lambda: 0.0)
    stage = transfer.generate_images(sampler, PLAN, words, tmp_path, budget, log=lambda _: None)
    images = records.load("image", tmp_path / "images.jsonl")
    assert len(images) == 12 and [i["seed"] for i in images] == [2104] * 8 + [2105] * 4
    assert {i["prompt_id"] for i in images} == {p["prompt_id"] for p in prompts}
    assert stage[0]["after_text_stage"]["name"] == {"along_name": pytest.approx(1), "distance_to_name": 0}
    assert not sampler.transformer.txt_in._forward_hooks
    # The complete name arm equals a run of its own conditioning.
    digest = transfer.pack(tmp_path, tmp_path / "blind.zip", size=32)
    with zipfile.ZipFile(tmp_path / "blind.zip") as archive:
        assert sorted(archive.namelist()) == [*(f"img{i:03d}.png" for i in range(12)), "key.sha256"]
        assert archive.read("key.sha256").decode().strip() == digest
        assert not any(w in archive.read(n) for n in archive.namelist() for w in (b"cacao", b"lantana", b"neutral"))
    key, pairs = (json.loads((tmp_path / n).read_text()) for n in ("key.json", "pairs.json"))
    assert len(pairs) == 9
    for image, reference in pairs.items():
        a, b = key["images"][image], key["images"][reference]
        assert b["prompt_id"] == a["prompt_id"].split(".")[0] + ".neutral" and a["seed"] == b["seed"]
    with pytest.raises(FileExistsError):
        transfer.pack(tmp_path, tmp_path / "again.zip")


@pytest.mark.parametrize(
    "counts, expected",
    [((8, 7, 0, 0), ("valid", "carries the plant", "no transfer shown")), ((6, 5, 2, 1), ("valid", "partial", "partial")),
     ((5, 8, 8, 0), ("failed", "inconclusive", "inconclusive")), ((8, 8, 0, 2), ("failed", "inconclusive", "inconclusive"))],
)  # fmt: skip
def test_the_verdict_needs_a_valid_control(counts, expected):
    hits = {arm: [i < n for i in range(8)] for arm, n in zip(transfer.ARMS, counts)}
    assert tuple(transfer.verdict(hits).values()) == expected
    assert transfer.verdict({arm: x[:6] for arm, x in hits.items()})["late"] == "not read"


def test_labels_are_joined_with_the_key():
    places = [(p, a, s) for p in ("cacao", "lantana") for a in transfer.ARMS for s in range(2104, 2108)]
    key = {"images": {f"img{i:03d}": {"prompt_id": f"{p}.{a}", "seed": s} for i, (p, a, s) in enumerate(places)}}
    level = lambda p, a, s: {"name": "confirmed", "late": "probable" if s == 2104 else "confirmed"}.get(a)  # noqa: E731
    labels = [{"image_id": f"img{i:03d}", **{f: [f"tropical-plants.{p}"] if level(p, a, s) == f else [] for f in ("confirmed", "probable", "ambiguous")}}
              for i, (p, a, s) in enumerate(places)]  # fmt: skip
    found = transfer.score(labels, key, PLAN)
    assert found["confirmed"]["counts"] == {"name": 8, "late": 6, "early": 0, "neutral": 0}
    assert found["with_probable"]["counts"]["late"] == 8 and found["levels"]["cacao"]["late"]["2104"] == "P"
    assert found["confirmed"]["verdict"] == {"control": "valid", "late": "carries the plant", "early": "no transfer shown"}


def test_objectives_are_compared_on_names_that_they_do_not_know():
    g, rows = torch.Generator().manual_seed(0), {}
    shared = 3 * torch.randn(1, 64, generator=g)
    for c in range(6):
        centre = shared + 4 * torch.randn(1, 64, generator=g)
        rows[f"c{c}"] = {"split": "train", "names": {f"n{c}.{i}": {"w": centre + 6 * torch.randn(1, 64, generator=g)} for i in range(16)}}
    found = objectives.compare(rows, lambda s: s)
    s = found["scores"]
    assert found["groups"] == 6 and s["nearest"]["target_names"]["mean"] < 1e-5
    # Balanced assignment prefers the average to valid names that it does not know. The energy distance does not.
    assert s["assignment"]["average"]["unlisted_names_are_better"] == 0 and s["energy"]["average"]["unlisted_names_are_better"] == 1
    # A repeated valid state costs as much as its mean distance to the targets.
    assert s["assignment"]["one_target"]["mean"] == pytest.approx(s["one_replaced"]["one_target"]["mean"], abs=1e-5)


def test_the_run_command_writes_every_record(text, tmp_path, monkeypatch):
    from semantic_expansion import baseline

    rows, splits = None, tiny_splits()
    monkeypatch.setattr(train.Judge, "_margin", lambda self: 0.6)
    sampler = tiny_sampler(text)
    encoder = train.Encoder(text, sampler.transformer.text_fusion)
    rows = train.encode(encoder, splits, log=lambda _: None)
    (tmp_path / "slots").mkdir()
    torch.save(rows, tmp_path / "slots" / "states.pt")
    sampler.manifest = lambda *a: {}
    monkeypatch.setattr(baseline, "Krea2Sampler", lambda *a, **k: sampler)
    monkeypatch.setattr(inventory, "load", lambda: (splits, {}))
    validate = records.validate
    monkeypatch.setattr(records, "validate", lambda kind, r, *a: r if kind == "run_manifest" else validate(kind, r, *a))
    plan = {**PLAN, "neutral": {"1": "generally"}, "states": ["cacao", "u", "v"]}
    args = SimpleNamespace(minutes=600, out=tmp_path / "out", weights="w", text_encoder="t", tokenizer="k", vae="v", slots=tmp_path / "slots", device="cpu")
    assert transfer.run(args, plan) == 0
    folder = tmp_path / "out" / transfer.RUN_ID
    assert len(records.load("image", folder / "images.jsonl")) == 32 and set(json.loads((folder / "states.json").read_text())["names"]) == {"cacao", "lantana", "u", "v"}
    assert set(json.loads((folder / "timing.json").read_text())) >= {"loaded", "states", "images", "end"}
    # A broken state measurement leaves the images.
    monkeypatch.setattr(transfer, "StateTest", None)
    args.out = tmp_path / "second"
    assert transfer.run(args, plan) == 1 and (args.out / transfer.RUN_ID / "states.error.txt").exists()
    assert len(records.load("image", args.out / transfer.RUN_ID / "images.jsonl")) == 32
