"""The encoder's own choice as conditioning of images, on tiny random models."""

import json
import zipfile
from types import SimpleNamespace

import pytest
import torch

from semantic_expansion import contract, records
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots import recurrence_images as images
from semantic_expansion.slots import relations
from tests.test_slot_encoder_choice import Letters
from tests.test_slot_transfer import Text, tiny_sampler
from tests.test_slots import encoder_model

PLAN = json.loads(images.PLAN.read_text())
ENTRIES = [{"split": "test", "prompt": p, "names": ["x"], "domain": p} for p in ("a cat", "a dog")]
SMALL = {**PLAN, "categories": [0, 1], "rows": 3, "text_rows": 40, "images": 11, "judgment only": {str(i): {"prompt": e["prompt"]} for i, e in enumerate(ENTRIES)}}


class Padded(Text):
    """One token per character, and the layout of Krea 2 with 40 rows."""

    PREFIX, SUFFIX = "draw: ", " end"
    prompt_template_encode_num_suffix_tokens = 4

    def __init__(self, model):
        super().__init__(model)
        self.tokenizer = Letters()

    def encode(self, texts):
        layout = images.Layout(self, 40)
        return layout(layout.ids(texts[0]))


@pytest.fixture
def sampler():
    return tiny_sampler(Padded(encoder_model().float()))


def test_plan_follows_the_fixed_draw_and_the_blind_letters_cover_it():
    contract.check_plan(PLAN["evaluation"])
    entries = relations.load(relations.ENTRIES)
    judged = [r["category"] for r in json.loads(images.SEEDED.read_text()) if r["part"] == before.UNSEEN]
    assert PLAN["categories"] == images.draw_categories(judged, entries, PLAN["rule"], 5) and len(judged) == 132
    for c in PLAN["categories"]:
        about = PLAN["judgment only"][str(c)]
        assert about["prompt"] == entries[c]["prompt"] and set("".join(about["letters"].values())) <= set("VGWU")


def test_layout_reads_rows_like_tokens(sampler):
    layout = images.Layout(sampler.text, 40)
    ids = layout.ids("a cat, fat")
    whole, parts = layout(ids), layout(ids[:-3], layout.table[ids[-3:]])
    torch.testing.assert_close(whole.embeds, parts.embeds)
    assert torch.equal(whole.mask, parts.mask) and int(whole.mask.sum()) == len(ids) + 4 and bool(whole.mask[0, -4:].all())
    # The same rows without padding
    out = layout.model(input_ids=torch.tensor([layout.start + ids + layout.tail]), output_hidden_states=True).hidden_states
    real = whole.embeds[0][whole.mask[0]]
    for k, i in enumerate(images.krea2.TAP_LAYERS):
        torch.testing.assert_close(real[:, k], out[i][0, len(layout.start) :], atol=1e-4, rtol=1e-3)


def test_allocation_has_30_images_in_both_cases():
    none = {(arm, c): False for arm in images.ARMS[1:] for c in PLAN["categories"]}
    count = lambda jobs, arm: sum(j[1] == arm for j in jobs)
    even = images.allocate(True, none, PLAN)
    assert len(even) == 30 and all(count(even, a) == 10 for a in ("generic", "strongest", "mixed")) and count(even, "text") == 0
    assert {(j[0], j[3]) for j in even if j[1] == "generic"} == {(j[0], j[3]) for j in even if j[1] == "mixed"}
    usual = images.allocate(False, none, PLAN)
    assert [count(usual, a) for a in images.ARMS] == [5, 10, 10, 5] and len({j[3] for j in usual}) == 1
    some = images.allocate(False, none | {("strongest", 196): True, ("text", 196): True}, PLAN)
    assert [count(some, a) for a in images.ARMS] == [5, 9, 9, 7] and len(set(some)) == 30


def test_run_and_pack(sampler, tmp_path, monkeypatch):
    seeded = tmp_path / "seeded.json"
    seeded.write_text(json.dumps([{"category": c, "strength": 0.5} for c in (0, 1)]))
    monkeypatch.setattr(images, "SEEDED", seeded)
    monkeypatch.setattr(images.residual, "reserved", lambda e: set())
    args = SimpleNamespace(minutes=60, out=tmp_path)
    assert images.run(args, SMALL, sampler, ENTRIES) == 0
    run = tmp_path / images.RUN_ID
    paths, chosen = (json.loads((run / f"{n}.json").read_text()) for n in ("paths", "choices"))
    assert images.largest(paths["strongest rows against their own token ids"]) == 0 == paths["largest difference of the floor"]
    assert len(chosen) == 6 and all(x["mixed"]["rows"] <= 3 for x in chosen.values())
    rows = records.load("image", run / "images.jsonl")
    assert [r["prompt_id"] for r in rows] == paths["images"] and all(r["status"] == "ok" for r in rows)
    # An image equals the native path from noise
    key = next(k for k in paths["images"] if ".generic" in k)
    config, k2 = sampler.config, images.krea2
    want = k2.denoise(sampler.transformer, k2.initial_noise([2111], config, sampler.dtype, "cpu"), config.sigmas(), config, sampler.text.encode(["a cat"]))
    sampler.decoder.decode(want, config)[0].save(tmp_path / "native.png")
    from PIL import Image

    assert list(Image.open(tmp_path / "native.png").getdata()) == list(Image.open(run / "images" / f"{key}.png").getdata())
    images.pack(run, tmp_path / "blind.zip", SMALL, 16)
    with zipfile.ZipFile(tmp_path / "blind.zip") as z:
        assert len([n for n in z.namelist() if n.endswith(".png")]) == len(rows)
        assert set(json.loads(z.read("open-last/references.json"))) == {"a cat", "a dog"}


def test_score_counts_a_shared_image_twice_and_keeps_bad_choices():
    keys = [images.key_of(*j) for j in images.allocate(False, {(a, c): c in (196, 446) and a != "mixed" for a in images.ARMS[1:] for c in PLAN["categories"]}, PLAN)]
    key, first, second = {"images": {}}, [], []
    chosen = {f"{c}.{s}": {a: {"answer": PLAN["judgment only"][str(c)]["choices"][a][s - 1]} for a in ("strongest", "mixed")} for c in PLAN["categories"] for s in (1, 2)}
    for n, k in enumerate(keys):
        image, (c, arm, _) = f"i{n}", k.split(".")
        key["images"][image] = {"prompt_id": k}
        about = PLAN["judgment only"][c]
        own = about["choices"]["mixed" if arm[:-1] == "mixed" else "strongest"][int(arm[-1]) - 1].lower() if arm != "generic" else "default"
        first.append({"image_id": image, "kind": own, "level": "confirmed", "valid": True, "in_category": "yes", "hybrid": False, "invented": False, "morphology": "correct", "quality": "good", "others": [], "background": ""})
        second += [{"image_id": image, "name": m, "recognizable": "yes" if m.lower() == own else "no", "morphology": "correct"} for m in about["names"]]
    paths = {"one conditioning for both semantic seeds": {f"{c}.{a}": c in (196, 446) and a != "mixed" for a in images.ARMS[1:] for c in PLAN["categories"]}}
    got = images.score(first, second, [], key, paths, chosen, PLAN)
    hard = got["arms"]["strongest"]["all requests"]
    assert (hard["requests"], hard["answer recognizable"], hard["valid answers"], hard["new kinds"]) == (10, 10, 8, 8)
    assert got["requests"]["196.2.strongest"]["image counted for both seeds"] and not got["requests"]["196.1.strongest"]["image counted for both seeds"]
    assert got["verdict"] == {"transmission": "the choice arrives as well as the text", "coverage": "wider", "mixed rows": "no difference shown"}
