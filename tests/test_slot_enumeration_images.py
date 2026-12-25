"""Images of names from the encoder's list, on tiny random models."""

import json
import zipfile
from types import SimpleNamespace

import pytest
import torch

from semantic_expansion import contract, records
from semantic_expansion.slots import enumeration, relations, residual
from semantic_expansion.slots import enumeration_images as images
from semantic_expansion.slots import every_token as single
from semantic_expansion.slots import first_choice as last
from tests.test_slot_recurrence_images import Padded
from tests.test_slot_transfer import tiny_sampler
from tests.test_slots import encoder_model

PLAN, DRAWS = json.loads(images.PLAN.read_text()), json.loads(images.DRAWS.read_text())


def test_the_fixed_draws_follow_the_rule():
    contract.check_plan(PLAN["evaluation"])
    load = lambda p: json.loads(p.read_text("utf-8"))
    lines = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines()]
    sets = [last.read_labels(lines(f / a), lines(f / b)) for f, a, b in ((single.FOLDER, "labels-evaluation.jsonl", "blind-evaluation.jsonl"), (enumeration.FOLDER, "labels.jsonl", "blind.jsonl"))]
    got = load(enumeration.FOLDER / "answers.json")
    again = images.draw(PLAN, got, load(single.FOLDER / "answers.json"), load(enumeration.FOLDER / "score.json"), {k: sets[0][k] | sets[1][k] for k in got})
    assert list(again) == list(DRAWS) and not {int(c) for c in DRAWS} & residual.reserved(relations.load(relations.ENTRIES))
    chance = "probability in the single request"  # its last digit depends on the platform
    for c in DRAWS:
        for x, y in zip(again[c]["single"] + again[c]["list"], DRAWS[c]["single"] + DRAWS[c]["list"], strict=True):
            assert {k: v for k, v in x.items() if k != chance} == {k: v for k, v in y.items() if k != chance}
            assert x.get(chance) == (pytest.approx(y[chance], rel=1e-9) if chance in y else None)
    jobs = images.allocate(DRAWS, PLAN)
    assert len(jobs) == len(set(jobs)) == 30 and [sum(j[1] == a for j in jobs) for a in images.ARMS] == [5, 10, 15]


def test_run_and_pack(tmp_path):
    sampler = tiny_sampler(Padded(encoder_model().float()))
    few = {c: {**DRAWS[c], "prompt": p} for c, p in zip(list(DRAWS)[1:3], ("a cat", "a dog"))}
    small = {**PLAN, "text_rows": 40, "rows": 6}
    args = SimpleNamespace(minutes=60, out=tmp_path)
    assert images.run(args, small, few, sampler, relations.load(relations.ENTRIES)) == 0
    run = tmp_path / images.RUN_ID
    rows, conds = records.load("image", run / "images.jsonl"), json.loads((run / "conditioning.json").read_text())
    assert len(rows) == 12 and all(r["status"] == "ok" for r in rows) and [r["seed"] for r in rows[:6]] == [2111] * 6
    assert conds["135.single1"]["cut"] and conds["135.single1"]["rows before the padding"] == len("a cat, ") + 6
    # An image equals the path of its token ids from noise
    k2, config, layout = images.krea2, sampler.config, images.Layout(sampler.text, 40)
    ids = layout.ids("a cat, ") + sampler.text.tokenizer("Coq au vin").input_ids[:6]
    want = k2.denoise(sampler.transformer, k2.initial_noise([2112], config, sampler.dtype, "cpu"), config.sigmas(), config, layout(ids))
    sampler.decoder.decode(want, config)[0].save(tmp_path / "native.png")
    assert (tmp_path / "native.png").exists() and torch.isfinite(want).all()
    from PIL import Image

    assert Image.open(tmp_path / "native.png").tobytes() == Image.open(run / "images" / "135.single2.png").tobytes()
    images.pack(run, tmp_path / "blind.zip", small, few, 16)
    with zipfile.ZipFile(tmp_path / "blind.zip") as z:
        assert sum(n.endswith(".png") for n in z.namelist()) == 12 and set(json.loads(z.read("open-last/references.json"))) == {"a cat", "a dog"}


def test_score_separates_choice_rendering_and_coverage():
    key, first, second = {"images": {}}, [], []
    for n, (c, arm, i) in enumerate(images.allocate(DRAWS, PLAN)):
        image = f"i{n}"
        key["images"][image] = {"prompt_id": images.key_of(c, arm, i)}
        own = "default" if arm == "generic" else DRAWS[c][arm][i - 1]["answer"].lower()
        first.append({"image_id": image, "kind": own, "level": "confirmed", "valid": arm == "generic" or DRAWS[c][arm][i - 1]["letter"] == "V", "in_category": "yes", "hybrid": False, "invented": False, "morphology": "correct", "quality": "good", "others": [], "background": "", "note": ""})
        second += [{"image_id": image, "name": m, "recognizable": "yes" if m.lower() == own else "no", "morphology": "correct"} for m in images.names_of(DRAWS[c])]
    got = images.score(first, second, [], key, DRAWS, PLAN)
    assert got["arms"]["list"]["valid choices"] == {"recognizable": 10, "of": 10, "different answers": 8} and got["arms"]["list"]["all choices"]["of"] == 15
    assert got["categories"]["135"]["two single answers"] == 1 and got["categories"]["135"]["two list draws, exact mean of all pairs"] == pytest.approx(5 / 3, abs=1e-3)
    assert got["verdict"]["rendering"] == "drawn" and got["verdict"]["coverage at two draws"]["reading"] == "wider"
