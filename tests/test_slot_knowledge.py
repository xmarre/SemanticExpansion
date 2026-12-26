"""Contract tests for the encoder measurement on a tiny random model. They say nothing about Qwen3-VL."""

import json
import re
import sys

import pytest
import torch

from semantic_expansion.slots import inventory, knowledge, knowledge_states, train
from tests.test_slots import Text as SlotText
from tests.test_slots import encoder_model, fusion_model, tiny_splits

OWN = knowledge.forms_of({n: (n,) for n in ("king cobra", "python", "cobra lily", "coral snake")})
OTHER = knowledge.forms_of({"violin": ("violin",)})


class Letters:
    """One token per character."""

    def __call__(self, text):
        return type("Tokens", (), {"input_ids": [min(ord(c), 127) for c in text]})

    def decode(self, ids):
        return "".join(map(chr, ids))


class Text:
    def __init__(self):
        self.text_encoder, self.tokenizer = encoder_model(), Letters()


@pytest.mark.parametrize(
    "text, expected",
    [(" a King Cobra coiled, on", "king cobra"), (": pythons.", "python"), (" a snake", None), (" cobra", None), ("<|im_end|>", None),
     (" a coral snake near a python", "coral snake"), ("\nPython\nviolin", "python")],
)
def test_a_name_is_found_in_the_first_phrase(text, expected):
    assert knowledge.find(knowledge.phrase(text), OWN) == expected


def test_a_draw_is_complete_after_its_first_phrase():
    assert not knowledge.complete(", a king") and knowledge.complete(", a king cobra,") and knowledge.complete("cobra<|im_end|>")


def test_cached_sampling_follows_the_distribution_of_the_model():
    speaker, text = knowledge.Speaker(Text()), "a snake,"
    greedy = speaker.tokens(text, 2, 6, None, lambda t: False)
    assert greedy[0] == greedy[1] and len(greedy[0]) == 6
    # Without a cache, the same tokens must be the most likely ones at every position.
    ids = [ord(c) for c in text + greedy[0]]
    with torch.no_grad():
        logits = speaker.model(input_ids=torch.tensor([ids])).last_hidden_state[0].float() @ speaker.table.T
    assert logits[len(text) - 1 : -1].argmax(-1).tolist() == ids[len(text) :]
    drawn = speaker.tokens(text, 4000, 1, torch.Generator().manual_seed(0), lambda t: False)
    share = torch.tensor([ord(t) for t in drawn]).bincount(minlength=128) / 4000
    assert torch.allclose(share, logits[len(text) - 1].softmax(-1), atol=0.04)
    again = [speaker.tokens(text, 8, 5, torch.Generator().manual_seed(1), lambda t: False) for _ in range(2)]
    assert again[0] == again[1] and len(set(again[0])) > 1


def labels(*rows):
    return knowledge.read_labels([dict(category="a snake", **r) for r in rows])["a snake"]


def tally(answers, given=None):
    return knowledge.tally(answers, OWN, OTHER, given)


def test_labels_join_spellings_and_broader_names():
    answers = ["king cobra", "cobra", "the adder", "common adder", "adder", "reptile", "chair", "python"]
    plain = tally(answers)
    assert plain["valid_rate"] == 0.25 and plain["classes"]["unlabeled"] == 0.75 and plain["identities"]["outside_lists"] == 0
    given = labels(
        dict(answer="cobra", label="valid", identity="cobra"), dict(answer="king cobra", label="valid", identity="king cobra", within="cobra"),
        *(dict(answer=a, label="valid", identity="adder") for a in ("the adder", "common adder", "adder")),
        dict(answer="reptile", label="general"), dict(answer="chair", label="wrong"),
    )  # fmt: skip
    full = tally(answers, given)
    assert full["valid_rate"] == 0.75 and full["classes"] == {"valid": 0.75, "general": 0.125, "wrong": 0.125}
    # cobra with king cobra, adder with its spellings, python
    assert full["identities"]["different"] == 3 and full["phrases"]["different"] == 8 and full["identities"]["dominant_share"] == 0.5
    assert full["identities"]["outside_lists"] == 2 and full["listed_rate"] == plain["listed_rate"]
    with pytest.raises(ValueError):
        labels(dict(answer="x", label="valid"))


def test_the_short_label_form_covers_every_answer():
    asked = [{"category": "a snake", "answer": a} for a in ("adder", "adders", "reptile", "boomslang or", "chair")]
    text = "# note\n## a snake\nv adder: adder | adders\nv boomslang < tree snake: boomslang or\nx king cobra < cobra\ng: reptile\n"
    found = knowledge.read_labels(knowledge.expand_labels(text, asked))["a snake"]
    assert found["adders"]["identity"] == "adder" and found["boomslang or"]["within"] == "tree snake" and found["chair"]["label"] == "wrong"
    assert found["king cobra"]["within"] == "cobra" and found["reptile"]["label"] == "general"
    for bad in ("## a snake\nv viper: vipers\n", "## a snake\ng: adder\nu: adder\n"):
        with pytest.raises(ValueError):
            knowledge.expand_labels(bad, asked)


def test_the_published_labels_can_be_read():
    text = (inventory.ROOT / "results" / "krea2-encoder-knowledge" / "labels.txt").read_text("utf-8")
    prompts, answers, category = knowledge.groups(inventory.load()[0]), [], None
    for line in text.splitlines():
        if line.startswith("## "):
            category = line[3:]
        elif line[:2] in ("v ", "g:", "u:"):
            answers += [{"category": category, "answer": a.strip()} for a in line.partition(":")[2].split("|")]
    labels = knowledge.read_labels(knowledge.expand_labels(text, answers))
    main = {**prompts["dev"], **prompts["target"]}
    assert set(labels) == set(main)
    # A listed name in a match has no label of its own, so a label for it would never be read.
    assert not [a for r in answers if knowledge.find(a := r["answer"], main[r["category"]])]


def test_a_label_can_reject_an_accidental_match():
    assert tally(["python script"])["valid_rate"] == 1
    assert tally(["python script"], labels(dict(answer="python script", label="wrong")))["valid_rate"] == 0


def test_spread_and_overlap():
    even = knowledge.spread(knowledge.Counter(a=2, b=2))
    assert even["effective"] == pytest.approx(2) and even["collision"] == pytest.approx(1 / 3) and even["dominant_share"] == 0.5
    assert knowledge.overlap(knowledge.Counter(a=1, b=1), knowledge.Counter(a=3, c=1)) == 0.5


def test_verdict_needs_hits_several_names_and_the_right_category():
    judge = lambda answers: knowledge.verdict({str(i): tally(answers) for i in range(12)})  # noqa: E731
    varied, single, wrong = judge(["king cobra", "python", "coral snake", "hat"]), judge(["python"] * 4), judge(["violin"] * 4)
    assert varied["verdict"] == "pass" and not varied["narrow"]
    assert single["verdict"] == "fail" and single["narrow"]
    assert wrong["losses"] == 12 and wrong["narrow"] and wrong["verdict"] == "fail"


def test_a_list_counts_every_name_once():
    found = knowledge.read_list("1. King Cobra\n2. Python\n- pythons\n4. Adder\n<|im_end|> violin", OWN)
    assert found == {"lines": 4, "names": 2, "unlisted": ["adder"]}


def test_the_readings_cover_every_outcome():
    good = {"accepts": 0.9, "rejects": 0.9}

    def read(varied=(), narrow=(), listed=0, recognition=good):
        rows = {c: {"verdict": {"verdict": "pass" if c in (*varied, *narrow) else "fail", "narrow": c not in varied}} for c in knowledge.CONDITIONS}
        return knowledge.reading({"conditions": rows, "known": {"median": listed}}, recognition)

    assert "without a request" in read(["krea-place", "krea-cue"])["access"]
    assert "after a fixed request" in read(["krea-cue"])["access"] and read(["krea-cue"])["knowledge"] == "shown"
    assert "one dominant kind" in read(narrow=["krea-cue"])["access"]
    assert "assistant header" in read(["krea-ask", "chat-ask"])["access"]
    assert "system text" in read(["chat-cue"])["access"]
    assert "closed or narrow" in read(["chat-ask"])["access"] and "closed or narrow" in read(listed=5)["access"]
    assert read()["knowledge"] == "recognized but not produced" and "not defined" in read()["access"]
    assert "control failed" in read(recognition={"accepts": 0.9, "rejects": 0.1})["knowledge"]


def test_prompts_leave_held_out_hierarchies_alone_and_name_no_kind():
    prompts = knowledge.groups(inventory.load()[0])
    assert {k: len(v) for k, v in prompts.items()} == {"dev": 12, "train": 102, "target": 2}
    plants = prompts["target"]["tropical plants"]
    assert knowledge.find("lush monstera leaves", plants) == "a Monstera plant" and knowledge.find("swiss cheese plant", plants) == "a Monstera plant"
    # A hit must come from the model.
    for text in (*knowledge.CONDITIONS.values(), knowledge.ASK_LIST):
        for group in prompts.values():
            for prompt, own in group.items():
                assert knowledge.find(text.format(prompt), own) is None, prompt


class Words(SlotText):
    """The tokenizer of the slot tests, which can also decode."""

    def __init__(self):
        super().__init__(encoder_model())
        self.words = {w: i + 1 for i, w in enumerate(VOCABULARY)}
        self.tokenizer = Tokenizer(self.words)


class Tokenizer:
    def __init__(self, words):
        self.words = words

    def __call__(self, text):
        found = re.findall(r"[a-z]+\d*|,", text.casefold())
        return type("Tokens", (), {"input_ids": [self.words.setdefault(w, 1 + len(self.words) % 126) for w in found]})

    def decode(self, ids):
        back = {i: w for w, i in self.words.items()}
        return " ".join(back.get(i, ",") for i in ids)


VOCABULARY = [",", "describe", "a", "in", "for", "example", *"abcdefghij", *(f"{p}{i}" for p in "abcdefghij" for i in range(6))]


def tiny_prompts():
    splits = tiny_splits()
    found = {s: {c.prompt: knowledge.forms_of({n: (n,) for n in c.names}) for c in splits[s]} for s in ("dev", "train")}
    return {**found, "target": {c.prompt: knowledge.forms_of({n: (n,) for n in c.names}) for c in splits["near"]}}


def test_the_layers_are_read_at_the_place_of_the_next_token():
    speaker = knowledge.Speaker(Words())
    p = speaker.lens("describe a e ,")
    assert p.shape == (13, 128) and torch.allclose(p.sum(-1), torch.ones(13), atol=1e-4)
    drawn = speaker.tokens("describe a e ,", 1, 1, None, lambda t: False)[0]
    assert speaker.ids(drawn) == [int(p[-1].argmax())]
    layers = knowledge.read_layers(speaker, tiny_prompts()["dev"])
    assert layers["krea-cue"]["last"]["agreement_with_last"] == pytest.approx(1, abs=1e-4)


@pytest.fixture
def slot_run(tmp_path, monkeypatch):
    monkeypatch.setattr(train.Judge, "_margin", lambda self: 0.6)
    monkeypatch.setattr(train, "load_fusion", lambda *a, **k: fusion_model())
    text = Words()
    rows = train.encode(train.Encoder(text, fusion_model()), tiny_splits(), log=lambda _: None)
    folder = tmp_path / "slots"
    folder.mkdir()
    torch.save(rows, folder / "states.pt")
    judge = train.Judge(rows, 4)
    states = {c: {1: judge.banks[1].states[[i for i, k in enumerate(judge.banks[1].categories) if k == c]]} for c in ("a g", "a i")}
    torch.save(states, folder / "encoder-adapter.final-states.pt")
    return text, folder


def test_the_measure_is_tested_with_names_that_the_lists_lack(slot_run):
    text, folder = slot_run
    states = knowledge_states.States(text, folder, folder, "cpu")
    found = states.evaluation()
    assert set(found) == {"left_out.dev", "left_out.near", "left_out.far", "slots.near", "slots.far", "loss"}
    # Generated states that equal listed names are at distance 0. The same names left out are not.
    assert found["slots.near"]["distance_to_nearest_name"] < 1e-5 < found["left_out.near"]["distance_to_nearest_name"]
    assert found["slots.near"]["states"] == 4 and found["loss"]["targets"] < found["loss"]["average"]
    compared = states.compare({"a e": ["e1", "e1", "e2", ""], "a f": ["f0"]}, tiny_prompts()["dev"])
    assert [r["draws"] for r in compared["categories"]["a e"]] == [2, 1] and compared["answers"] == 3
    # The states after the cue are those of the same words in an ordinary prompt.
    direct = states.encoder.name("a e, for example a", "e1")
    assert direct.shape == states.state("a e, for example a", " e1").shape


def test_the_commands_run_and_write_blind_labels(slot_run, monkeypatch, tmp_path):
    text, folder = slot_run
    (tmp_path / "w").write_bytes(b"x")
    monkeypatch.setattr(knowledge.krea2.TextEncoder, "load", lambda *a, **k: text)
    monkeypatch.setattr(knowledge.krea2, "resolve_weight_files", lambda p: [p])
    monkeypatch.setattr(knowledge, "groups", lambda splits: tiny_prompts())
    for name, value in (("DRAWS", 6), ("NAME_TOKENS", 3), ("TEXT_TOKENS", 4), ("LIST_TOKENS", 5)):
        monkeypatch.setattr(knowledge, name, value)
    out, file = tmp_path / "out", str(tmp_path / "w")

    def run(*command):
        monkeypatch.setattr(sys, "argv", ["knowledge", *command, "--out", str(out)])
        return knowledge.main()

    call = ("measure", "--text-encoder", file, "--weights", file, "--tokenizer", "t", "--slots", str(folder), "--device", "cpu")
    before = {f.name: f.read_bytes() for f in folder.iterdir()}
    assert run(*call) == 0
    assert before == {f.name: f.read_bytes() for f in folder.iterdir()}
    read = lambda name: json.loads((out / name).read_text())  # noqa: E731
    assert read("run.json")["files_unchanged"] and set(read("answers.json")["repetition"]["krea-cue"]) == {"a a", "a b", "a c", "a d"}
    unlisted = read("unlisted.json")
    assert unlisted and all(set(row) == {"category", "answer"} for row in unlisted)
    (tmp_path / "labels.txt").write_text("\n".join(f"## {r['category']}\nv {r['answer']}: {r['answer']}" for r in unlisted))
    assert run("judge", "--labels", str(tmp_path / "labels.txt")) == 0
    judged, first = read("judged.json"), read("judged.lists-only.json")
    assert set(judged["conditions"]) == set(knowledge.CONDITIONS) and set(judged["reading"]) == {"knowledge", "access", "varied"}
    assert judged["conditions"]["krea-cue"]["verdict"]["valid_rate"] >= first["conditions"]["krea-cue"]["verdict"]["valid_rate"]
    with pytest.raises(FileExistsError):
        run(*call)
