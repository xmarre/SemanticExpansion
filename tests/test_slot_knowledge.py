"""Contract tests for the encoder measurement on a tiny random model. They say nothing about Qwen3-VL."""

import json
import sys

import pytest
import torch
from tests.test_slots import encoder_model

from semantic_expansion.slots import inventory, knowledge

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


def table(texts, own=OWN):
    return knowledge.summarize(texts, own, OTHER)


def test_verdict_needs_hits_several_names_and_the_right_category():
    varied = table([" a king cobra,", " a python,", " a coral snake,", " a hat,"])
    assert varied["hit_rate"] == 0.75 and varied["names"] == 3 and varied["unlisted"] == {"hat": 1} and varied["phrases_effective"] == pytest.approx(4)
    single, wrong, unlisted = table([" a python,"] * 4), table([" a violin,"] * 4), table([" an adder,"] * 4)
    judge = lambda t: knowledge.verdict({str(i): t for i in range(12)})  # noqa: E731
    assert judge(varied)["verdict"] == "pass" and not judge(varied)["narrow"]
    assert judge(single)["verdict"] == "fail" and judge(single)["narrow"]
    assert wrong["other_rate"] == 1 and judge(wrong)["losses"] == 12 and judge(unlisted)["hit_rate"] == 0


def test_a_list_counts_every_name_once():
    found = knowledge.read_list("1. King Cobra\n2. Python\n- pythons\n4. Adder\n<|im_end|> violin", OWN)
    assert found == {"lines": 4, "names": 2, "unlisted": ["adder"]}


def test_the_readings_cover_every_outcome():
    def result(cue, narrow, answer, listed):
        dev = lambda v, n=False: {"dev": {"verdict": {"verdict": v, "narrow": n}}}  # noqa: E731
        return {"forms": {"cue": dev(cue, narrow), "answer": dev(answer)}, "lists": {"dev": {"median_names": listed}}}

    assert "varied" in knowledge.reading(result("pass", False, "fail", 0))
    for r in (result("pass", True, "fail", 0), result("fail", False, "pass", 0), result("fail", True, "fail", 5)):
        assert "are known" in knowledge.reading(r)
    assert "no evidence" in knowledge.reading(result("fail", True, "fail", 4))


def test_prompts_leave_the_test_categories_and_held_out_hierarchies_alone():
    splits = inventory.load()[0]
    prompts = knowledge.groups(splits)
    assert {k: len(v) for k, v in prompts.items()} == {"dev": 12, "train": 102, "target": 2}
    assert not {c.prompt for s in ("near", "far") for c in splits[s]} & {p for group in prompts.values() for p in group}
    plants = prompts["target"]["tropical plants"]
    assert knowledge.find("lush monstera leaves", plants) == "a Monstera plant" and knowledge.find("swiss cheese plant", plants) == "a Monstera plant"
    # The cue names no listed kind, so a hit comes from the model.
    for text in (*knowledge.SAMPLED.values(), knowledge.LISTED):
        for group in prompts.values():
            for prompt, own in group.items():
                assert knowledge.find(text.format(prompt), own) is None, prompt


def test_the_command_runs_once_per_folder(monkeypatch, tmp_path):
    weights = tmp_path / "encoder.safetensors"
    weights.write_bytes(b"x")
    monkeypatch.setattr(knowledge.krea2.TextEncoder, "load", lambda *a, **k: Text())
    monkeypatch.setattr(knowledge.krea2, "resolve_weight_files", lambda p: [p])
    monkeypatch.setattr(knowledge, "groups", lambda splits: {g: {"a snake": OWN, "a tool": OTHER} for g in ("dev", "train", "target")})
    for name, value in (("DRAWS", 4), ("NAME_TOKENS", 3), ("LIST_TOKENS", 5)):
        monkeypatch.setattr(knowledge, name, value)
    monkeypatch.setattr(sys, "argv", ["knowledge", "--text-encoder", str(weights), "--tokenizer", "t", "--out", str(tmp_path / "out"), "--device", "cpu"])
    assert knowledge.main() == 0
    result = json.loads((tmp_path / "out" / "knowledge.json").read_text())
    assert set(result["forms"]) == {"cue", "place", "answer"} and set(result["lists"]) == {"dev", "target"} and result["run"]["file_unchanged"]
    assert "verdict" not in result["forms"]["cue"]["target"]
    with pytest.raises(FileExistsError):
        knowledge.main()
