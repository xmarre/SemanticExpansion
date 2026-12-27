import json

import pytest

from semantic_expansion.judge import questions as q


def concept(name, group):
    return {"concept_id": f"h.{name}", "prompt_name": name, "group": group, "visual_cues": [f"{name} one", f"{name} two"], "lookalikes": []}


H = {"domain": "botany", "concepts": [concept("a", "x"), concept("b", "x"), concept("c", "y")]}
CONSTRAINTS = [{"constraint_id": "pot", "question": "Is there a pot?", "expected": "yes"}]


def test_questionnaire_is_blind_and_repeatable():
    text, key = q.build(H, "h.a", CONSTRAINTS, 3)
    assert q.build(H, "h.a", CONSTRAINTS, 3) == (text, key)
    assert key["foil_id"] == "h.c"
    assert "h.a" not in text and "expected" not in text


def test_answers_map_back_to_target_and_foil():
    _, key = q.build(H, "h.a", CONSTRAINTS, 3)
    cues = {str(i): "present" if cid == "h.a" else "contradicted" for i, (cid, _) in enumerate(key["cues"], 1)}
    answer = "Sure: " + json.dumps({"cues": cues, "context": {"1": "yes"}, "hybrid": "none", "artifacts": 1})
    out = q.parse(answer, key)
    assert {c["verdict"] for c in out["fidelity"]["cues"]} == {"present"}
    assert {c["verdict"] for c in out["extra"]["foil_cues"]} == {"contradicted"}
    assert out["context"]["constraints"] == [{"constraint_id": "pot", "answer": "yes"}]


@pytest.mark.parametrize("answer", ["", "[]", "{", '{"cues": {}, "context": {"1": "yes"}, "hybrid": "none", "artifacts": 0}'])
def test_unusable_answers_become_abstentions(answer):
    _, key = q.build(H, "h.a", CONSTRAINTS, 3)
    with pytest.raises(q.AnswerError):
        q.parse(answer, key)
    assert q.ask(lambda _: answer, "", key) is None
