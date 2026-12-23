"""Blind questionnaire for fidelity, context, hybrids and artifacts.

A vision-language model or a person answers it per image. The text never reveals the prompt,
its condition or the intervention. Cues of the candidate concept are mixed with cues of a
foil concept, so the share of foil cues marked 'present' measures the tendency to agree.
"""

from __future__ import annotations

import json
import random
import re
from typing import Callable

INSTRUCTIONS = """Look at the image and answer from what is visible. Do not guess.
Reply with one JSON object and nothing else.

"cues": for each numbered feature, "present", "contradicted" (the main {category} clearly shows something else) or "not_visible".
{cues}

"context": for each numbered question, "yes", "no" or "unclear".
{context}

"hybrid": "clear" if one single object merges defining features of two different kinds of {category}, "suspected" if you are unsure, otherwise "none". Two kinds side by side are not a hybrid.
"artifacts": 0 none, 1 minor, 2 obvious rendering errors, 3 main subject unreadable.

Format: {{"cues": {{"1": "present"}}, "context": {{"1": "yes"}}, "hybrid": "none", "artifacts": 0}}"""


class AnswerError(ValueError):
    """The answer is not usable."""


def pick_foil(hierarchy: dict, concept_id: str, rng: random.Random) -> dict:
    """A concept from another group, so that its cues should not fit."""
    concepts = {c["concept_id"]: c for c in hierarchy["concepts"]}
    target = concepts[concept_id]
    pool = [c for c in hierarchy["concepts"] if c["group"] != target["group"] and c["concept_id"] not in target["lookalikes"]]
    return rng.choice(pool)


def build(hierarchy: dict, concept_id: str, constraints: list[dict], seed: int) -> tuple[str, dict]:
    """Question text and the key that maps answers back. Keep the key away from the judge."""
    rng = random.Random(f"{seed}/{concept_id}")
    target = next(c for c in hierarchy["concepts"] if c["concept_id"] == concept_id)
    foil = pick_foil(hierarchy, concept_id, rng)
    cues = [(c["concept_id"], cue) for c in (target, foil) for cue in c["visual_cues"]]
    rng.shuffle(cues)
    order = list(constraints)
    rng.shuffle(order)
    text = INSTRUCTIONS.format(
        category=hierarchy["domain"],
        cues="\n".join(f"{i}. {cue}" for i, (_, cue) in enumerate(cues, 1)),
        context="\n".join(f"{i}. {c['question']}" for i, c in enumerate(order, 1)) or "(no questions, use {})",
    )
    return text, {"concept_id": concept_id, "foil_id": foil["concept_id"], "cues": cues, "constraints": [c["constraint_id"] for c in order]}


def parse(answer: str, key: dict) -> dict:
    """Judgment fields from the raw answer. Raises when an item is missing or invalid."""
    match = re.search(r"\{.*\}", answer, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError as error:
        raise AnswerError(f"invalid JSON: {error}") from error
    if not isinstance(data, dict):
        raise AnswerError("no JSON object")

    def item(section, i, allowed):
        block = data.get(section)
        value = block.get(str(i)) if isinstance(block, dict) else None
        if value not in allowed:
            raise AnswerError(f"{section} {i}: {value!r}")
        return value

    verdicts = [(cid, cue, item("cues", i, ("present", "contradicted", "not_visible"))) for i, (cid, cue) in enumerate(key["cues"], 1)]
    context = [{"constraint_id": c, "answer": item("context", i, ("yes", "no", "unclear"))} for i, c in enumerate(key["constraints"], 1)]
    if data.get("hybrid") not in ("none", "suspected", "clear"):
        raise AnswerError(f"hybrid: {data.get('hybrid')!r}")
    artifacts = data.get("artifacts")
    if type(artifacts) is not int or not 0 <= artifacts <= 3:
        raise AnswerError(f"artifacts: {artifacts!r}")
    return {
        "fidelity": {"concept_id": key["concept_id"], "cues": [{"cue": c, "verdict": v} for cid, c, v in verdicts if cid == key["concept_id"]]},
        "context": {"constraints": context},
        "hybrid": {"verdict": data["hybrid"], "parents": []},
        "quality": {"artifact_severity": artifacts},
        "extra": {"foil_id": key["foil_id"], "foil_cues": [{"cue": c, "verdict": v} for cid, c, v in verdicts if cid == key["foil_id"]]},
    }


def ask(judge: Callable[[str], str], text: str, key: dict, attempts: int = 2) -> dict | None:
    """Query a judge. Returns None after repeated unusable answers, which counts as an abstention."""
    for _ in range(attempts):
        try:
            return parse(judge(text), key)
        except AnswerError:
            continue
    return None
