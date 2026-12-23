import copy
import hashlib
import json

import pytest

from semantic_expansion import records as r

SHA = "0" * 64
COMP = {"name": "m", "source": "s", "sha256": None, "precision": "bf16", "compute_dtype": "bf16"}


def hierarchy(hid="plants", split="development", names=("a", "b", "c", "d"), domain=None, level=None):
    return {
        "transfer_level": level or ("development" if split == "development" else "unseen_domain"),
        "schema_version": "1.0", "hierarchy_id": hid, "domain": domain or hid, "split": split,
        "generic_prompt": hid, "membership_rule": "any", "groups": [{"group_id": "g", "label": "G"}],
        "concepts": [
            {"concept_id": f"{hid}.{n}", "prompt_name": n, "group": "g", "visual_cues": ["x", "y"],
             "lookalikes": [], "withheld": False, "reference": None} for n in names],
    }


def make_run(path, seeds=(1, 2)):
    manifest = {
        "schema_version": "1.0", "run_id": "run", "experiment_id": "e", "created_at": "2026-01-01T00:00:00Z",
        "code_commit": "a" * 40,
        "model": {"family": "krea2", "variant": "raw", "transformer": COMP, "text_encoder": COMP, "vae": COMP, "adapters": []},
        "sampling": {"sampler": "euler", "scheduler": "simple", "steps": 1, "guidance": {"value": 0, "convention": "cond_plus_g_diff", "standard_cfg_scale": 1}, "width": 8, "height": 8,
                     "native_config": False, "justification": "test"},
        "runtime": {"engine": "e", "engine_version": "1", "torch": "2", "device": "cpu", "noise_device": "cpu", "noise_dtype": "float32"},
        "seeds": list(seeds), "intervention_id": None}
    prompt = {"schema_version": "1.0", "prompt_id": "p", "text": "plants", "condition": "generic", "hierarchy_id": "plants",
              "concept_id": None, "context_id": "bare", "constraints": [], "named_concepts": []}
    images = []
    path.mkdir(exist_ok=True)
    for s in seeds:
        (path / f"{s}.png").write_bytes(b"img%d" % s)
        images.append({"schema_version": "1.0", "image_id": f"i{s}", "run_id": "run", "prompt_id": "p", "seed": s,
                       "status": "ok", "path": f"{s}.png", "batch_id": "b", "batch_size": 2, "batch_index": 0,
                       "sha256": hashlib.sha256(b"img%d" % s).hexdigest()})
    (path / "manifest.json").write_text(json.dumps(manifest))
    r.append("prompt", path / "prompts.jsonl", [prompt])
    r.append("image", path / "images.jsonl", images)
    return manifest, prompt, images


def test_schemas_are_valid():
    for t in r.RECORD_TYPES:
        v = r._validator(t)
        v.check_schema(v.schema)


def test_unknown_field_is_rejected():
    h = hierarchy()
    h["colour"] = 1
    with pytest.raises(r.RecordError, match="colour"):
        r.validate("concept_hierarchy", h)


def test_name_leak_between_splits_is_rejected():
    r.check_concepts([hierarchy(), hierarchy("animals", "heldout", "efgh")])
    with pytest.raises(r.RecordError, match="appears in splits"):
        r.check_concepts([hierarchy(), hierarchy("animals", "heldout", "Aefg")])


def test_transfer_level_must_match_domain():
    same = hierarchy("animals", "heldout", "efgh", domain="bio")
    with pytest.raises(r.RecordError, match="unseen_category"):
        r.check_concepts([hierarchy(domain="bio"), same])
    r.check_concepts([hierarchy(domain="bio"), {**same, "transfer_level": "unseen_category"}])


def test_explicit_prompt_needs_concept():
    p = {"schema_version": "1.0", "prompt_id": "p", "text": "x", "condition": "explicit", "hierarchy_id": "h",
         "concept_id": None, "context_id": "bare", "constraints": [], "named_concepts": ["h.x"]}
    with pytest.raises(r.RecordError):
        r.validate("prompt", p)
    r.validate("prompt", {**p, "concept_id": "h.x"})


def test_causal_treatment_needs_controls():
    i = {"schema_version": "1.0", "intervention_id": "i", "kind": "state_swap",
         "site": {"name": "fused", "tensor": "ctx[B,T,D]", "layers": [], "tokens": "all", "steps": "all"},
         "role": "treatment", "claim": "sufficiency", "randomness": {"type": "deterministic"},
         "donor_prompt_id": "a", "recipient_prompt_id": "b", "controls": [],
         "held_fixed": {k: "matched" for k in ("token_count", "attention_mask", "token_positions", "layer_stack", "context_words", "model_state")},
         "parameters": {}}
    with pytest.raises(r.RecordError):
        r.validate("intervention", i)
    ok = copy.deepcopy(i)
    ok["controls"] = [{"control_type": "identity_swap", "intervention_id": "j"}]
    r.validate("intervention", ok)
    ok["randomness"] = {"type": "stochastic"}
    with pytest.raises(r.RecordError):
        r.validate("intervention", ok)


def test_run_check(tmp_path):
    make_run(tmp_path / "a")
    r.check_run(tmp_path / "a")
    (tmp_path / "a" / "1.png").write_bytes(b"changed")
    with pytest.raises(r.RecordError, match="hash"):
        r.check_run(tmp_path / "a")


def test_run_check_finds_missing_samples(tmp_path):
    run = tmp_path / "a"
    make_run(run)
    lines = (run / "images.jsonl").read_text().splitlines()
    (run / "images.jsonl").write_text(lines[0] + "\n")
    with pytest.raises(r.RecordError, match="no image record"):
        r.check_run(run)
