"""Load and validate the shared experiment records.

Schemas live in ``semantic_expansion/schemas``. JSON Schema covers the shape of a
single record. ``check_concepts`` and ``check_run`` cover rules that span records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Iterable

from jsonschema import Draft202012Validator, FormatChecker

RECORD_TYPES = (
    "concept_hierarchy",
    "prompt",
    "run_manifest",
    "image",
    "intervention",
    "judgment",
    "visual_label",
    "calibration",
    "measurement",
)


class RecordError(ValueError):
    """A record breaks its schema or a cross-record rule."""


@lru_cache(maxsize=None)
def _validator(record_type: str) -> Draft202012Validator:
    if record_type not in RECORD_TYPES:
        raise KeyError(f"unknown record type {record_type!r}")
    text = resources.files("semantic_expansion").joinpath(f"schemas/{record_type}.schema.json").read_text("utf-8")
    return Draft202012Validator(json.loads(text), format_checker=FormatChecker())


def validate(record_type: str, record: Any, where: str = "record") -> Any:
    errors = sorted(_validator(record_type).iter_errors(record), key=lambda e: [str(p) for p in e.absolute_path])
    if errors:
        lines = [f"{where}: /{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in errors]
        raise RecordError("\n".join(lines))
    return record


def load(record_type: str, path: str | Path) -> list[dict]:
    """Read a ``.json`` file (one record or a list) or a ``.jsonl`` file."""
    path = Path(path)
    text = path.read_text("utf-8")
    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        data = json.loads(text)
        records = data if isinstance(data, list) else [data]
    for i, record in enumerate(records):
        validate(record_type, record, f"{path}[{i}]")
    return records


def append(record_type: str, path: str | Path, records: Iterable[dict]) -> None:
    """Validate records, then append them to a JSON Lines file."""
    lines = [json.dumps(validate(record_type, r), ensure_ascii=False, sort_keys=True) + "\n" for r in records]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.writelines(lines)


def _unique(items: Iterable[str], what: str) -> set[str]:
    seen: set[str] = set()
    for item in items:
        if item in seen:
            raise RecordError(f"duplicate {what}: {item}")
        seen.add(item)
    return seen


def check_concepts(hierarchies: list[dict]) -> None:
    """Check ids, groups and lookalikes, transfer levels, and that no name leaks between splits."""
    _unique((h["hierarchy_id"] for h in hierarchies), "hierarchy_id")
    _unique((c["concept_id"] for h in hierarchies for c in h["concepts"]), "concept_id")
    name_split: dict[str, str] = {}
    dev_domains = {h["domain"] for h in hierarchies if h["split"] == "development"}
    for h in hierarchies:
        hid, split = h["hierarchy_id"], h["split"]
        if split == "development":
            level = "development"
        else:
            level = "unseen_category" if h["domain"] in dev_domains else "unseen_domain"
        if h["transfer_level"] != level:
            raise RecordError(f"{hid}: transfer_level must be {level}, because of its split and domain {h['domain']}")
        groups = {g["group_id"] for g in h.get("groups", [])}
        ids = {c["concept_id"] for c in h["concepts"]}
        for c in h["concepts"]:
            cid = c["concept_id"]
            if not cid.startswith(hid + "."):
                raise RecordError(f"{cid} must start with {hid}.")
            if c["group"] not in groups:
                raise RecordError(f"{cid}: undefined group {c['group']}")
            bad = [x for x in c["lookalikes"] if x not in ids or x == cid]
            if bad:
                raise RecordError(f"{cid}: invalid lookalikes {bad}")
            for name in {n.casefold() for n in [c["prompt_name"], *c.get("aliases", [])]}:
                if name_split.setdefault(name, split) != split:
                    raise RecordError(f"name {name!r} appears in splits {name_split[name]} and {split}")


def check_run(run_dir: str | Path, *, verify_files: bool = True) -> None:
    """Check a run directory: manifest, prompts, images, optional intervention and judgments.

    Every (prompt, seed) pair that the run requests must have an image record, so that failed
    samples stay visible in the denominator.
    """
    run_dir = Path(run_dir)
    manifest = load("run_manifest", run_dir / "manifest.json")[0]
    records = load("prompt", run_dir / "prompts.jsonl")
    prompts = _unique((p["prompt_id"] for p in records), "prompt_id")
    expected = set()
    for p in records:
        seeds = manifest["seeds"] if p.get("seeds") is None else p["seeds"]
        expected.update((p["prompt_id"], s) for s in seeds)
    images = load("image", run_dir / "images.jsonl")
    ids = _unique((i["image_id"] for i in images), "image_id")
    seen = set()
    for i in images:
        if i["run_id"] != manifest["run_id"]:
            raise RecordError(f"{i['image_id']}: run_id {i['run_id']} is not {manifest['run_id']}")
        if i["prompt_id"] not in prompts:
            raise RecordError(f"{i['image_id']}: unknown prompt {i['prompt_id']}")
        if i["seed"] not in manifest["seeds"]:
            raise RecordError(f"{i['image_id']}: seed {i['seed']} is not in the manifest")
        if i["batch_index"] >= i["batch_size"]:
            raise RecordError(f"{i['image_id']}: batch_index is outside the batch")
        seen.add((i["prompt_id"], i["seed"]))
        if verify_files and i["status"] == "ok":
            digest = hashlib.sha256((run_dir / i["path"]).read_bytes()).hexdigest()
            if digest != i["sha256"]:
                raise RecordError(f"{i['image_id']}: file hash does not match")
    missing = expected - seen
    if missing:
        raise RecordError(f"{len(missing)} (prompt, seed) pairs have no image record, e.g. {sorted(missing)[0]}")
    if manifest["intervention_id"] is not None:
        found = {r["intervention_id"] for r in load("intervention", run_dir / "intervention.json")}
        if manifest["intervention_id"] not in found:
            raise RecordError(f"intervention.json does not define {manifest['intervention_id']}")
    for path in sorted((run_dir / "judgments").glob("*.jsonl")):
        judgments = load("judgment", path)
        _unique((f"{j['image_id']}/{j['hierarchy_id']}" for j in judgments), f"judgment in {path.name}")
        unknown = {j["image_id"] for j in judgments} - ids
        if unknown:
            raise RecordError(f"{path}: unknown images, e.g. {sorted(unknown)[0]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate experiment records")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("file", help="validate one file against a schema")
    p.add_argument("record_type", choices=RECORD_TYPES)
    p.add_argument("path")
    p = sub.add_parser("concepts", help="validate all hierarchies in a directory")
    p.add_argument("directory")
    p = sub.add_parser("run", help="validate a run directory")
    p.add_argument("directory")
    p.add_argument("--no-files", action="store_true", help="skip image file hashes")
    args = parser.parse_args(argv)
    try:
        if args.command == "file":
            load(args.record_type, args.path)
        elif args.command == "concepts":
            check_concepts([r for f in sorted(Path(args.directory).glob("*.json")) for r in load("concept_hierarchy", f)])
        else:
            check_run(args.directory, verify_files=not args.no_files)
    except (RecordError, OSError, json.JSONDecodeError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
