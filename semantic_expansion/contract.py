"""Shared evaluation contract: version, seed registry, donor exclusion and held-out names.

A plan states the contract version that it was written for. ``check_plan`` refuses a plan that is newer than the branch,
so an experiment cannot start from a branch that holds older rules. A new minor version only adds seeds, families or
checks, so plans of earlier minor versions stay valid. A new major version changes rules and refuses older plans. Rules in words: ``docs/evaluation-protocol.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path

VERSION = "2.13"
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "contracts"
PURPOSES = ("development", "calibration", "confirmatory", "heldout")
LEVELS = {"confirmed": ("confirmed",), "confirmed_or_probable": ("confirmed", "probable")}
PLAN_FIELDS = {"contract", "experiment", "purpose", "hierarchies", "image_seeds", "paired_with", "donors", "fit_names", "name_free_texts"}
# A record with one of these fields describes an image or its prompt.
IMAGE_SEED_KEYS = {"seed", "diffusion_seed", "diff_seed"}
IMAGE_FIELDS = {"image_id", "prompt_id", "prompt", "file", "path", "sha256"}
# Files that must be equal on every branch that plans, labels or analyzes an experiment.
SHARED = (
    "docs/evaluation-protocol.md", "docs/research-contracts.md", "docs/visual-labeling.md", "concepts/*.json",
    "semantic_expansion/contract.py", "semantic_expansion/contracts/families.*.json", "semantic_expansion/contracts/seeds.json",
    "semantic_expansion/records.py", "semantic_expansion/schemas/*.json",
)  # fmt: skip


class ContractError(ValueError):
    """A plan or a branch does not follow the shared contract."""


@lru_cache(maxsize=None)
def _read(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))


# Files

def digests(root: Path = ROOT) -> dict[str, str]:
    """SHA-256 of each shared file, with line ends normalized."""
    paths = sorted({p for pattern in SHARED for p in root.glob(pattern)})
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}


def check_files(root: Path = ROOT) -> None:
    """Compare the shared files with the manifest. An intended change needs ``write-manifest`` and a new version."""
    path = root / "semantic_expansion" / "contracts" / "manifest.json"
    manifest, found = json.loads(path.read_text("utf-8")), digests(root)
    if manifest["version"] != VERSION:
        raise ContractError(f"the manifest has version {manifest['version']}, the code has {VERSION}")
    changed = sorted(k for k in manifest["files"].keys() | found.keys() if manifest["files"].get(k) != found.get(k))
    if changed:
        raise ContractError(f"shared files differ from contract {VERSION}: {', '.join(changed)}")


# Seeds

def allocations() -> list[dict]:
    return _read(DATA / "seeds.json")["allocations"]


def allocation(seed: int) -> dict | None:
    return next((a for a in allocations() if a["first"] <= seed <= a["last"]), None)


def check_seeds(experiment: str, purpose: str, seeds: Iterable[int], paired_with: Collection[str] = ()) -> None:
    """Allow seeds that the registry assigns to this experiment and purpose.

    A development or calibration run may also reuse the seeds of the experiments in ``paired_with``, to compare images
    of equal noise. A confirmatory or held-out run may not, because the outcomes of those seeds are known.
    """
    if purpose not in PURPOSES:
        raise ContractError(f"purpose must be one of {PURPOSES}, got {purpose!r}")
    for seed in seeds:
        found = allocation(seed)
        if found is None:
            raise ContractError(f"seed {seed} is not in the registry")
        open_run = purpose in ("development", "calibration")
        if experiment in found["experiments"] and found["purpose"] == purpose:
            if not open_run and found["status"] != "reserved":
                raise ContractError(f"seed {seed} was used before and cannot support a {purpose} result")
            continue
        if open_run and found["status"] == "used" and set(paired_with) & set(found["experiments"]):
            continue
        raise ContractError(f"seed {seed} is reserved for {found['purpose']} by {found['experiments'] or 'no experiment yet'}")


def used_seeds(root: Path) -> dict[int, set[str]]:
    """Image seeds in the committed plans and results below ``root``, with the files that name them.

    The fields ``seed``, ``diffusion_seed`` and ``diff_seed`` count as image seeds. The only exceptions are the exact pairs of value and file in
    ``draw_seeds`` of the registry. They set random draws, and they do not cover a record that belongs to an image.
    New files name such a value ``draw_seed``, which this scan does not read.
    """
    found: dict[int, set[str]] = {}
    draws = {(d["seed"], f) for d in _read(DATA / "seeds.json")["draw_seeds"] for f in d["files"]}

    def add(values: Iterable[int], where: str) -> None:
        for v in values:
            found.setdefault(v, set()).add(where)

    def walk(node, key: str, where: str) -> None:
        if isinstance(node, Mapping):
            first, count = node.get("first_seed"), node.get("seeds")
            if isinstance(first, int):
                add(range(first, first + (count if isinstance(count, int) else 1)), where)
            for k, v in node.items():
                if k == "seed" and (v, where) in draws and not IMAGE_FIELDS & node.keys():
                    continue
                walk(v, k, where)
        elif isinstance(node, list):
            if key.endswith("seeds") and "semantic" not in key and key != "draw_seeds" and all(type(v) is int for v in node):
                add(node, where)
            else:
                for v in node:
                    walk(v, key, where)
        elif key in IMAGE_SEED_KEYS and type(node) is int:
            add([node], where)

    for folder in ("experiments", "results"):
        for path in sorted([*(root / folder).rglob("*.json"), *(root / folder).rglob("*.jsonl")]):
            text, where = path.read_text("utf-8"), path.relative_to(root).as_posix()
            for row in (text.splitlines() if path.suffix == ".jsonl" else [text]):
                if row.strip():
                    walk(json.loads(row), "", where)
            add(map(int, re.findall(r"\.s(\d+)\b", text)), where)
    return found


def unregistered_seeds(root: Path) -> dict[int, list[str]]:
    """Committed seeds without a registered use, with the files that name them.

    A plan in ``experiments`` may name reserved seeds of its own experiment before it runs. A result may not, because
    its seeds are used and the registry must say so.
    """
    def planned(where: str, seed: int) -> bool:
        path = root / where
        if not where.startswith("experiments/") or path.suffix != ".json":
            return False
        plan = json.loads(path.read_text("utf-8"))
        block = plan.get("evaluation") if isinstance(plan, dict) else None
        return isinstance(block, dict) and block.get("experiment") in allocation(seed)["experiments"]

    missing = {}
    for seed, files in sorted(used_seeds(root).items()):
        status = (allocation(seed) or {}).get("status")
        bad = [] if status in ("used", "claimed") else sorted(f for f in files if status != "reserved" or not planned(f, seed))
        if bad:
            missing[seed] = bad
    return missing


# Donors

def families(hierarchy: Mapping) -> dict:
    """Family of each concept. Hierarchies without a family file use the ``group`` of the concept."""
    path = DATA / f"families.{hierarchy['hierarchy_id']}.json"
    if path.exists():
        return _read(path)
    return {"concepts": {c["concept_id"]: [c["group"]] for c in hierarchy["concepts"]}, "names": {}, "label_names": {}}


def donor_families(donor: str, hierarchy: Mapping) -> set[str]:
    """``donor`` is a concept id or a name. A name that the family file does not hold is an error, never a silent pass."""
    known = families(hierarchy)
    found = known["concepts"].get(donor) or known["names"].get(donor)
    if found is None:
        raise ContractError(f"donor {donor!r} has no family in {hierarchy['hierarchy_id']}. Add it before the run")
    return set(found)


def new_concepts(label: Mapping, donors: Collection[str], hierarchy: Mapping, not_new: Collection[str] = ()) -> dict:
    """Return the new kinds of one image for both label readings and three treatments of its donors.

    ``donors`` are the concepts or names whose text or states reached this image. ``not_new`` holds concepts that do not
    count for another reason, such as the plants of the unchanged image. ``without_donor_family`` decides, and the other
    two show what the exclusion removes. ``unlisted`` holds the open-vocabulary names from ``extra.plants``.
    """
    known, kin = families(hierarchy), set().union(*(donor_families(d, hierarchy) for d in donors))
    out = {}
    for reading, fields in LEVELS.items():
        listed = {c for f in fields for c in label[f]} - set(not_new)
        plants = [p for p in (label.get("extra") or {}).get("plants", []) if p["level"] in fields]
        unlisted = {p["name"] for p in plants} - set(not_new)
        if missing := unlisted - known["label_names"].keys():
            raise ContractError(f"no family for the label names {sorted(missing)}")
        out[reading] = {
            "all": sorted(listed),
            "without_donor": sorted(listed - set(donors)),
            "without_donor_family": sorted(c for c in listed if not kin & set(known["concepts"][c])),
            "unlisted_without_donor_family": sorted(n for n in unlisted if not kin & set(known["label_names"][n])),
        }
    return out


def count_new(labels: Sequence[Mapping], donors: Sequence[Collection[str]], hierarchy: Mapping, not_new: Sequence[Collection[str]]) -> dict:
    """Images with a new listed concept and the kinds, for each reading and treatment. All sequences have one entry per image."""
    images = [new_concepts(x, d, hierarchy, n) for x, d, n in zip(labels, donors, not_new, strict=True)]
    return {
        reading: {
            rule: {"images": sum(bool(i[reading][rule]) for i in images), "of": len(images), "kinds": dict(Counter(c for i in images for c in i[reading][rule]))}
            for rule in ("all", "without_donor", "without_donor_family")
        }
        for reading in LEVELS
    }  # fmt: skip


# Held-out names

def _names(concept: Mapping) -> set[str]:
    names = {concept["prompt_name"], *concept.get("aliases", []), concept["concept_id"].split(".", 1)[1].replace("-", " ")}
    return {re.sub(r"^(an?|the) ", "", n.casefold()) for n in names}


def protected_names(names: Iterable[str], hierarchies: Iterable[Mapping]) -> dict[str, list[str]]:
    """Return the names that belong to a withheld concept or to a validation or held-out hierarchy.

    A name matches when it equals a listed name or its last word, so ``eagle`` matches ``bald eagle``.
    """
    protected: dict[str, set[str]] = {}
    for h in hierarchies:
        for c in h["concepts"]:
            if h["split"] != "development" or c["withheld"]:
                for n in _names(c):
                    protected.setdefault(n, set()).add(c["concept_id"])
                    protected.setdefault(n.split()[-1], set()).add(c["concept_id"])
    return {n: sorted(protected[n.casefold()]) for n in names if n.casefold() in protected}


def names_listed(text: str, hierarchy: Mapping) -> list[str]:
    """Known names in ``text`` that stand for a listed concept or for a member of the family of one.

    Only names in the hierarchy and its family file are known. A name that both lack is not found, so a person still
    has to read the texts.
    """
    known = families(hierarchy)
    listed = set().union(*map(set, known["concepts"].values()))
    names = {n for c in hierarchy["concepts"] for n in _names(c)} | {n for n, kin in known["names"].items() if listed & set(kin)}
    return sorted(n for n in names if re.search(rf"\b{re.escape(n)}(s|es)?\b", text.casefold()))


def load_hierarchies(root: Path = ROOT) -> dict[str, dict]:
    return {h["hierarchy_id"]: h for h in (json.loads(p.read_text("utf-8")) for p in sorted((root / "concepts").glob("*.json")))}


# Plans

def _covers(version: object) -> bool:
    """True for the same major version and an equal or earlier minor version."""
    found = re.fullmatch(r"(\d+)\.(\d+)", version) if isinstance(version, str) else None
    major, minor = map(int, VERSION.split("."))
    return bool(found) and int(found[1]) == major and int(found[2]) <= minor


def check_plan(plan: Mapping, hierarchies: Mapping[str, Mapping] | None = None) -> None:
    """Check the ``evaluation`` block of an experiment plan before anything runs."""
    if not _covers(plan.get("contract")):
        raise ContractError(f"the plan needs contract {plan.get('contract')!r}, this branch has {VERSION!r}")
    if unknown := plan.keys() - PLAN_FIELDS:
        raise ContractError(f"unknown fields {sorted(unknown)}")
    if missing := {"experiment", "purpose", "hierarchies", "image_seeds"} - plan.keys():
        raise ContractError(f"missing fields {sorted(missing)}")
    hierarchies = hierarchies or load_hierarchies()
    if unknown := set(plan["hierarchies"]) - hierarchies.keys():
        raise ContractError(f"unknown hierarchies {sorted(unknown)}")
    if len(set(plan["image_seeds"])) != len(plan["image_seeds"]) or not plan["image_seeds"]:
        raise ContractError("image_seeds must hold distinct seeds")
    check_seeds(plan["experiment"], plan["purpose"], plan["image_seeds"], plan.get("paired_with", ()))
    if plan["purpose"] != "heldout" and (bad := [h for h in plan["hierarchies"] if hierarchies[h]["split"] == "heldout"]):
        raise ContractError(f"{bad} are held out and need the purpose heldout")
    for hierarchy_id, donors in plan.get("donors", {}).items():
        for donor in donors:
            donor_families(donor, hierarchies[hierarchy_id])
    for text in plan.get("name_free_texts", ()):
        if found := {h: n for h in plan["hierarchies"] if (n := names_listed(text, hierarchies[h]))}:
            raise ContractError(f"{text!r} names a listed concept or a relative of one: {found}")
    if leaked := protected_names(plan.get("fit_names", ()), hierarchies.values()):
        raise ContractError(f"names of withheld or held-out concepts cannot shape an intervention: {leaked}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the shared evaluation contract")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("files", help="compare the shared files of this checkout with the manifest")
    sub.add_parser("write-manifest", help="record the shared files after an intended change")
    p = sub.add_parser("plan", help="check the evaluation block of a plan")
    p.add_argument("path", type=Path)
    p = sub.add_parser("seeds", help="list committed image seeds that the registry does not hold")
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    args = parser.parse_args(argv)
    try:
        if args.command == "files":
            check_files()
        elif args.command == "write-manifest":
            text = json.dumps({"version": VERSION, "files": digests()}, indent=2) + "\n"
            (DATA / "manifest.json").write_text(text, "utf-8", newline="\n")
        elif args.command == "plan":
            check_files()
            plan = json.loads(args.path.read_text("utf-8"))
            check_plan(plan.get("evaluation", {}))
        else:
            if missing := unregistered_seeds(args.root):
                raise ContractError(f"seeds without a registered use: {missing}")
    except (ContractError, OSError, json.JSONDecodeError) as error:
        print(error, file=sys.stderr)
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
