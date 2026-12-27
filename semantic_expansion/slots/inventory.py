"""Read the offline word lists for slot training, remove protected concepts and split them by category.

The lists supply training targets. They are never read at inference.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "training" / "slot-inventory.txt"
OVERLAPS = ROOT / "training" / "slot-overlaps.txt"
# Whole domains without any training category. They test transfer to a distant category.
FAR_DOMAINS = ("maritime", "music", "sport")
SPLITS = ("train", "dev", "near", "far")
# A concept is protected with and without these words.
CATEGORY_WORDS = {"chair", "fabric", "plant", "plants", "tree"}


@dataclass(frozen=True)
class Category:
    domain: str
    prompt: str
    names: tuple[str, ...]


def read(path: Path = SOURCE) -> list[Category]:
    categories = []
    for line in path.read_text("utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            domain, prompt, names = (part.strip() for part in line.split("|"))
            categories.append(Category(domain, prompt, tuple(n.strip() for n in names.split(","))))
    names = [n for c in categories for n in c.names]
    if repeated := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f"names occur twice: {repeated}")
    if len({c.prompt for c in categories}) != len(categories):
        raise ValueError("a category prompt occurs twice")
    return categories


def overlapping(path: Path = OVERLAPS) -> set[str]:
    """Prompts of categories that share valid members with another category. They cannot test transfer."""
    lines = [line for line in path.read_text("utf-8").splitlines() if line.strip() and not line.startswith("#")]
    return {prompt.strip() for line in lines for prompt in line.split("|")[1].split(";")}


def words(text: str) -> tuple[str, ...]:
    found = re.findall(r"[a-z0-9]+", re.sub(r"['’]", "", text.casefold()))
    return tuple(w for w in found if w not in ("a", "an", "the"))


def singular(phrase: Iterable[str]) -> tuple[str, ...]:
    return tuple(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in phrase)


def protected_phrases(hierarchies: Iterable[Mapping]) -> set[tuple[str, ...]]:
    """Every name and alias of every evaluation hierarchy, development included."""
    phrases = set()
    for h in hierarchies:
        for c in h["concepts"]:
            slug = c["concept_id"].split(".", 1)[1].replace("-", " ")
            for name in (c["prompt_name"], slug, *c.get("aliases", [])):
                full = singular(words(name))
                phrases |= {full, tuple(w for w in full if w not in CATEGORY_WORDS)}
    return phrases - {()}


def conflicts(name: str, phrases: set[tuple[str, ...]]) -> bool:
    """A name conflicts when it contains a protected phrase as consecutive words, or when it is the last word of one."""
    own = singular(words(name))
    parts = {own[i:j] for i in range(len(own)) for j in range(i + 1, len(own) + 1)}
    return bool(parts & phrases) or (len(own) == 1 and any(p[-1] == own[0] for p in phrases))


def clean(categories: Sequence[Category], hierarchies: Iterable[Mapping]) -> tuple[list[Category], dict[str, list[str]]]:
    """Remove protected names. Return the cleaned categories and what was removed."""
    phrases = protected_phrases(hierarchies)
    kept, removed = [], {}
    for c in categories:
        bad = [n for n in c.names if conflicts(n, phrases)]
        if bad:
            removed[c.prompt] = bad
        kept.append(Category(c.domain, c.prompt, tuple(n for n in c.names if n not in bad)))
    return kept, removed


def split(categories: Sequence[Category], tied: set[str] = frozenset(), near: int = 12, dev: int = 12) -> dict[str, list[Category]]:
    """Split whole categories. ``far`` holds whole domains, the others follow the hash of the prompt.

    ``tied`` categories always train, because names of another training category would be valid members of them.
    """
    if unknown := tied - {c.prompt for c in categories}:
        raise ValueError(f"overlapping categories are not in the list: {sorted(unknown)}")
    far = [c for c in categories if c.domain in FAR_DOMAINS]
    rest = sorted((c for c in categories if c.domain not in FAR_DOMAINS), key=lambda c: _hash(c.prompt))
    free = [c for c in rest if c.prompt not in tied][: near + dev]
    return {"near": free[:near], "dev": free[near:], "train": [c for c in rest if c not in free], "far": far}


def withheld_names(category: Category, share: float = 0.2) -> tuple[str, ...]:
    """Names of a training category that training never sees."""
    ranked = sorted(category.names, key=lambda n: _hash(f"{category.prompt}/{n}"))
    return tuple(ranked[: round(share * len(ranked))])


def _hash(text: str) -> str:
    return hashlib.sha256(f"slots/{text}".encode()).hexdigest()


def load(path: Path = SOURCE, root: Path = ROOT) -> tuple[dict[str, list[Category]], dict[str, list[str]]]:
    hierarchies = [json.loads(p.read_text("utf-8")) for p in sorted((root / "concepts").glob("*.json"))]
    categories, removed = clean(read(path), hierarchies)
    return split(categories, overlapping()), removed


JOINTS = (" of ", " or ", " for ", " in ", " on ", " at ", " to ", " and ", " from ")
PLURALS = {"knife": "knives", "wolf": "wolves", "fish": "fish", "aircraft": "aircraft", "eyewear": "eyewear", "clothing": "clothing"}


def wordings(category: Category) -> tuple[str, ...]:
    """Forms of one generic prompt. A plural is added for simple phrases, because users also write ``tropical plants``."""
    bare = category.prompt.split(" ", 1)[1] if category.prompt.startswith(("a ", "an ")) else category.prompt
    found = [category.prompt, f"a photo of {category.prompt}", f"{category.prompt} in soft morning light"]
    if not any(joint in category.prompt for joint in JOINTS):
        head, last = bare.rpartition(" ")[::2]
        ending = "es" if last.endswith(("s", "x", "ch", "sh")) else "s"
        plural = PLURALS.get(last) or (last[:-1] + "ies" if last.endswith("y") and last[-2] not in "aeiou" else last + ending)
        found.append(f"{head} {plural}".strip())
    return tuple(dict.fromkeys(found))
