"""Build training data for learned feedback offline: general categories and their members, written by the frozen encoder.

The encoder answers an explicit instruction here. This text is supervision only and never part of the runtime path.
The written lists are raw material. ``audit`` removes what it can detect and reports what it cannot.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from semantic_expansion.slots import inventory, supervision

DOMAINS = inventory.ROOT / "training" / "feedback-domains.txt"
SECOND_NAMES = inventory.ROOT / "training" / "replacement" / "built" / "second-names.json"
USER, TURN = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"
CATEGORIES = USER + (
    'Topic: {d}. Write 30 general categories of visible things from this topic. Each category must have at least ten well-known kinds. '
    'Write each as a short singular phrase with its article, such as "a dog" or "a musical instrument". Do not write single kinds, such as "a poodle". '
    "One category per line, no numbers, no explanations."
) + TURN  # fmt: skip
MEMBERS = USER + (
    'Category: {p}. Write 24 different specific kinds that belong to this category and look different from each other. '
    "Use the common English name of each kind, without an article. No brands, no persons, no adjectives such as colors or sizes. "
    "One name per line, no numbers, no explanations."
) + TURN  # fmt: skip
VARIANTS = USER + (
    "Request: {p}. Write {n} longer requests that narrow this request a little by something visible, such as size, color, shape, place or use. "
    'Do not name a specific kind. Examples for "a dog": "a small dog with long hair", "a dog that guards sheep". '
    "One request per line, no numbers, no explanations."
) + TURN  # fmt: skip
CHOICE = USER + "Name one specific kind of thing that fits this request: {p}. Answer with its common name only, without an article." + TURN

LEAST, MOST, WORDS, TOKENS = 8, 16, 4, 6
# Categories with this share of common members are one category, and a training category may share less with a test category.
SAME, SHARED = 0.6, 0.25


@dataclass
class Entry:
    domain: str
    prompt: str
    names: list[str]
    split: str = ""
    # More kinds that the encoder gave for single requests of this category, and each request with its kinds.
    drawn: list[str] = field(default_factory=list)
    requests: list[tuple[str, list[str]]] = field(default_factory=list)
    withheld: list[str] = field(default_factory=list)


def key(text: str) -> str:
    """Spellings of one phrase share a key: article, case, hyphens and a simple plural do not matter."""
    return " ".join(inventory.singular(inventory.words(text)))


def share(text: str) -> float:
    return int(hashlib.sha256(f"feedback/{text}".encode()).hexdigest()[:12], 16) / 16**12


def domains(path: Path = DOMAINS) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text("utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            split, names = (x.strip() for x in line.split("|"))
            for name in (n.strip() for n in names.split(";")):
                if name in out:
                    raise ValueError(f"the domain {name!r} occurs twice")
                out[name] = split
    return out


def lines(text: str) -> list[str]:
    """Names of a written list. The last line is dropped if the text did not end, because it can be cut."""
    parts = text.split("<|im_end|>")
    rows = parts[0].split("\n")
    if len(parts) == 1 and len(rows) > 1:
        rows = rows[:-1]
    rows = [re.sub(r"\s*[\(\[:–—].*$", "", re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", r)).strip(" .;,\"'*") for r in rows]
    return list(dict.fromkeys(r for r in rows if r))


def phrase(text: str) -> str | None:
    """A category must be a short phrase with an article, as a prompt would be."""
    text = text[:1].lower() + text[1:]
    plain = re.fullmatch(r"(?:an?|some) [a-zA-Z][a-zA-Z' -]*", text)
    return text if plain and 2 <= len(text.split()) <= 5 else None


def request(text: str, category: str, names: Iterable[str]) -> str | None:
    """A narrower request must be a short phrase and must not name a kind of its category."""
    text = text[:1].lower() + text[1:].rstrip(".")
    plain = re.fullmatch(r"(?:an?|some) [a-zA-Z][a-zA-Z' -]*", text)
    if not plain or not 3 <= len(text.split()) <= 12 or key(text) == key(category):
        return None
    own = tuple(key(text).split())
    parts = {own[i:j] for i in range(len(own)) for j in range(i + 1, len(own) + 1)}
    general = set(key(category).split())
    return None if any(tuple(k.split()) in parts and not set(k.split()) <= general for n in names if (k := key(n))) else text


def split_of(entry: Entry, far: str) -> str:
    """Whole domains are far. In the other domains the hash of the phrase chooses, so a new category changes no other."""
    if far == "far":
        return "far"
    u = share(key(entry.prompt))
    return "near" if u < 0.06 else "dev" if u < 0.09 else "train"


def audit(
    raw: Mapping[str, Mapping[str, Sequence[str]]],
    belongs: Mapping[tuple[str, str], float],
    hierarchies: Iterable[Mapping],
    tokens: Callable[[str, str], int],
    read_before: Iterable[str] = (),
    limit: float = 0.0,
    choices: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    fits: Mapping[tuple[str, str], float] | None = None,
    answers: int = 1,
) -> tuple[list[Entry], dict]:
    """``raw`` holds the written names by domain and category. ``belongs`` is the encoder's yes-minus-no score.

    ``choices`` holds, by category and request, the kinds that the encoder gave for this request. ``fits`` is the score
    of (request, name), with the same question and limit as the membership. Without it, no answer is removed for this.
    Overlap is counted over everything that training reads: the written names and the names drawn for requests.
    ``answers`` is the least number of answers that training may use for one request.
    ``read_before`` holds test categories of earlier experiments. They cannot be test categories again.
    """
    where, phrases, removed = domains(), inventory.protected_phrases(hierarchies), defaultdict(Counter)
    small = lambda name: name if name.isupper() else name.lower()  # noqa: E731

    def fault(prompt: str, name: str) -> str | None:
        k, own = key(name), key(prompt)
        return (
            "empty" if not k else "same as the category" if set(k.split()) <= set(own.split())
            else "too long" if len(name.split()) > WORDS or tokens(prompt, name) > TOKENS else "not plain text" if not re.fullmatch(r"[A-Za-z][A-Za-z' -]*", name)
            else "protected" if inventory.conflicts(name, phrases) else "not a member" if belongs.get((prompt, name), float("-inf")) < limit else None
        )  # fmt: skip

    before, seen, entries = {key(p) for p in read_before}, set(), []
    for domain, found in raw.items():
        for prompt, names in found.items():
            own, kept = key(prompt), []
            if own in seen:
                removed["category"]["written twice"] += 1
                continue
            seen.add(own)
            if inventory.conflicts(prompt, phrases):
                removed["category"]["protected"] += 1
                continue
            keys: set[str] = set()
            for name in names:
                k = key(name)
                if reason := "written twice" if k and k in keys else fault(prompt, name):
                    removed["name"][reason] += 1
                else:
                    keys.add(k)
                    kept.append(small(name))
            if len(kept) < LEAST:
                removed["category"]["too few names"] += 1
            else:
                entry = Entry(domain, prompt, kept[:MOST])
                spelled = {key(n): n for n in reversed(kept)}
                every = [*names, *(n for given in (choices or {}).get(prompt, {}).values() for n in given)]
                for text, given in (choices or {}).get(prompt, {}).items():
                    if request(text, prompt, every) is None or inventory.conflicts(text, phrases):
                        removed["request"]["names a kind or is no short phrase"] += 1
                        continue
                    good = []
                    for name in dict.fromkeys(given):
                        if reason := fault(prompt, name) or ("does not fit the request" if fits is not None and fits.get((text, name), float("-inf")) < limit else None):
                            removed["name of a request"][reason] += 1
                        else:
                            good.append(spelled.setdefault(key(name), small(name)))
                    if good:
                        entry.requests.append((text, list(dict.fromkeys(good))))
                entry.drawn = [n for n in dict.fromkeys(n for _, found in entry.requests for n in found) if n not in entry.names]
                entries.append(entry)
    # The larger list stays when two categories mean the same.
    sets = [{key(n) for n in e.names} for e in entries]
    order, chosen, holders = sorted(range(len(entries)), key=lambda i: (-len(sets[i]), entries[i].prompt)), [], defaultdict(set)
    for i in order:
        common = Counter(j for n in sets[i] for j in holders[n])
        if any(c / min(len(sets[i]), len(sets[j])) >= SAME for j, c in common.items()):
            removed["category"]["same members as another"] += 1
            continue
        chosen.append(i)
        for n in sets[i]:
            holders[n].add(i)
    kept_entries = [entries[i] for i in sorted(chosen)]
    for e in kept_entries:
        e.split = split_of(e, where.get(e.domain, "train"))
        if e.split != "train" and key(e.prompt) in before:
            if e.split == "far":
                e.split = "drop"
            else:
                e.split = "train"
    apart = [e for e in kept_entries if e.split in ("near", "far", "dev")]
    tests = [{key(n) for n in e.names} for e in apart]
    crowded = lambda own: any(len(own & t) / min(len(own), len(t)) >= SHARED for t in tests)  # noqa: E731
    for e in kept_entries:
        if e.split == "train" and crowded({key(n) for n in (*e.names, *e.drawn)}):
            e.split = "drop"
            alone = crowded({key(n) for n in e.names})
            removed["category"]["shares members with a test category" + ("" if alone else ", only through drawn names")] += 1
        elif e.split == "train":
            e.withheld = [n for n in (*e.names, *e.drawn) if withheld(n)]
    _clean_requests(kept_entries, apart, removed["request"], answers)
    kept_entries = [e for e in kept_entries if e.split != "drop" and sum(n not in e.withheld for n in e.names) >= LEAST // 2]
    return kept_entries, report(kept_entries, removed)


def withheld(name: str) -> bool:
    """15% of all names never train, in any category. Joined and separate spellings share one decision."""
    return share(key(name).replace(" ", "")) < 0.15


def _clean_requests(entries: Sequence[Entry], tests: Sequence[Entry], removed: Counter, least: int = 1) -> None:
    """Remove training requests whose text holds a name that must stay unknown, or the phrase of a near or far category.

    A request also leaves if fewer than ``least`` of its answers may train.
    """
    known = trained(entries)
    hidden = {key(n) for e in entries for n in (*e.names, *e.drawn)} - known
    phrases = {key(e.prompt) for e in tests if e.split in ("near", "far")}
    for e in entries:
        if e.split != "train":
            continue
        own, kept = supervision.grams(key(e.prompt)), []
        for text, names in e.requests:
            parts = supervision.grams(key(text)) - own
            if parts & hidden:
                removed["holds a withheld name or a name of a test category"] += 1
            elif parts & phrases:
                removed["holds the phrase of a test category"] += 1
            elif sum(n not in e.withheld for n in names) < least:
                removed["too few answers that training may use"] += 1
            else:
                kept.append((text, names))
        e.requests = kept
        e.drawn = [n for n in dict.fromkeys(n for _, found in kept for n in found) if n not in e.names]
        e.withheld = [n for n in e.withheld if n in e.names or n in e.drawn]


def exposure(entries: Sequence[Entry]) -> supervision.Exposure:
    """Everything that training reads: names, category phrases and request texts of the training categories."""
    part = [e for e in entries if e.split == "train"]
    return supervision.Exposure(trained(entries), [key(t) for e in part for t in (e.prompt, *(r for r, _ in e.requests))], second_names())


@functools.lru_cache(None)
def second_names(path: Path = SECOND_NAMES) -> dict[str, list[str]]:
    """Other names of a kind, by key. The list comes from WordNet and has no effect on training, only on the exposure report."""
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def trained(entries: Sequence[Entry]) -> set[str]:
    """Keys of all names that training sees. A withheld name is withheld in every category."""
    return {key(n) for e in entries if e.split == "train" for n in (*e.names, *e.drawn) if n not in e.withheld}


def report(entries: Sequence[Entry], removed: Mapping[str, Counter]) -> dict:
    known, uses = trained(entries), Counter(key(n) for e in entries if e.split == "train" for n in e.names if n not in e.withheld)
    seen = exposure(entries)
    out: dict = {"removed": {k: dict(v) for k, v in removed.items()}, "splits": {}}
    for split in ("train", "dev", "near", "far"):
        part = [e for e in entries if e.split == split]
        names = [key(n) for e in part for n in (*e.names, *e.drawn)]
        new = [n for n in names if n not in known]
        # Withheld names can only be judged against the names that training really uses.
        levels = Counter(seen.level(n) for n in {key(n) for e in part for n in e.names})
        out["splits"][split] = {"categories": len(part), "requests": sum(len(e.requests) for e in part), "names": len(names), "different names": len(set(names)), "names that training never sees": len(new), "listed names by exposure": dict(levels)}
    out["used most often"] = uses.most_common(20)
    out["share of the 20 most used names"] = round(sum(c for _, c in uses.most_common(20)) / max(sum(uses.values()), 1), 4)
    # A listed name that is a training category itself is rather general than specific.
    general = {key(e.prompt) for e in entries}
    phrases = {key(e.prompt) for e in entries if e.split in ("near", "far")}
    out["training categories that hold the phrase of a test category"] = sorted(e.prompt for e in entries if e.split == "train" and supervision.grams(key(e.prompt)) & phrases)[:100]
    out["names after requests"] = sum(len(names) for e in entries if e.split == "train" for _, names in e.requests)
    out["names that are categories themselves"] = sorted({n for n in uses if n in general})[:50]
    out["not detected by rules"] = ["two names for one kind", "invented names", "wrong members that the encoder also accepts", "kinds that all lists leave out"]
    return out


def nested(entries: Sequence[Entry], sizes: Sequence[int]) -> dict[int, list[Entry]]:
    """Training subsets for a learning curve. Every smaller set is part of the larger ones."""
    train = sorted((e for e in entries if e.split == "train"), key=lambda e: share(f"order/{e.prompt}"))
    return {n: train[:n] for n in sizes if n <= len(train)}


def exposures(entries: Sequence[Entry], steps: int, categories: int, names: int) -> dict:
    """How often training sees each category and each different name on average."""
    different = {key(n) for e in entries for n in e.names if n not in e.withheld}
    return {"categories": len(entries), "different_names": len(different), "steps": steps, "draws_per_category": round(steps * categories / len(entries), 1),
            "draws_per_name": round(steps * categories * names / max(len(different), 1), 1)}  # fmt: skip


def dump(entries: Sequence[Entry]) -> list[dict]:
    return [asdict(e) for e in entries]


def load(rows: Sequence[Mapping]) -> list[Entry]:
    return [Entry(**r) for r in rows]
