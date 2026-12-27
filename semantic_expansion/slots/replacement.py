"""Build the replacement training text from the written inventories in ``training/replacement``.

One source line is one category::

    a dagger :: stiletto/a, kris/b, tanto/b :: aP used by duelists in Europe; bO from Asia

The letters after a name say which requests it answers. A request starts with its letter and its type, so its answers
are always members of the inventory. The rules are in ``docs/experiments/krea2-replacement-text.md``. Everything that
this module leaves out is written down with a reason. It runs on the CPU and needs no model.
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from semantic_expansion.slots import inventory, teacher

SOURCES = inventory.ROOT / "training" / "replacement"
BUILT = SOURCES / "built"
TYPES = {"H": "habitat", "F": "function", "O": "origin", "P": "period", "S": "structure", "B": "biology or physics", "C": "context of use", "Y": "style or class"}
MOST_ANSWERS, LONGEST = 0.75, 12
ALIKE = 0.8  # a joined request with this overlap of answers with another request says nothing new
# These words say nothing about an answer, so they do not count as an echo.
JOINED = ("with", "from", "without", "native", "found", "used", "made", "worn", "sold", "played", "eaten", "served", "known", "grown")
PLAIN = {"with", "that", "from", "and", "the", "for", "its", "his", "her", "one", "two", "all", "not", "who", "whose", "have", "has", "are", "used", "made", "into", "onto", "over", "under"}
# Heads that are too general to support a membership.
GENERAL = {"object", "item", "thing", "piece", "part", "form", "kind", "type", "sort", "product", "figure", "structure", "device", "material", "group", "worker", "person", "body", "article", "component", "feature", "place", "animal", "plant", "food", "dish", "species", "breed", "variety", "relative", "work", "style", "way", "game", "design"}  # fmt: skip


@dataclass
class Source:
    domain: str
    category: str
    names: list[str]
    requests: list[tuple[str, str, list[str]]]  # type, text after the category, answers
    place: str = ""


def parse(lines: Iterable[str], place: str = "") -> list[Source]:
    out, domain = [], None
    for number, line in enumerate(lines, 1):
        line, here = line.strip(), f"{place}:{number}"
        if line.startswith("##"):
            domain = line[2:].strip()
        elif line and not line.startswith("#"):
            parts = [x.strip() for x in line.split("::")]
            if len(parts) != 3 or not domain:
                raise ValueError(f"{here}: a line needs a domain, a category, names and requests")
            names, tags = zip(*((n.strip(), t.strip()) for n, _, t in (x.partition("/") for x in parts[1].split(","))))
            requests = []
            for text in filter(None, (r.strip() for r in parts[2].split(";"))):
                found = re.fullmatch(rf"([a-z])([{''.join(TYPES)}]) (\S.*)", text)
                if not found:
                    raise ValueError(f"{here}: {text!r} is no request")
                requests.append((found[2], found[3], [n for n, t in zip(names, tags) if found[1] in t]))
            out.append(Source(domain, parts[0], list(names), requests, here))
    return out


def sources(folder: Path = SOURCES) -> list[Source]:
    return [s for f in sorted(folder.glob("[0-9]*.txt")) for s in parse(f.read_text("utf-8").splitlines(), f.name)]


def withdrawn(files: Sequence[Path] = (SOURCES / "withdrawn.txt", SOURCES / "unsupported.txt")) -> dict[tuple[str, str], str]:
    """Reasons for the names that a later check took out, by category without its article and by name."""
    rows = [[x.strip() for x in line.split("::")] for file in files for line in file.read_text("utf-8").splitlines() if line.strip() and not line.startswith("#")]
    return {(teacher.key(category), teacher.key(name)): reason for category, names, reason in rows for name in names.split(",")}


class WordNet:
    """Nouns of the WordNet 3.1 database files. The files are read only and are not part of the repository."""

    def __init__(self, folder: Path):
        self.index, self.words, self.above = {}, {}, {}
        for line in (folder / "index.noun").read_text("utf-8").splitlines():
            if not line.startswith(" "):
                parts = line.split()
                self.index[parts[0]] = parts[-int(parts[2]) :]
        for line in (folder / "data.noun").read_text("utf-8").splitlines():
            if not line.startswith(" "):
                p = line.partition("|")[0].split()
                count = int(p[3], 16)
                k = 4 + 2 * count
                self.words[p[0]] = [p[4 + 2 * i].split("(")[0].replace("_", " ") for i in range(count)]
                self.above[p[0]] = [p[k + 2 + 4 * i] for i in range(int(p[k])) if p[k + 1 + 4 * i] in ("@", "@i")]
        self.up = functools.lru_cache(None)(self._up)

    def senses(self, name: str) -> list[str]:
        own = name.lower().replace(" ", "_")
        forms = [own, own.replace("_", "-"), own.replace("-", "_"), own.replace("_", ""), own.replace("-", ""), teacher.key(name).replace(" ", "_")]
        return next((self.index[f] for f in forms if f in self.index), [])

    def _up(self, sense: str) -> frozenset[str]:
        return frozenset({sense}.union(*(self.up(a) for a in self.above[sense])))

    def heads(self, category: str) -> list[str]:
        """Senses of the parts of a category phrase that can stand for the whole."""
        own = category.lower().split()[1:]
        parts = {" ".join(own[i:j]) for i in range(len(own)) for j in range(i + 1, len(own) + 1)}
        return [s for p in parts if teacher.key(p) not in GENERAL for s in self.senses(p)]

    def below(self, name: str, category: str) -> list[str]:
        heads = set(self.heads(category))
        return [s for s in self.senses(name) if (self.up(s) & heads) - {s}]

    def synonyms(self, text: str) -> set[str]:
        """Other words for each word of a text, in its first sense."""
        return {w for x in content(text) for s in self.senses(x)[:1] for w in self.words[s]}

    def aliases(self, name: str, category: str) -> set[str]:
        """Other words of the sense that belongs to the category, or of the first sense."""
        chosen = self.below(name, category) or self.senses(name)[:1]
        return {w for s in chosen for w in self.words[s] if teacher.key(w) != teacher.key(name)}


def one_name(file: Path = SOURCES / "one-name.txt") -> dict[str, str]:
    """The kept name for every other name of the same kind."""
    out = {}
    for line in file.read_text("utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            kept, _, others = line.partition("<-")
            out |= {teacher.key(n): kept.strip() for n in others.split(",")}
    if clash := out.keys() & {teacher.key(n) for n in out.values()}:
        raise ValueError(f"both a kept and another name: {sorted(clash)}")
    return out


def content(text: str) -> list[str]:
    return [w for w in teacher.key(text).replace("-", " ").split() if len(w) > 2 and w not in PLAIN]


def starts(text: str) -> set[str]:
    return {w[:4] for w in content(text)}


def echoes(suffix: str, category: str, forms: Iterable[str], synonyms: Collection[str] = ()) -> str | None:
    """How does the text of a request repeat a word of an answer? Words of the category itself do not count.

    ``forms`` holds the name and its second names, ``synonyms`` other words for the words of the request.
    """
    general = starts(category)
    said = [w for w in content(suffix) if w[:4] not in general]
    own = [w for form in forms for w in content(form) if w[:4] not in general]
    if {w[:4] for w in said} & {w[:4] for w in own}:
        return "a word"
    if any(len(w) > 3 and len(x) > 3 and (w in x or x in w) for w in own for x in said):
        return "a part of a word"
    return "a synonym" if {w[:5] for x in synonyms for w in content(x) if len(w) > 4} & {w[:5] for w in own if len(w) > 4} else None


@dataclass
class Built:
    category: str
    domain: str
    names: list[str]
    evidence: dict[str, str]
    requests: list[dict] = field(default_factory=list)


def build(found: Sequence[Source], phrases: Collection[tuple[str, ...]], wordnet: WordNet | None = None, references: Mapping[str, Collection[str]] | None = None, out_again: Mapping[tuple[str, str], str] | None = None, same: Mapping[str, str] | None = None) -> tuple[list[Built], list[dict]]:
    """Apply the rules. ``references`` holds, by category, the names that a reference page supports. ``out_again`` holds the withdrawn names, ``same`` the kept name of every second name."""
    out_again, open_ = out_again or {}, set(out_again or ())
    out, rejected, seen = [], [], {}
    references = {k: {teacher.key(n) for n in v} for k, v in (references or {}).items()}

    def reject(kind: str, category: str, reason: str, **more) -> None:
        rejected.append({"kind": kind, "category": category, "reason": reason, **more})

    for s in found:
        own = teacher.key(s.category)
        renamed = {n: (same or {}).get(teacher.key(n), n) for n in s.names}
        if teacher.phrase(s.category) != s.category:
            reject("category", s.category, "no short phrase")
            continue
        if own in seen or inventory.conflicts(s.category, phrases):
            reject("category", s.category, "written twice" if own in seen else "holds a concept of the evaluation")
            continue
        seen[own] = s
        kept: dict[str, str] = {}
        other: dict[str, set[str]] = {}
        for written_as in s.names:
            name, k = renamed[written_as], teacher.key(renamed[written_as])
            aliases = (wordnet.aliases(name, s.category) if wordnet else set()) | ({written_as} - {name})
            twin = next((n for q, n in kept.items() if q in {teacher.key(a) for a in aliases}), None)
            # A list of withdrawn names can hold the written or the kept name.
            first = next((x for x in ((own, teacher.key(written_as)), (own, k)) if x in out_again), None)
            open_.discard(first)
            reason = (
                f"withdrawn: {out_again[first]}" if first
                else "empty or the category itself" if set(k.split()) <= set(own.split())
                else "not plain text" if not re.fullmatch(r"[A-Za-z][A-Za-z' -]*", name) or len(name.split()) > teacher.WORDS
                else "a concept of the evaluation" if inventory.conflicts(name, phrases)
                else "written twice" if k in kept else f"second name of {twin}" if twin else None
            )  # fmt: skip
            if reason:
                reject("name", s.category, reason, name=name)
            else:
                kept[k], other[name] = name, aliases
        names = list(kept.values())[: teacher.MOST]
        if len(names) < teacher.LEAST:
            reject("category", s.category, "too few names", names=names)
            continue
        level = lambda n: "written" if not wordnet else "member" if wordnet.below(n, s.category) else "reference" if teacher.key(n) in references.get(s.category, ()) else "known" if wordnet.senses(n) else "written"  # noqa: E731, B023
        entry = Built(s.category, s.domain, names, {n: level(n) for n in names})
        if len(kept) > teacher.MOST:
            reject("name", s.category, "more names than an inventory holds", name=", ".join(list(kept.values())[teacher.MOST :]))
        _requests(entry, [(t, x, list(dict.fromkeys(renamed[n] for n in answers))) for t, x, answers in s.requests], other, phrases, reject, wordnet)
        out.append(entry)
    if open_:
        raise ValueError(f"withdrawn names that no inventory holds: {sorted(open_)}")
    return out, rejected


def _requests(entry: Built, written: Sequence[tuple[str, str, list[str]]], aliases: Mapping[str, set[str]], phrases: Collection[tuple[str, ...]], reject, wordnet: WordNet | None = None) -> None:
    category, used, single = entry.category, {}, []

    def add(types: str, suffix: str, answers: list[str], silent: bool = False) -> None:
        text, answers = f"{category} {suffix}", [n for n in answers if n in entry.names]
        synonyms = wordnet.synonyms(suffix) if wordnet else ()
        echo = [n for n in answers if echoes(suffix, category, (n, *aliases[n]), synonyms)]
        if echo and not silent:
            reject("answer", category, "the request holds a word of the name, a part of it or a synonym", request=text, names=echo)
        answers = [n for n in answers if n not in echo]
        reason = (
            "names a kind or is no short phrase" if teacher.request(text, category, entry.names) is None or inventory.conflicts(text, phrases)
            else "fewer than two answers" if len(answers) < 2 else "too many answers" if len(answers) > MOST_ANSWERS * len(entry.names)
            else "same answers as another request" if frozenset(answers) in used
            else "nearly the same answers as another request" if silent and any(len(u & set(answers)) >= ALIKE * len(u | set(answers)) for u in used) else None
        )  # fmt: skip
        if reason:
            if not silent:
                reject("request", category, reason, request=text, answers=answers)
            return
        used[frozenset(answers)] = text
        entry.requests.append({"request": text, "types": types, "answers": [n for n in entry.names if n in answers]})
        if len(types) == 1:
            single.append((types, suffix, answers))

    for kind, suffix, answers in written:
        add(kind, suffix, answers)
    # Two properties at once. The answers are the names that have both, and they must be fewer than for each property.
    alone = list(single)
    for i, (a, first, names) in enumerate(alone):
        for b, second, more in alone[i + 1 :]:
            both = [n for n in names if n in more]
            # Words after "that" or "who" stand last, and a bare adjective is not joined: "from Italy and that flies".
            left, right = sorted((first, second), key=lambda x: x.split()[0] in ("that", "who"))
            joined = f"{left} and {right}"
            if left.split()[0] not in JOINED or right.split()[0] not in (*JOINED, "that", "who"):
                continue
            if 2 <= len(both) < min(len(names), len(more)) and not re.search(r"\b(or|and)\b", f"{first} {second}") and len(f"{category} {joined}".split()) <= LONGEST:
                add(a + b, joined, both, silent=True)
    # One of two properties. Only texts that begin with the same word are joined, so the request stays plain English.
    for i, (a, first, names) in enumerate(alone):
        for b, second, more in alone[i + 1 :]:
            either = [n for n in entry.names if n in names or n in more]
            joined = f"{first} or {second}"
            if len(either) > max(len(names), len(more)) and first.split()[0] == second.split()[0] and not re.search(r"\b(or|and)\b", f"{first} {second}") and len(f"{category} {joined}".split()) <= LONGEST:
                add(f"{a}/{b}", joined, either, silent=True)


def second_names(built: Sequence[Built], wordnet: WordNet) -> dict[str, list[str]]:
    """By key, the names of the text that WordNet gives as other names of the same thing. Both directions."""
    every = {teacher.key(n) for b in built for n in b.names}
    out: dict[str, set[str]] = defaultdict(set)
    for b in built:
        for n in b.names:
            k = teacher.key(n)
            for other in ({teacher.key(a) for a in wordnet.aliases(n, b.category)} & every) - {k}:
                out[k].add(other)
                out[other].add(k)
    return {k: sorted(v) for k, v in sorted(out.items())}


def tables(built: Sequence[Built]) -> dict[str, dict]:
    """The three files that the list command and the audit read."""
    raw: dict[str, dict] = defaultdict(dict)
    for b in built:
        raw[b.domain][b.category] = b.names
    return {"raw.json": dict(raw), "choices.json": {b.category: {r["request"]: r["answers"] for r in b.requests} for b in built}, "categories.json": {d: list(c) for d, c in raw.items()}}


def summary(built: Sequence[Built], rejected: Sequence[Mapping]) -> dict:
    return {
        "categories": len(built), "names": sum(len(b.names) for b in built), "different names": len({teacher.key(n) for b in built for n in b.names}),
        "requests": sum(len(b.requests) for b in built), "requests with both of two properties": sum(len(r["types"]) == 2 for b in built for r in b.requests),
        "requests with one of two properties": sum("/" in r["types"] for b in built for r in b.requests),
        "evidence": dict(Counter(e for b in built for e in b.evidence.values())),
        "rejected": {k: dict(Counter(re.sub(r"(second name) of .*", r"\1", r["reason"]) for r in rejected if r["kind"] == k)) for k in ("category", "name", "request", "answer")},
    }  # fmt: skip


def protected() -> set[tuple[str, ...]]:
    return inventory.protected_phrases(json.loads(p.read_text()) for p in sorted((inventory.ROOT / "concepts").glob("*.json")))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wordnet", type=Path, required=True, help="folder with index.noun and data.noun of WordNet 3.1")
    parser.add_argument("--out", type=Path, default=BUILT)
    args = parser.parse_args(argv)
    wordnet = WordNet(args.wordnet)
    built, rejected = build(sources(), protected(), wordnet, None, withdrawn(), one_name())
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in {**tables(built), "rejected.json": rejected, "second-names.json": second_names(built, wordnet), "inventories.json": [vars(b) for b in built]}.items():
        (args.out / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(summary(built, rejected), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
