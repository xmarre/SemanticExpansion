"""Checks of the teacher data: known pairs for the member check, relations between names, and a sample that is read.

``training/membership-controls.txt`` holds the known pairs. Its two halves share no category and no name. One half sets
the limit of the member check, and only the other half says how good the limit is.
All limits in this file are fixed before any teacher text exists.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from semantic_expansion.slots import controls, inventory

CONTROLS = inventory.ROOT / "training" / "membership-controls.txt"
KINDS_OF_PAIRS = ("right", "related", "unrelated", "overlap")
GROUPS = inventory.ROOT / "training" / "membership-groups.txt"
KINDS_OF_GROUPS = ("close", "invented", "attribute", "ambiguous", "valid")
# Least share of known members that the check keeps, and largest share of known wrong pairs that it accepts.
KEEPS, ACCEPTS = 0.8, 0.2
# A reader answers each question for every sampled (category, request, name). "at least" or "at most" this share.
CRITERIA = {
    "member": ("at least", 0.80),  # the name belongs to the category
    "fits": ("at least", 0.75),  # the name also fits the narrower request
    "narrows": ("at least", 0.80),  # the request is a real and visible restriction of the category
    "leaks": ("at most", 0.05),  # the request names or defines one kind
    "real": ("at least", 0.90),  # the name is a real, established kind of thing
    "visual": ("at least", 0.85),  # a picture can show this kind, and it is specific
    "redundant": ("at most", 0.20),  # share of the answers of a request that repeat another answer in other words
}
SAMPLE = 150
WRONG_NAMES = 0.2  # largest share of wrong names in the lists of ``sample.txt``


# Known pairs


@dataclass(frozen=True)
class Pair:
    half: str  # "set" or "test"
    kind: str
    category: str
    name: str


def pairs(path: Path = CONTROLS, kinds: Collection[str] = KINDS_OF_PAIRS) -> list[Pair]:
    out = []
    for line in path.read_text("utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            half, kind, category, names = (x.strip() for x in line.split("|"))
            if half not in ("set", "test") or kind not in kinds:
                raise ValueError(f"unknown half or kind: {line!r}")
            out += [Pair(half, kind, category, n.strip()) for n in names.split(",")]
    return out


def groups(path: Path = GROUPS) -> list[Pair]:
    """Harder pairs. They are reported apart, and they never set the limit of the member check."""
    return pairs(path, KINDS_OF_GROUPS)


def group_check(score: Mapping[tuple[str, str], float], limit: float) -> dict:
    """How often does the encoder accept each harder group, with the limit of the ordinary known pairs?

    A name counts as accepted by the encoder. That does not say whether the kind exists.
    """
    out: dict = {}
    for half in ("set", "test"):
        rows = [(p, score[p.category, p.name]) for p in groups() if p.half == half]
        out[half] = {k: {"accepted": a, "pairs": n, "interval": controls.interval(a, n)} for k, (a, n) in _rates(rows, limit).items()}
    return out


def _rates(scored: Sequence[tuple[Pair, float]], limit: float) -> dict[str, tuple[int, int]]:
    found = defaultdict(lambda: [0, 0])
    for p, score in scored:
        found[p.kind][0] += score >= limit
        found[p.kind][1] += 1
    return {k: tuple(v) for k, v in found.items()}


def member_check(score: Mapping[tuple[str, str], float], known: Sequence[Pair]) -> dict:
    """Set the limit on one half and judge it on the other half. Related and unrelated wrong pairs count equally."""
    half = lambda name: [(p, score[p.category, p.name]) for p in known if p.half == name and p.kind != "overlap"]  # noqa: E731
    first, second = half("set"), half("test")
    share = lambda x: x[0] / x[1]  # noqa: E731
    wrong = lambda r: (share(r["related"]) + share(r["unrelated"])) / 2  # noqa: E731
    limit = max(sorted({s for _, s in first}), key=lambda x: share((r := _rates(first, x))["right"]) - wrong(r))
    out = {"limit": limit}
    for name, rows in (("set", first), ("test", second)):
        r = _rates(rows, limit)
        out[name] = {"keeps_right": share(r["right"]), "accepts_wrong": wrong(r), "categories": len({p.category for p, _ in rows}),
                     "by_kind": {k: {"accepted": a, "pairs": n, "interval": controls.interval(a, n)} for k, (a, n) in r.items()}}  # fmt: skip
    out["passed"] = out["test"]["keeps_right"] >= KEEPS and out["test"]["accepts_wrong"] <= ACCEPTS
    return out


# Relations between names


def ends(key: str) -> list[str]:
    """The key and all its shorter ends: "king cobra" gives "king cobra" and "cobra"."""
    own = key.split()
    return [" ".join(own[i:]) for i in range(len(own))]


def begins(key: str) -> list[str]:
    """The key and all its shorter starts: "mango tree" gives "mango tree" and "mango"."""
    own = key.split()
    return [" ".join(own[:i]) for i in range(len(own), 0, -1)]


def grams(key: str, longest: int = 6) -> set[str]:
    own = key.split()
    return {" ".join(own[i:j]) for i in range(len(own)) for j in range(i + 1, min(i + longest, len(own)) + 1)}


class Exposure:
    """How near is a name to everything that training reads?

    ``seen``: the same key is a training name. ``related``: another spelling, a broader or narrower name with the same
    last words, a name that begins with a whole training name or begins one ("mango", "mango tree"), or the name occurs in
    the text of a training prompt or request. ``second`` holds other names of a kind ("puma", "cougar"), and a name with a
    trained second name is related. ``absent``: none of these.
    """

    def __init__(self, names: Collection[str], texts: Iterable[str] = (), second: Mapping[str, Collection[str]] | None = None):
        self.names, self.second = set(names), second or {}
        self.begin = {b for k in self.names for b in begins(k)[1:]}
        self.forms = {f for k in self.names for f in _forms(k)}
        self.wider = {e for k in self.names for e in ends(k)[1:]}
        self.text = set().union(*(grams(t) for t in texts)) if texts else set()

    def level(self, key: str) -> str:
        if key in self.names:
            return "seen"
        near = (
            not self.forms.isdisjoint(_forms(key)) or key in self.wider or key in self.begin or key in self.text
            or any(e in self.names for e in (*ends(key)[1:], *begins(key)[1:])) or not self.names.isdisjoint(self.second.get(key, ()))
        )  # fmt: skip
        return "related" if near else "absent"


def _forms(key: str) -> set[str]:
    """The key with joined words, and its words in a fixed order."""
    return {key.replace(" ", ""), " ".join(sorted(key.split()))}


# The sample that is read


def sample(entries: Sequence, share, count: int = SAMPLE) -> list[dict]:
    """One request of each of ``count`` training categories and one of its answers, all chosen by hashes."""
    rows = []
    usable = sorted((e for e in entries if e.split == "train" and e.requests), key=lambda e: share("triple/" + e.prompt))
    for e in usable[:count]:
        text, names = min(e.requests, key=lambda r: share(f"triple/{e.prompt}/{r[0]}"))
        rows.append({"id": len(rows), "category": e.prompt, "request": text, "name": min(names, key=lambda n: share(f"triple/{text}/{n}")), "all_answers": names})
    return rows


def accept(rows: Sequence[Mapping], read: Sequence[Mapping], lists: Mapping[str, int]) -> dict:
    """``lists`` counts all and the wrong names of ``sample.txt``. ``read`` holds the answers of the reader: true or false for each question, and the number of redundant answers."""
    if [r["id"] for r in rows] != [r["id"] for r in read]:
        raise ValueError("every sampled relation needs exactly one reading, in the same order")
    out: dict = {"relations": len(rows), "questions": {}}
    for question, (side, limit) in CRITERIA.items():
        if question == "redundant":
            hits, count = sum(int(r[question]) for r in read), sum(len(r["all_answers"]) for r in rows)
        else:
            hits, count = sum(bool(r[question]) for r in read), len(read)
        value = hits / max(count, 1)
        out["questions"][question] = {"share": round(value, 4), "of": count, "interval": controls.interval(hits, count), "needs": f"{side} {limit}", "ok": value >= limit if side == "at least" else value <= limit}
    out["all_right"] = round(sum(r["member"] and r["fits"] and r["real"] and not r["leaks"] for r in read) / max(len(read), 1), 4)
    out["lists"] = {**lists, "share": round(lists["wrong"] / lists["names"], 4), "needs": f"at most {WRONG_NAMES}", "ok": lists["wrong"] / lists["names"] <= WRONG_NAMES}
    out["passed"] = len(rows) >= SAMPLE and out["lists"]["ok"] and all(q["ok"] for q in out["questions"].values())
    return out
