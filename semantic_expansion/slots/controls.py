"""Reusable rules for a reader that says which kind a set of rows holds, and for decisions that build on it.

A control is described by what it *contains*: identities with weights. Its role follows from this content and cannot be
stated by hand. Rows that hold a part of the target are therefore never counted as rows without the target.

A reader is calibrated on controls with known content before it judges anything unknown. ``calibrate`` answers "usable",
"not usable" or "undecided". A decision about generated rows always has a second source, the match of the fused states,
and says what remains when the reader is not usable.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

# What the reader must do in each role.
ROLES = {
    "positive": "names the target",
    "ambiguous": "reported only: the content has several correct names",
    "mixture": "reported by share of the target: no expectation of zero",
    "sibling": "names the other member and not the target",
    "unrelated": "does not name the target or a member of the category",
    "random": "does not name the target or a member of the category",
    "empty": "does not name the target or a member of the category",
}
WITHOUT_TARGET = ("sibling", "unrelated", "random", "empty")


@dataclass(frozen=True)
class Content:
    """What a control holds. ``weights`` belong to ``(category, kind)`` pairs. ``noise`` marks rows without any kind."""

    weights: tuple[tuple[tuple[str, str], float], ...] = ()
    noise: bool = False

    def share(self, category: str, kind: str, same: Callable[[str, str], bool] = str.__eq__) -> float:
        total = sum(w for _, w in self.weights)
        return sum(w for (_, k), w in self.weights if same(k, kind)) / total if total else 0.0


def content(weights: Mapping[tuple[str, str], float] | None = None, noise: bool = False) -> Content:
    found = tuple((k, float(w)) for k, w in (weights or {}).items() if w)
    if any(w < 0 for _, w in found):
        raise ValueError("a weight is negative")
    if found and noise:
        raise ValueError("noise added to a kind is a mixture. Give it as a kind with a weight and do not mark it as noise")
    return Content(found, noise)


def role(what: Content, category: str, kind: str, same: Callable[[str, str], bool] = str.__eq__, ambiguous: bool = False) -> str:
    """The role follows from the content. ``ambiguous`` is only possible for rows that hold the target alone."""
    part = what.share(category, kind, same)
    if part > 0:
        return ("ambiguous" if ambiguous else "positive") if math.isclose(part, 1) else "mixture"
    if what.noise:
        return "random"
    if not what.weights:
        return "empty"
    own = [c == category for (c, _), _ in what.weights]
    if len(own) == 1:
        return "sibling" if own[0] else "unrelated"
    # Several other kinds of the category hold no target, but they describe the category.
    return "blend of siblings" if any(own) else "unrelated"


@dataclass(frozen=True)
class Answer:
    """One reading of one control. ``named`` is the kind that the reader gave, or nothing."""

    category: str
    kind: str
    content: Content
    named: str | None
    member: bool  # the answer is a member of the asked category
    ambiguous: bool = False


@dataclass(frozen=True)
class Limits:
    reads: float = 0.8  # share of positive controls with the right name
    follows: float = 0.7  # share of sibling controls where the reader names the sibling
    false: float = 0.1  # share of controls without the target where it is still named
    member: float = 0.2  # share of controls without any member where a member is named
    least: int = 20  # rows for each deciding role
    sure: float = 0.9  # two-sided confidence of the intervals


def interval(hits: int, count: int, sure: float = 0.9) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval of a share, by bisection."""
    if not count:
        return 0.0, 1.0
    tail = (1 - sure) / 2
    at_least = lambda p, k: sum(math.comb(count, i) * p**i * (1 - p) ** (count - i) for i in range(k, count + 1))  # noqa: E731

    def solve(f: Callable[[float], bool]) -> float:
        low, high = 0.0, 1.0
        for _ in range(50):
            mid = (low + high) / 2
            low, high = (mid, high) if f(mid) else (low, mid)
        return (low + high) / 2

    return (0.0 if hits == 0 else solve(lambda p: at_least(p, hits) < tail)), (1.0 if hits == count else solve(lambda p: 1 - at_least(p, hits + 1) > tail))


def above(hits: int, count: int, limit: float, sure: float = 0.9) -> str:
    """Compare a share with a limit: ``yes``, ``no``, or ``open`` when the interval holds the limit."""
    low, high = interval(hits, count, sure)
    return "yes" if low >= limit else "no" if high < limit else "open"


def calibrate(answers: Sequence[Answer], limits: Limits = Limits(), same: Callable[[str, str], bool] = str.__eq__) -> dict:
    """Decide from known content if the reader can be used. A point estimate decides, and the interval shows its reach."""
    by: dict[str, list[tuple[bool, bool, bool, float]]] = {}
    for a in answers:
        kind_of = role(a.content, a.category, a.kind, same, a.ambiguous)
        target = a.named is not None and same(a.named, a.kind)
        # In a sibling control the right answer is the kind that the rows hold.
        held = a.named is not None and any(same(a.named, k) for (_, k), _ in a.content.weights)
        by.setdefault(kind_of, []).append((target, held, a.member, a.content.share(a.category, a.kind, same)))
    share = lambda rows, i: sum(r[i] for r in rows) / len(rows)  # noqa: E731
    roles = {k: {"rows": len(r), "names_target": share(r, 0), "names_content": share(r, 1), "names_member": share(r, 2), "target_interval": interval(sum(x[0] for x in r), len(r), limits.sure)}
             for k, r in by.items()}  # fmt: skip
    mixtures = sorted(by.get("mixture", []), key=lambda r: r[3])
    doses = {round(d, 3): share([r for r in mixtures if r[3] == d], 0) for d in dict.fromkeys(r[3] for r in mixtures)}
    checks: dict[str, bool | None] = {}
    enough = lambda *names: sum(roles[n]["rows"] for n in names if n in roles) >= limits.least  # noqa: E731
    checks["reads the target"] = roles["positive"]["names_target"] >= limits.reads if enough("positive") else None
    checks["follows the content"] = roles["sibling"]["names_content"] >= limits.follows if enough("sibling") else None
    # Each role without the target is tested apart, so many easy rows cannot hide a bad role.
    present = [n for n in WITHOUT_TARGET if n in roles]
    checks["no false target"] = all(roles[n]["names_target"] <= limits.false for n in present) if present and all(enough(n) for n in present) else None
    foreign = [n for n in ("unrelated", "random", "empty") if n in roles]
    checks["no false member"] = all(roles[n]["names_member"] <= limits.member for n in foreign) if foreign and all(enough(n) for n in foreign) else None
    verdict = "not usable" if False in checks.values() else "undecided" if None in checks.values() else "usable"
    return {"verdict": verdict, "checks": checks, "roles": roles, "mixtures": doses, "limits": vars(limits)}


# Decisions about generated rows


@dataclass(frozen=True)
class Need:
    """One measure of a claim. ``base`` is the same measure for the strongest control, which must be clearly lower."""

    hits: int
    count: int
    limit: float
    base: tuple[int, int] = (0, 0)
    gain: float = 0.0  # least distance to the control


def met(need: Need, sure: float = 0.9) -> str:
    """``yes`` needs the interval above the limit and a clear distance to the control."""
    if not need.count:
        return "open"
    first = above(need.hits, need.count, need.limit, sure)
    if not need.base[1]:
        return first
    low, high = interval(need.hits, need.count, sure)
    other_low, other_high = interval(*need.base, sure)
    apart = "yes" if low > other_high and need.hits / need.count - need.base[0] / need.base[1] >= need.gain else "no" if high < other_low or need.hits / need.count <= need.base[0] / need.base[1] else "open"
    return "no" if "no" in (first, apart) else "open" if "open" in (first, apart) else "yes"


def decide(state: Need, reader: Need | None, calibration: str) -> dict:
    """Join the two sources. The reader can raise or limit a claim, but never replace the match of the states."""
    states, words = met(state), met(reader) if reader and calibration == "usable" else "not usable"
    if states == "yes":
        verdict = {"yes": "shown", "no": "states match, but the reader disagrees", "open": "states match, reader open", "not usable": "states match only"}[words]
    elif states == "open":
        verdict = "undecided"
    else:
        verdict = "the reader is satisfied without matching states" if words == "yes" else "not shown"
    return {"verdict": verdict, "states": states, "reader": words}
