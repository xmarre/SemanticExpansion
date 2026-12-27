"""Read the saved answers of a finished run without any model: exposure, margins, density, domains and repetition.

Nothing here changes a verdict. ``learned_feedback.judge`` holds the fixed rules, and this report shows what is behind them.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion.slots import selection, teacher

MARGINS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
SHARE, KINDS = 0.5, 4


def _mean(rows: Sequence[float]) -> float | None:
    return round(sum(rows) / len(rows), 4) if rows else None


def _by(rows: Sequence[Mapping], key: Callable[[Mapping], object]) -> dict:
    out = defaultdict(list)
    for r in rows:
        out[key(r)].append(r)
    return dict(sorted(out.items(), key=lambda x: str(x[0])))


def effective(kinds: Sequence[str]) -> float:
    count = Counter(kinds)
    return round(math.exp(-sum(c / len(kinds) * math.log(c / len(kinds)) for c in count.values())), 3) if kinds else 0.0


def construction(rows: Sequence[Mapping], exposure) -> dict:
    """Rebuilt names of one part, by exposure, token count and by the distance to the nearest other kind."""
    own = [r for r in rows if r["arm"] == "trained"]
    crowded = sorted(own, key=lambda r: r["crowding"])
    size = max(-(-len(crowded) // 4), 1)
    right = lambda part: {"names": len(part), "right": _mean([r["right"] for r in part]), "nearest_is_right": _mean([r["nearest"] == r["name"] for r in part])}  # noqa: E731
    return {
        "arms": {arm: {**right(part), "closing_cosine": _mean([r["closing"] for r in part])} for arm, part in _by(rows, lambda r: r["arm"]).items()},
        "by_exposure": {k: right(part) for k, part in _by(own, lambda r: exposure.level(r["name"])).items()},
        "by_tokens": {str(k): right(part) for k, part in _by(own, lambda r: r["tokens"]).items()},
        "from_crowded_to_free": [{"nearest_other_kind": _mean([r["crowding"] for r in crowded[k : k + size]]), **right(crowded[k : k + size])} for k in range(0, len(crowded), size)],
        "right_by_margin": {str(m): _mean([r["nearest"] == r["name"] and r["ratio"] <= m for r in own]) for m in MARGINS},
        "confused_with_the_same_category": _mean([r["nearest"] != r["name"] and r.get("same_category", False) for r in own]),
    }  # fmt: skip


def answers(rows: Sequence[Mapping], entries: Sequence[teacher.Entry], exposure, general: set[str]) -> dict:
    """The answers of one arm in one split. ``rows`` hold all seeds of all categories."""
    by = _by(rows, lambda r: r["category"])
    good = [r for r in rows if r["valid"]]

    def passing(part: Sequence[Mapping], margin: float) -> bool:
        found = [r["kind"] for r in part if r["near"] and r["ratio"] <= margin]
        return len(found) / len(part) >= SHARE and len(set(found)) >= KINDS

    passed = {c: sum(r["valid"] for r in part) / len(part) >= SHARE and len({r["kind"] for r in part if r["valid"]}) >= KINDS for c, part in by.items()}
    domains = _by([{"domain": entries[c].domain, "passed": ok} for c, ok in passed.items()], lambda r: r["domain"])
    without = {d: sum(r["passed"] for k, part in domains.items() if k != d for r in part) / max(sum(len(part) for k, part in domains.items() if k != d), 1) for d in domains}
    often = Counter(r["kind"] for r in good)
    return {
        "answers": len(rows), "categories": len(by), "categories_passing": sum(passed.values()),
        "clear": _mean([r["clear"] for r in rows]), "valid": _mean([r["valid"] for r in rows]), "nearest_kind_belongs": _mean([r["near"] for r in rows]),
        "valid_and_listed": _mean([r["valid"] and r["listed"] for r in rows]), "valid_by_the_member_check_only": _mean([r["valid"] and not r["listed"] for r in rows]),
        "valid_by_exposure": {k: round(len(part) / max(len(good), 1), 4) for k, part in _by(good, lambda r: exposure.level(r["kind"])).items()},
        "valid_answers_that_are_a_category": _mean([r["kind"] in general for r in good]),
        "effective_kinds_of_a_category": _mean([effective([r["kind"] for r in part if r["valid"]]) for part in by.values()]),
        "largest_share_in_a_category": _mean([max(Counter(r["kind"] for r in part).values()) / len(part) for part in by.values()]),
        "different_valid_kinds": len(often), "effective_valid_kinds": effective([r["kind"] for r in good]),
        "most_common": often.most_common(15), "share_of_the_15_most_common": round(sum(c for _, c in often.most_common(15)) / max(len(good), 1), 4),
        "by_margin": {str(m): {"valid": _mean([r["near"] and r["ratio"] <= m for r in rows]), "categories_passing": sum(passing(part, m) for part in by.values())} for m in MARGINS},
        "domains": {d: [sum(r["passed"] for r in part), len(part)] for d, part in domains.items()},
        "passing_share_without_one_domain": [round(min(without.values()), 4), round(max(without.values()), 4)] if len(without) > 1 else None,
        "agreement_with_the_chosen_code": _mean([r["agreement"] for r in rows if "agreement" in r]),
    }  # fmt: skip


def sensitivity(rows: Mapping[str, Sequence[Mapping]]) -> dict:
    """Do the kinds follow the prompt and the seed? Overlap is shared kinds divided by all kinds of two sets."""
    sets = {arm: {c: {r["kind"] for r in part} for c, part in _by(x, lambda r: r["category"]).items()} for arm, x in rows.items()}
    overlap = lambda a, b: len(a & b) / max(len(a | b), 1)  # noqa: E731
    own, out = sets["trained"], {}
    order = list(own)
    out["overlap of two categories"] = _mean([overlap(own[a], own[b]) for a, b in zip(order, order[1:] + order[:1])])
    if "other prompt" in sets:
        out["overlap with the same category and another prompt"] = _mean([overlap(own[c], sets["other prompt"][c]) for c in order])
    if "one seed" in sets:
        out["kinds with one seed"] = _mean([len(x) for x in sets["one seed"].values()])
    out["kinds with all seeds"] = _mean([len(x) for x in own.values()])
    per_seed = _by(rows["trained"], lambda r: r["seed"])
    out["different kinds of one seed over categories, divided by categories"] = _mean([len({r["kind"] for r in x}) / len(x) for x in per_seed.values()])
    return out


def exemplars(bank: Mapping, rows: Sequence[Mapping], count: int = 25) -> list[dict]:
    """For valid kinds that training never saw: the nearest kind that it did see."""
    first = {}
    for i, k in enumerate(bank["keys"]):
        first.setdefault(k, i)
    known = {k for k, u in zip(bank["keys"], bank["used"].tolist()) if u}
    seen = bank["used"].nonzero()[:, 0]
    out = []
    for kind, times in Counter(r["kind"] for r in rows if r["valid"] and r["kind"] not in known and r["kind"] in first).most_common(count):
        d = selection.gap(bank["codes"][first[kind]][None].float(), bank["codes"][seen].float())[0]
        out.append({"kind": kind, "answers": times, "nearest_trained": bank["keys"][int(seen[d.argmin()])], "distance": round(float(d.min()), 4)})
    return out


def report(folder: Path) -> dict:
    result = json.loads((folder / "result.json").read_text())
    entries = teacher.load(json.loads((folder / "entries.json").read_text()))
    found = json.loads((folder / "answers.json").read_text()) if (folder / "answers.json").exists() else []
    bank = torch.load(folder / "bank.pt", weights_only=True) if (folder / "bank.pt").exists() else None
    exposure, general = teacher.exposure(entries), {teacher.key(e.prompt) for e in entries}
    held = defaultdict(set)
    if bank is not None:
        for k, c in zip(bank["keys"], bank["category"].tolist()):
            held[c].add(k)
    parts = {k: [{**r, "same_category": r["nearest"] in held[r["category"]]} for r in rows] for k, rows in result.get("construction", {}).items()}
    out: dict = {k: result.get(k) for k in ("codes", "density", "bank", "code levels", "selection speed", "selection training")}
    out["construction"] = {k: construction(rows, exposure) for k, rows in parts.items()}
    choices = _by([r for r in found if r["space"] != "encoder words" and r["split"] != "dev"], lambda r: (r["space"], r["model"], r["split"], r["form"]))
    out["selection"], out["sensitivity"], out["exemplars"] = {}, {}, {}
    for (space, model, split, form), rows in choices.items():
        arms, name = _by(rows, lambda r: r["arm"]), f"{space} | {model} | {split} | wording {form}"
        out["selection"][name] = {arm: answers(part, entries, exposure, general) for arm, part in arms.items()}
        if len(arms) > 1:
            out["sensitivity"][name] = sensitivity(arms)
            if bank is not None:
                out["exemplars"][name] = exemplars(bank, arms["trained"])
    return out
