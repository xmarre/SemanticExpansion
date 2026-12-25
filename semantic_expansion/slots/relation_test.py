"""Does the frozen encoder's expectation rank valid kinds above related wrong ones? Stored states only, on the CPU.

``python -m semantic_expansion.slots.relation_test --base ... --widths ... --out score.json``
Protocol: ``docs/experiments/krea2-relation-test.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, generate
from semantic_expansion.slots import choice, relations
from semantic_expansion.slots.selection import unit

# Pairs that the linear map itself proposed would favor or harm it, so only the other arms give wrong kinds.
SOURCES = ("flow, state", "flow, code", "copy", "listed")
GROUPS = {"sibling": "S", "contradiction": "X", "associated": relations.ASSOCIATED, "related, all": "SX" + relations.ASSOCIATED}
CONTRASTS = [(m, a) for m in (4, 16) for a in (0.25, 0.5, 1.0)]
OTHERS = 20


def codes_of(d: choice.Data, c: int, kinds: Sequence[int]) -> dict[int, torch.Tensor]:
    """Stored codes of each kind that were not read after the prompt of this category. Kinds without one are left out."""
    clean = d.category != c
    found = {k: d.x[(d.number == k) & clean] for k in kinds}
    return {k: v for k, v in found.items() if len(v)}


def above(point: torch.Tensor, good: Mapping[int, torch.Tensor], bad: Mapping[int, torch.Tensor]) -> float:
    """Share of pairs in which the valid kind lies closer. ``point`` may hold one vector for each valid kind."""
    value = lambda q, v: float((v @ q).max())  # noqa: E731
    each = point if point.dim() == 2 else point.expand(len(good), -1)
    wins = [(a > b) + 0.5 * (a == b) for q, v in zip(each, good.values()) for a in [value(q, v)] for w in bad.values() for b in [value(q, w)]]
    return statistics.mean(wins)


def near_lists(d: choice.Data, query: torch.Tensor, most: int, without: torch.Tensor | None = None) -> torch.Tensor:
    """The nearest training contexts of other categories. One context for each category."""
    near = unit(query) @ unit(d.context).T
    owner = d.category[torch.stack([r[0] for r in d.rows]).to(d.device)]
    if without is not None:
        near = near.masked_fill(without[:, None] == owner[None], -2)
    out = []
    for row in near.argsort(1, descending=True):
        seen: dict[int, int] = {}
        for i in row.tolist():
            seen.setdefault(int(owner[i]), i)
            if len(seen) == most:
                break
        out.append(torch.tensor(list(seen.values())))
    return torch.stack(out).to(d.device)


def forecasts(d: choice.Data) -> dict[str, torch.Tensor]:
    """One point in code space for every category and way of forecasting it."""
    middle = unit(torch.stack([d.x[r.to(d.device)].mean(0) for r in d.rows]))
    owner = d.category[torch.stack([r[0] for r in d.rows]).to(d.device)]
    out = {"linear map": choice.linear_map(d.context, middle, 0.01)(d.place), "nearest lists": unit(middle[near_lists(d, d.place, 4)].mean(1))}
    others = near_lists(d, d.context, max(m for m, _ in CONTRASTS), owner)
    for m, a in CONTRASTS:
        out[f"contrast {m} lists, {a}"] = choice.linear_map(d.context, unit(middle - a * unit(middle[others[:, :m]].mean(1))), 0.01)(d.place)
    return out


def close_lists(d: choice.Data, c: int) -> list[int]:
    """Kinds of the four nearest training categories that this category does not list. Not read: some may be valid."""
    rows = near_lists(d, d.place[c][None], 4)[0].tolist()
    return sorted({int(d.number[r]) for i in rows for r in d.rows[i].tolist()} - set(d.listed[c]))


def interval(values: Sequence[float], draws: int = 4000) -> list[float]:
    g = random.Random(0)
    means = sorted(statistics.fmean(g.choices(values, k=len(values))) for _ in range(draws))
    return [round(x, 3) for x in (statistics.fmean(values), means[draws // 40], means[-draws // 40])]


def verdict(main: Sequence[float], ceiling: float) -> str:
    """``main``: mean and 95% interval for all related wrong kinds."""
    if ceiling < 0.85:
        return "no test: the code space itself does not separate the kinds"
    if main[0] >= 0.75 and main[1] > 0.65:
        return "the expectation holds the relation"
    return "the expectation does not hold the relation" if main[0] <= 0.6 else "partly"


@torch.no_grad()
def test(d: choice.Data, read: Mapping[tuple[int, str], str], sources: Mapping[tuple[int, str], set[str]]) -> dict:
    points, number = forecasts(d), {k: i for i, k in enumerate(d.key)}
    listed = lambda c: codes_of(d, c, d.listed[c])  # noqa: E731
    dev = d.of("dev", 0)
    rate: Callable[[str, Sequence[int]], dict[int, float]] = lambda name, cats: {c: above(points[name][c], good, bad) for c in cats if (good := listed(c)) and (bad := codes_of(d, c, close_lists(d, c)))}  # noqa: E731
    by_dev = {n: round(statistics.fmean(rate(n, dev).values()), 4) for n in points}
    chosen = max((n for n in points if n.startswith("contrast")), key=by_dev.get)

    wrong: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for (c, kind), letter in read.items():
        if sources[c, kind] & set(SOURCES):
            wrong[c][letter].append(number[kind])
    cats, g = sorted(wrong), random.Random(0)
    each: dict = defaultdict(lambda: defaultdict(dict))
    for c in cats:
        good = codes_of(d, c, sorted(set(d.listed[c]) | set(wrong[c]["V"])))
        if len(good) < 2:
            continue
        # The mean of the other valid kinds: a perfect forecast of the region.
        means = torch.stack([v.mean(0) for v in good.values()])
        best = unit(torch.stack([torch.cat([means[:i], means[i + 1 :]]).mean(0) for i in range(len(means))]))
        others = g.sample([x for x in cats if x != c], min(OTHERS, len(cats) - 1))
        for group, letters in GROUPS.items():
            bad = codes_of(d, c, sorted({k for x in letters for k in wrong[c][x]}))
            if not bad:
                continue
            for name in ("linear map", "nearest lists", chosen):
                each[group][name][c] = above(points[name][c], good, bad)
            each[group]["mean of the other valid kinds"][c] = above(best, good, bad)
            each[group]["linear map, other categories"][c] = statistics.fmean(above(points["linear map"][x], good, bad) for x in others)
    out: dict = {"dev categories, listed kinds above unlisted kinds of the four nearest lists": by_dev, "chosen contrast": chosen, "read pairs": {}}
    for group, names in each.items():
        difference = lambda a, b, names=names: interval([v - names[b][c] for c, v in names[a].items()])  # noqa: E731
        out["read pairs"][group] = {"categories": len(names["linear map"])} | {n: interval(list(v.values())) for n, v in names.items()} | {f"{a} - {b}": difference(a, b) for a, b in (("linear map", "nearest lists"), (chosen, "linear map"), ("linear map", "linear map, other categories"))}
    out["all unseen categories, against the four nearest lists"] = {
        s: {n: interval(list(v.values())) for n, v in own.items()} | {f"{chosen} - linear map": interval([v - own["linear map"][c] for c, v in own[chosen].items()])}
        for s in ("near", "far")
        for own in [{n: rate(n, d.of(s, 0)) for n in ("linear map", "nearest lists", chosen)}]
    }
    main = out["read pairs"]["related, all"]
    out["verdict"] = verdict(main["linear map"], main["mean of the other valid kinds"][0])
    gain = main[f"{chosen} - linear map"]
    out["contrast"] = "transfers" if gain[1] > 0 else "harms" if gain[2] < 0 else "no clear gain"
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base", "widths", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    began = time.monotonic()
    s, bank, relative, x = choice.stored(args)
    d = choice.Data(s, bank, relative, x, torch.device("cpu"))
    entries, folder = relations.load(relations.ENTRIES), relations.FOLDER
    if any(e["prompt"] != own.prompt for e, own in zip(entries, s.entries, strict=True)):
        raise ValueError("the read categories and the stored ones differ")
    read = relations.join((folder / "blind.txt").read_text("utf-8").splitlines(), (folder / "letters.txt").read_text("utf-8").splitlines())
    sources = defaultdict(set)
    for r in relations.load(folder / "key.json"):
        sources[r["category"], r["kind"]].add(r["arm"])
    loaded = time.monotonic()
    out = {"code": generate.code_state(contract.ROOT), **test(d, read, sources), "seconds": {"loading": round(loaded - began, 1), "all": round(time.monotonic() - began, 1)}}
    args.out.write_text(json.dumps(out, indent=1) + "\n", "utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
