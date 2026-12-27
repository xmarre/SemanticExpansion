"""Does the frozen encoder's expectation rank valid kinds above related wrong ones? Stored states only, on the CPU.

``python -m semantic_expansion.slots.relation_test --base ... --widths ... --out score.json``
With ``--text-encoder`` and ``--tokenizer``: the same question to the encoder's own output, by the first token of each name.
Only the token table is read from the encoder, no layer runs.
Protocol: ``docs/experiments/krea2-relation-test.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, generate
from semantic_expansion.slots import choice, loop, relations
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


def own_output(state: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """How much more likely each token is after a category than after the average category, as a logarithm."""
    log = torch.cat([(x.float() @ table.T).log_softmax(-1) for x in state.split(64)])
    return log - (log.logsumexp(0) - math.log(len(log)))


def token_verdict(main: Sequence[float], ceiling: float, same: Sequence[float]) -> str:
    """``same``: valid and wrong kinds that both came from the flow or the copy, so no list favors the valid ones."""
    found = verdict(main, ceiling)
    return "partly" if found == "the expectation holds the relation" and same[1] <= 0.5 else found


@torch.no_grad()
def token_test(d: choice.Data, read: Mapping[tuple[int, str], str], sources: Mapping[tuple[int, str], set[str]], gain: torch.Tensor, first: Mapping[int, int]) -> dict:
    """``gain`` ``(categories, tokens)`` from :func:`own_output`, ``first``: the first token of every kind."""
    number, g = {k: i for i, k in enumerate(d.key)}, random.Random(0)
    given: dict[int, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    for (c, kind), letter in read.items():
        if sources[c, kind] & set(SOURCES):
            given[c][letter].add(number[kind])
            if letter == "V" and sources[c, kind] & {"flow, state", "flow, code", "copy"}:
                given[c]["V, same source"].add(number[kind])
    share = lambda c, good, bad: relations.above([float(gain[c, first[k]]) for k in good], [float(gain[c, first[k]]) for k in bad])["share"]  # noqa: E731
    out: dict = {}
    for name, letters in GROUPS.items():
        values: dict[str, list[float]] = defaultdict(list)
        for c, own in sorted(given.items()):
            good, bad = set(d.listed[c]) | own["V"], {k for x in letters for k in own[x]}
            # The first token decides, so a kind that shares it with a valid one says nothing.
            bad = {k for k in bad if first[k] not in {first[v] for v in good}}
            if good and bad:
                values["valid kinds"].append(share(c, good, bad))
                far = [k for x in g.sample([x for x in given if x != c], min(OTHERS, len(given) - 1)) for k in d.listed[x] if k not in good]
                values["valid against kinds of other categories"].append(share(c, good, far))
                if own["V, same source"]:
                    values["valid kinds of the same source"].append(share(c, own["V, same source"], bad))
        out[name] = {n: {"categories": len(v), "mean and interval": interval(v)} for n, v in values.items()}
    main, same = out["related, all"], out["related, all"].get("valid kinds of the same source", {"mean and interval": [0, 0, 0]})
    close = {s: interval([share(c, d.listed[c], bad) for c in d.of(s, 0) if (bad := [k for k in close_lists(d, c) if first[k] not in {first[v] for v in d.listed[c]}])]) for s in ("near", "far")}
    return {"read pairs": out, "all unseen categories, against the four nearest lists": close, "verdict": token_verdict(main["valid kinds"]["mean and interval"], main["valid against kinds of other categories"]["mean and interval"][0], same["mean and interval"])}


@torch.no_grad()
def paired(d: choice.Data, read: Mapping[tuple[int, str], str], sources: Mapping[tuple[int, str], set[str]], gain: torch.Tensor, first: Mapping[int, int]) -> dict:
    """The linear map and the encoder's own output on exactly the same categories and kinds: those that both can judge."""
    points, number = forecasts(d), {k: i for i, k in enumerate(d.key)}
    wrong: dict[int, set[int]] = defaultdict(set)
    valid: dict[int, set[int]] = defaultdict(set)
    for (c, kind), letter in read.items():
        if sources[c, kind] & set(SOURCES):
            (valid if letter == "V" else wrong if letter in GROUPS["related, all"] else defaultdict(set))[c].add(number[kind])

    def compare(rows: Sequence[tuple[int, set[int], set[int]]]) -> dict:
        values = defaultdict(list)
        for c, good, bad in rows:
            good, bad = codes_of(d, c, sorted(good)), codes_of(d, c, sorted(bad))
            bad = {k: v for k, v in bad.items() if first[k] not in {first[g] for g in good}}
            if good and bad:
                values["own output"].append(relations.above([float(gain[c, first[k]]) for k in good], [float(gain[c, first[k]]) for k in bad])["share"])
                for name in ("linear map", "nearest lists"):
                    values[name].append(above(points[name][c], good, bad))
        gap = [a - b for a, b in zip(values["own output"], values["linear map"])]
        return {"categories": len(gap)} | {n: interval(v) for n, v in values.items()} | {"own output - linear map": interval(gap)}

    return {"read pairs, related, all": compare([(c, set(d.listed[c]) | valid[c], own) for c, own in sorted(wrong.items())])} | {
        f"{s}, against the four nearest lists": compare([(c, set(d.listed[c]), set(close_lists(d, c))) for c in d.of(s, 0)]) for s in ("dev", "near", "far")
    }


def token_table(file: Path) -> torch.Tensor:
    from safetensors import safe_open

    from semantic_expansion.backends import krea2

    with safe_open(krea2.resolve_weight_files(file)[0], "pt") as f:
        names = [k for k in f.keys() if "embed_tokens." in k]
        return next(iter(krea2.expand_scaled_fp8({k: f.get_tensor(k) for k in names}, torch.float32).values()))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base", "widths", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("text-encoder", "tokenizer"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--paired", action="store_true", help="linear map and own output on the same kinds")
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
    if args.text_encoder:
        from transformers import AutoTokenizer

        tokenizer, spelled = AutoTokenizer.from_pretrained(args.tokenizer), {int(n): name for n, name in zip(bank.number.tolist(), s.names)}
        first = {n: tokenizer(f" {name}").input_ids[0] for n, name in spelled.items()}
        gain = own_output(s.place[:, 0, loop.DEPTHS.index("end")], token_table(args.text_encoder))
        found = paired(d, read, sources, gain, first) if args.paired else token_test(d, read, sources, gain, first)
    else:
        found = test(d, read, sources)
    out = {"code": generate.code_state(contract.ROOT), **found, "seconds": {"loading": round(loaded - began, 1), "all": round(time.monotonic() - began, 1)}}
    args.out.write_text(json.dumps(out, indent=1) + "\n", "utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
