"""Supporting measurements for the first training of learned feedback. They run on the CPU and change no verdict.

``text``   counts what the training text offers, and what the checkpoint selection and the test categories cover.
``draws``  lets every saved selector choose in code space for *all* categories, from stored states.
``ceiling`` predicts the states of names from their codes in closed form, as a reference for the constructor.
``read``   splits the saved answers: listed kinds alone against the member check, exposure, head words, domains, sources.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract
from semantic_expansion.slots import controls, density, learned_feedback, loop, selection, teacher, train

RESULTS = contract.ROOT / "results" / "krea2-replacement-text"
BINS = ((0, "0"), (1, "1"), (2, "2"), (4, "3 or 4"), (10**9, "5 or more"))
SHARE, KINDS = 0.5, 4


def bin_of(count: int) -> str:
    return next(name for most, name in BINS if count <= most)


def _by(rows: Sequence, key: Callable) -> dict:
    out = defaultdict(list)
    for r in rows:
        out[key(r)].append(r)
    return dict(sorted(out.items(), key=lambda x: str(x[0])))


def _mean(rows: Collection[float]) -> float | None:
    return round(sum(rows) / len(rows), 4) if rows else None


# What the text offers


def combined(e: teacher.Entry) -> set[str]:
    """Requests that only join two others with "or". They repeat a restriction and add no new one."""
    built = _built().get(e.prompt, {})
    sets = {t: frozenset(map(teacher.key, names)) for t, names in built.items()}
    single = {t: s for t, s in sets.items() if " or " not in t}
    unions = {a | b for x, a in single.items() for y, b in single.items() if x != y}
    return {t for t, s in sets.items() if " or " in t and s in unions}


def _built(store: dict = {}) -> dict:  # noqa: B006
    if not store:
        for row in json.loads((contract.ROOT / "training" / "replacement" / "built" / "inventories.json").read_text("utf-8")):
            store[row["category"]] = {r["request"]: r["answers"] for r in row["requests"]}
    return store


def contexts(entries: Sequence[teacher.Entry]) -> dict[str, dict[str, int]]:
    """For each trained kind: the categories that list it, its narrower requests, and those that are a restriction of their own."""
    known = teacher.trained(entries)
    out = {k: {"categories": 0, "requests": 0, "own restrictions": 0} for k in sorted(known)}
    for e in entries:
        if e.split == "train":
            use = lambda names: {teacher.key(n) for n in names if n not in e.withheld} & known  # noqa: B023, E731
            joined = combined(e)
            for k in use(e.names):
                out[k]["categories"] += 1
            for text, names in e.requests:
                for k in use(names):
                    out[k]["requests"] += 1
                    out[k]["own restrictions"] += text not in joined
    return out


def head(prompt: str) -> str:
    return (teacher.key(prompt) or prompt).split()[-1]


def kinds_of(e: teacher.Entry) -> set[str]:
    return {teacher.key(n) for n in e.names}


def judged(entries: Sequence[teacher.Entry], split: str, count: int = 48) -> list[int]:
    return sorted((i for i, e in enumerate(entries) if e.split == split), key=lambda i: teacher.share("judged/" + entries[i].prompt))[:count]


def text(entries: Sequence[teacher.Entry]) -> dict:
    known, per = teacher.trained(entries), contexts(entries)
    heads, domains = ({f(e) for e in entries if e.split == "train"} for f in (lambda e: head(e.prompt), lambda e: e.domain))
    spread = lambda key: {name: sum(bin_of(v[key]) == name for v in per.values()) for _, name in BINS}  # noqa: E731
    dev = {e.prompt: len(kinds_of(e) & known) for e in entries if e.split == "dev"}
    out = {
        "trained kinds": len(known),
        "narrower requests": sum(len(e.requests) for e in entries if e.split == "train"),
        "requests that join two others": sum(len(combined(e) & {t for t, _ in e.requests}) for e in entries if e.split == "train"),
        "relations of a kind and a narrower request": sum(v["requests"] for v in per.values()),
        "kinds by narrower requests": spread("requests"),
        "kinds by requests that restrict on their own": spread("own restrictions"),
        "kinds by categories": spread("categories"),
        "checkpoint selection": {"dev categories": len(dev), "with a trained kind": sum(n > 0 for n in dev.values()), "with at least 4 trained kinds": sum(n >= 4 for n in dev.values()), "relations": sum(dev.values()), "without a part": sorted(p for p, n in dev.items() if not n)},
        "test categories": {},
    }  # fmt: skip
    for split in ("near", "far"):
        part = [entries[i] for i in judged(entries, split)]
        out["test categories"][split] = {
            "categories": len(part), "last word of a training category": sum(head(e.prompt) in heads for e in part), "with at least 4 trained kinds": sum(len(kinds_of(e) & known) >= 4 for e in part),
            "domain of the training": sum(e.domain in domains for e in part), "domains": dict(Counter(e.domain for e in part).most_common()),
        }  # fmt: skip
    return out


# Choices in all categories


def draws(folder: Path, seeds: int = 32, temperature: float | None = None, part: int = 256) -> list[dict]:
    """The choice of every saved selector in code space, for every category. No member check, so only listed kinds count."""
    s = learned_feedback.load_states(folder / "states.pt")
    bank, result = torch.load(folder / "bank.pt", weights_only=True, map_location="cpu"), json.loads((folder / "result.json").read_text())
    relative = loop.Relative(**torch.load(folder / "relative.pt", weights_only=True, map_location="cpu"))
    heat = temperature or result["temperature in codes"]["chosen"]
    numbers = {k: i for i, k in enumerate(dict.fromkeys(bank["keys"]))}
    table, number = bank["codes"].float(), torch.tensor([numbers[k] for k in bank["keys"]])
    listed, out = [kinds_of(e) for e in s.entries], []
    context = relative(s.place[:, 0])
    for name, weights in torch.load(folder / "selectors.pt", weights_only=True, map_location="cpu").items():
        model = rebuild(weights)
        for k in range(0, len(context), part):
            x = context[k : k + part]
            codes = learned_feedback.draw(model, x, train.FIRST_EVALUATION_SEED, seeds, False, heat).flatten(0, 1)
            found = density.nearest(codes, table, number)
            for i, (kind, d, o) in enumerate(zip(found["kind"].tolist(), found["distance"].tolist(), found["other"].tolist())):
                c, key = k + i // seeds, bank["keys"][kind]
                out.append({"space": "codes", "model": name, "split": s.entries[c].split, "category": c, "seed": i % seeds, "kind": key, "ratio": round(d / o, 4), "clear": d <= result["bank"]["code_margin"] * o, "listed": key in listed[c]})
    return out


def rebuild(weights: Mapping[str, torch.Tensor]) -> selection.DiscreteSelector:
    """A selector for reading, with its sizes taken from the saved weights."""
    table = next(v for k, v in weights.items() if k.startswith("codebook") and v.ndim == 3)
    first = weights["read.0.weight"]
    book = selection.Codebook(table.shape[2], table.shape[0], table.shape[1])
    model = selection.DiscreteSelector(first.shape[1], book, first.shape[0], 0.0, weights["centre"])
    model.load_state_dict(weights)
    return model.eval()


# What does the code hold?


def ceiling(folder: Path, sizes: Sequence[int] = (128, 512), ridges: Sequence[float] = (1e-3, 1e-2, 1e-1), most: int = 288) -> dict:
    """Predict the states of a name from its code in closed form, without rows and without the encoder.

    The same trained names, test names and measures as the constructor. If this prediction is as unclear as the
    constructor, the code or the number of names is the limit. If it is much clearer, the constructor or the way through
    the encoder is. ``all`` uses the complete pooled states in place of a code. Withheld names choose kernel and ridge.
    """
    s = learned_feedback.load_states(folder / "states.pt")
    pooled = loop.Codes.pool(s.states.float(), s.counts)
    base = loop.Codes.fit(pooled[s.used], s.category[s.used])
    bank = learned_feedback.Bank(s, base, torch.device("cpu"))
    bank.margin = json.loads((folder / "result.json").read_text())["bank"]["margin"]
    known, g = {k for k, u in zip(s.keys, s.used.tolist()) if u}, torch.Generator().manual_seed(7)
    order = torch.randperm(len(s.keys), generator=g).tolist()
    take = lambda split, new: [i for i in order if s.entries[int(s.category[i])].split == split and (s.keys[i] not in known) == new][:most]  # noqa: E731
    parts = {"withheld names": take("train", True), "seen names": take("train", False), "near names": take("near", True), "far names": take("far", True)}
    codes = {"all": selection.unit(pooled - pooled[s.used].mean(0))}
    for size in sizes:
        fit = loop.Codes.fit(pooled[s.used], s.category[s.used], size * 3 // 8, size - size * 3 // 8)
        codes[str(size)] = fit(pooled)
    kernels = {"linear": lambda a, b: a @ b.T + 1, "gaussian": lambda a, b: (2 * (a @ b.T) - 2).exp()}
    out: dict = {}
    for size, x in codes.items():
        tried = {}
        for kernel, ridge in ((k, v) for k in kernels for v in ridges):
            tried[kernel, ridge] = _predicted(s, bank, x, kernels[kernel], ridge, {"withheld names": parts["withheld names"]})["withheld names"]
        kernel, ridge = min(tried, key=lambda k: tried[k]["ratio"][1])
        out[size] = {"kernel": kernel, "ridge": ridge, **_predicted(s, bank, x, kernels[kernel], ridge, parts)}
    return out


def _predicted(s: learned_feedback.States, bank: learned_feedback.Bank, x: torch.Tensor, kernel: Callable, ridge: float, parts: Mapping[str, Sequence[int]]) -> dict:
    """Names of each number of tokens are predicted from trained names of the same number."""
    found: dict = {name: [] for name in parts}
    for n in s.counts.unique().tolist():
        own = (s.used & (s.counts == n)).nonzero()[:, 0]
        if len(own) < 8:
            continue
        target = s.states[own, :n].float().flatten(1)
        k = kernel(x[own], x[own])
        weight = torch.linalg.solve(k + ridge * k.diagonal().mean() * torch.eye(len(own)), target - target.mean(0))
        for name, rows in parts.items():
            if mine := [i for i in rows if s.counts[i] == n]:
                made = (kernel(x[mine], x[own]) @ weight + target.mean(0)).unflatten(1, (n, -1))
                got = bank.read(made)
                right = bank.number[got["kind"]] == bank.number[mine]
                found[name] += zip(right.tolist(), (got["distance"] / got["other"]).tolist(), got["distance"].tolist())
    out = {}
    for name, rows in found.items():
        if rows:
            ratio, distance = (torch.tensor([r[i] for r in rows]).quantile(torch.tensor([0.1, 0.5, 0.9])).tolist() for i in (1, 2))
            out[name] = {"names": len(rows), "nearest is right": _mean([r[0] for r in rows]), "right and ratio at most 0.5": _mean([r[0] and r[1] <= 0.5 for r in rows]), "clear and right": _mean([r[0] and r[1] <= bank.margin for r in rows]),
                         "ratio": [round(v, 4) for v in ratio], "distance": [round(v, 4) for v in distance]}  # fmt: skip
    return out


# Saved answers


def passes(rows: Sequence[Mapping], good: Callable[[Mapping], bool]) -> bool:
    found = [r["kind"] for r in rows if good(r)]
    return len(found) / len(rows) >= SHARE and len(set(found)) >= KINDS


STRICT, WIDE = (lambda r: r["clear"] and r["listed"]), (lambda r: r["valid"])


def strata(rows: Sequence[Mapping], good: Callable[[Mapping], bool], group: Callable[[int], str]) -> dict:
    """Passing categories and right answers of each group of categories."""
    out = {}
    for name, part in _by(rows, lambda r: group(r["category"])).items():
        cats = _by(part, lambda r: r["category"])
        passed = sum(passes(x, good) for x in cats.values())
        out[name] = {"categories": len(cats), "passing": passed, "interval": controls.interval(passed, len(cats)), "right answers": _mean([good(r) for r in part])}
    return out


def reach(rows: Sequence[Mapping], entries: Sequence[teacher.Entry], label: Callable[[str], str], good: Callable[[Mapping], bool] = STRICT) -> dict:
    """Which share of the listed kinds of each group does at least one seed give? The answers of each group beside it.

    A selector that knows nothing of the difference gives both groups the same reach.
    """
    listed, hit, answers = Counter(), Counter(), Counter()
    for c, part in _by(rows, lambda r: r["category"]).items():
        found = Counter(r["kind"] for r in part if good(r))
        for k in kinds_of(entries[c]):
            listed[label(k)] += 1
            hit[label(k)] += k in found
            answers[label(k)] += found[k]
    return {k: {"listed": n, "reached": hit[k], "share": round(hit[k] / n, 4), "answers for each listed kind": round(answers[k] / n, 4)} for k, n in sorted(listed.items())}


def groups_of(entries: Sequence[teacher.Entry]) -> dict[str, Callable[[int], str]]:
    known, training = teacher.trained(entries), [e for e in entries if e.split == "train"]
    heads, domains = {head(e.prompt) for e in training}, {e.domain for e in training}
    return {
        "last word of the category": lambda c: "also in training" if head(entries[c].prompt) in heads else "new",
        "domain": lambda c: "in training" if entries[c].domain in domains else "new",
        "trained kinds in the list": lambda c: "at least 4" if len(kinds_of(entries[c]) & known) >= 4 else "1 to 3" if kinds_of(entries[c]) & known else "none",
    }


def compare(rows: Sequence[Mapping], entries: Sequence[teacher.Entry]) -> dict:
    """The strict reading counts listed kinds alone. The wide one is the fixed rule and adds the member check."""
    by = _by(rows, lambda r: r["category"])
    strict, wide = ({c for c, part in by.items() if passes(part, good)} for good in (STRICT, WIDE))
    anywhere = {k for e in entries for k in kinds_of(e)}
    extra = [r for r in rows if r["valid"] and not r["listed"]]
    return {
        "categories": len(by), "passing with listed kinds alone": len(strict), "passing with the member check": len(wide), "intervals": [controls.interval(len(x), len(by)) for x in (strict, wide)],
        "right answers with listed kinds alone": _mean([STRICT(r) for r in rows]), "right answers with the member check": _mean([WIDE(r) for r in rows]),
        # The nearest kind always comes from the bank, so a kind that no list holds cannot appear here.
        "answers outside the list of the category": sum(r["clear"] and not r["listed"] for r in rows), "of these accepted": len(extra), "accepted kinds that no list holds": sum(r["kind"] not in anywhere for r in extra),
        "decided by the member check": {entries[c].prompt: Counter(r["kind"] for r in by[c] if r["valid"] and not r["listed"]).most_common() for c in sorted(wide - strict)},
    }  # fmt: skip


def disputed(rows: Sequence[Mapping], entries: Sequence[teacher.Entry]) -> list[dict]:
    """Every clear kind outside the list of its category, without the arm. ``changes`` marks pairs that decide a category."""
    where = defaultdict(list)
    for e in entries:
        for k in kinds_of(e):
            where[k].append(e.prompt)
    count = Counter((r["category"], r["kind"], r["near"]) for r in rows if r["clear"] and not r["listed"])
    decides = set()
    for part in _by(rows, lambda r: (r["space"], r["model"], r["arm"], r["form"], r["category"])).values():
        if passes(part, WIDE) and not passes(part, STRICT):
            decides |= {(r["category"], r["kind"]) for r in part if r["valid"] and not r["listed"]}
        # A refused kind matters where the category would pass with it.
        elif not passes(part, WIDE) and passes(part, lambda r: r["clear"]):
            decides |= {(r["category"], r["kind"]) for r in part if r["clear"] and not r["valid"]}
    out = [{"category": entries[c].prompt, "split": entries[c].split, "kind": k, "accepted": bool(ok), "answers": n, "decides a category": (c, k) in decides, "listed under": sorted(where[k])} for (c, k, ok), n in count.items()]
    return sorted(out, key=lambda r: (not r["decides a category"], -r["answers"], r["category"], r["kind"]))


def with_margin(rows: Sequence[Mapping], margin: float | None) -> list[dict]:
    """The same answers with another limit of a clear kind. At 1.0 every answer counts as its nearest kind, also a blend."""
    if margin is None:
        return list(rows)
    out = []
    for r in rows:
        clear = r["ratio"] <= margin
        out.append({**r, "clear": clear} | ({"valid": clear and r["near"]} if "near" in r else {}))
    return out


def read(folder: Path, margin: float | None = None) -> dict:
    entries = teacher.load(json.loads((folder / "entries.json").read_text()))
    result, found = json.loads((folder / "result.json").read_text()), json.loads((folder / "answers.json").read_text())
    exposure, per, groups = teacher.exposure(entries), contexts(entries), groups_of(entries)
    source = json.loads((RESULTS / "identity-sources.json").read_text("utf-8"))["names"]
    labels = {"exposure": exposure.level, "source": lambda k: source.get(k, "not scored")}
    # Several temperatures were tried on dev. Only the chosen one is read here.
    heat = {"codes": result.get("temperature in codes", {}).get("chosen", 1.0), "states": result.get("temperature", {}).get("chosen", 1.0)}
    rows = with_margin([r for r in found if r["space"] in heat and r["temperature"] == heat[r["space"]]], margin)
    out: dict = {"text": text(entries), "strict and wide": {}, "groups of categories": {}, "answers by group of kinds": {}, "reach": {}}
    for (space, model, split, arm, form), part in _by(rows, lambda r: (r["space"], r["model"], r["split"], r["arm"], r["form"])).items():
        name = f"{space} | {model} | {split} | {arm} | wording {form}"
        out["strict and wide"][name] = compare(part, entries)
        if form == 0 and arm in ("trained", "other prompt"):
            out["groups of categories"][name] = {g: {"strict": strata(part, STRICT, f), "wide": strata(part, WIDE, f)} for g, f in groups.items()}
            if split in ("far", "dev"):
                out["groups of categories"][name]["single domain"] = {"wide": strata(part, WIDE, lambda c: entries[c].domain)}
            out["answers by group of kinds"][name] = {g: {k: {"answers": len(x), "share of the right answers": round(len(x) / max(sum(r["valid"] for r in part), 1), 4), "listed": _mean([r["listed"] for r in x])} for k, x in _by([r for r in part if r["valid"]], lambda r: f(r["kind"])).items()} for g, f in labels.items()}
            out["reach"][name] = {g: reach(part, entries, f) for g, f in labels.items()}
            if split == "train":
                hidden = {k for k in source if k not in per}
                out["reach"][name]["narrower requests"] = reach(part, entries, lambda k: bin_of(per[k]["requests"]) if k in per else "withheld" if k in hidden else "other")
    out["construction by source"] = {k: {g: {"names": len(x), "right": _mean([r["right"] for r in x])} for g, x in _by([r for r in names if r["arm"] == "trained"], lambda r: labels["source"](r["name"])).items()} for k, names in result.get("construction", {}).items()}
    out["construction by exposure"] = {k: {g: {"names": len(x), "right": _mean([r["right"] for r in x])} for g, x in _by([r for r in names if r["arm"] == "trained"], lambda r: exposure.level(r["name"])).items()} for k, names in result.get("construction", {}).items()}
    if (folder / "all-draws.json").exists():
        every = {}
        for (model, split), part in _by(with_margin(json.loads((folder / "all-draws.json").read_text()), margin), lambda r: (r["model"], r["split"])).items():
            every[f"{model} | {split}"] = {
                "right answers": _mean([STRICT(r) for r in part]), "groups": {g: strata(part, STRICT, f) for g, f in groups.items()},
                "reach": {**{g: reach(part, entries, f) for g, f in labels.items()}, **({"narrower requests": reach(part, entries, lambda k: bin_of(per[k]["requests"]) if k in per else "withheld")} if split == "train" else {})},
            }  # fmt: skip
        out["all categories, codes, listed kinds alone"] = every
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("text", "draws", "read", "ceiling"))
    parser.add_argument("--out", type=Path, required=True, help="folder of the run")
    parser.add_argument("--margin", type=float, help="another limit of a clear kind, 1.0 for the nearest kind. It never replaces the fixed one")
    args = parser.parse_args(argv)
    write = lambda name, value: (args.out / name).write_text(json.dumps(value, indent=1, ensure_ascii=False), "utf-8")  # noqa: E731
    if args.command == "text":
        write("text.json", text(teacher.load(json.loads((args.out / "entries.json").read_text()))))
    elif args.command == "draws":
        (args.out / "all-draws.json").write_text(json.dumps(draws(args.out)))
    elif args.command == "ceiling":
        write("ceiling.json", ceiling(args.out))
    else:
        end = "" if args.margin is None else f"-margin-{args.margin}"
        write(f"diagnosis{end}.json", read(args.out, args.margin))
        entries = teacher.load(json.loads((args.out / "entries.json").read_text()))
        rows = with_margin([r for r in json.loads((args.out / "answers.json").read_text()) if r["space"] != "encoder words" and r["split"] in ("near", "far")], args.margin)
        write(f"disputed{end}.json", disputed(rows, entries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
