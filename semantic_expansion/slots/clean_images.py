"""Does the learned direction around the linear map's point give more valid kinds in images than a random one?

Four unseen categories. The generic prompt, the clean-code flow and a random residual of the same angle appear under the
same three image seeds. The point itself gives one image, and the exact codes of two listed names give two. Every code
passes the same reader.

Order: ``select`` (fixed rule), ``prepare`` (codes, states and their geometry, CPU), ``run`` (images, with its own time
limit), ``pack``, ``about`` (category of each blind image), ``score``.
Protocol: ``docs/experiments/krea2-clean-images.md``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, generate
from semantic_expansion.slots import choice, clean, flow_images, loop, neutral, rebuilt_wide, relations, residual, teacher, transfer

RUN_ID = "krea2-clean-images.turbo"
PLAN = contract.ROOT / "experiments" / "clean-images.json"
FLOW, RANDOM, POINT, EXACT, GENERIC = "flow", "random", "linear", "exact", "generic"
COMPARED = (GENERIC, FLOW, RANDOM)
CLEAR = 0.75


# Selection


def select(rows: Sequence[Mapping], domains: Mapping[str, Sequence[int]]) -> dict:
    """Two near and two far categories of four domains and two exact names in each. By hash, without a look at a selector."""
    order = lambda *item: hashlib.sha256(f"krea2-clean-images:{':'.join(map(str, item))}".encode()).hexdigest()  # noqa: E731
    where, own = {c: d for d, v in domains.items() for c in v}, defaultdict(list)
    for r in rebuilt_wide.unseen(rows):
        if r["category"] in where:
            own[r["category"]].append(r)
    taken, need = {}, {"near names": 2, "far names": 2}
    for c in sorted(own, key=lambda c: order("category", c)):
        part = own[c][0]["part"]
        if need[part] and where[c] not in taken:
            taken[where[c]], need[part] = c, need[part] - 1
    if any(need.values()):
        raise ValueError("the domains do not hold two near and two far categories")
    # A control needs a name that is clear in the earlier state measure of the closed-form rule. No selector takes part.
    names = lambda c: [r["name"] for r in own[c] if r["nearest"] == r["name"] and r["ratio"] <= CLEAR]  # noqa: E731
    return {str(c): {"domain": d, "split": own[c][0]["part"].split()[0], "prompt": own[c][0]["prompt"], "exact": sorted(names(c), key=lambda n, c=c: order("name", c, n))[:2]} for d, c in taken.items()}


# States


@torch.no_grad()
def prepare(args, plan: Mapping, hidden: set[int] | None = None, earlier: Sequence[Mapping] | None = None) -> tuple[dict[str, torch.Tensor], dict]:
    """Rows on the scale of the image model for every code. All codes pass one reader, which was trained on exact kinds only."""
    settings, cpu = choice.load_plan(), torch.device("cpu")
    s, bank, relative, x = choice.stored(args)
    d = choice.Data(s, bank, relative, x, cpu)
    hidden = residual.reserved(relations.load(relations.ENTRIES)) if hidden is None else hidden
    if hidden & {int(c) for c in plan["categories"]}:
        raise ValueError("a reserved category would be drawn")
    found = torch.load(args.references, weights_only=True, map_location=cpu)
    refs = neutral.References(d, found["kinds"], found["codes"].float())
    arms = clean.Arms(d, refs, settings, 1)
    model = arms.model(clean.STORED, torch.load(args.clean_flows, weights_only=True, map_location=cpu)["best"][clean.STORED])
    reader = choice.Reader(d.x.shape[1], d.states.shape[2], settings.width)
    reader.load_state_dict(torch.load(args.flow / "arms.pt", weights_only=True, map_location=cpu)[flow_images.ARM]["reader"])
    reader.eval()
    natural = lambda v: (v * s.std + s.mean).float()  # noqa: E731
    states, about, known, repeated = {}, {}, {}, []
    arms.ways = arms.ways_of[clean.STORED]
    for split in ("near", "far"):
        # The same order of categories and seeds as in the evaluation, so the random directions repeat as well.
        chosen = [c for c in d.of(split, settings.judged) if c not in hidden]
        at = torch.tensor(chosen)
        anchor = arms.place_anchor[at]
        flow = clean.to_code(clean.follow(clean.learned(model, d.place[at]), arms.noise(settings.seeds), len(at), settings.flow_parts), model, anchor)
        other = residual.random_ways(arms, flow, anchor)
        for key, place in plan["categories"].items():
            c = int(key)
            if place["split"] != split:
                continue
            if s.entries[c].prompt != place["prompt"] or s.entries[c].split != split or c not in chosen:
                raise ValueError(f"category {c} is another one in the stored states")
            i = chosen.index(c)
            rows = []
            for name in place["exact"]:
                fits = [k for k in (d.category == c).nonzero()[:, 0].tolist() if name in (s.names[k], s.keys[k])]
                if len(fits) != 1:
                    raise ValueError(f"{name!r} is not exactly one name of its category")
                rows += fits
            seeds = plan["codes"]
            codes = torch.cat([flow[i][seeds], other[i][seeds], anchor[i][None], d.x[rows]])
            names = [f"{c}.{FLOW}-{k}" for k in seeds] + [f"{c}.{RANDOM}-{k}" for k in seeds] + [f"{c}.{POINT}"] + [f"{c}.{EXACT}-{n}" for n in range(len(rows))]
            made = reader(codes)
            near = refs.answers(codes, torch.full((len(codes),), c))
            seen = choice.identify(d, made, torch.full((len(codes),), loop.ROWS))
            angle = residual.degrees((codes @ anchor[i]).clamp(-1, 1))
            for j, name in enumerate(names):
                states[name] = natural(made[j])
                about[name] = {"nearest kind": d.key[int(near["kind"][j])], "ratio": round(float(near["ratio"][j]), 4), "trained": bool(near["trained"][j]), "angle to the point": round(float(angle[j]), 2),
                               "nearest kind after the reader": d.key[int(seen["kind"][j])], "ratio after the reader": round(float(seen["ratio"][j]), 4)}  # fmt: skip
            for n, row in enumerate(rows):
                about[f"{c}.{EXACT}-{n}"]["name"] = place["exact"][n]
                # Not drawn. The encoder has to give these states again before the images.
                states[f"{c}.stored-{n}"], known[f"{c}.stored-{n}"] = natural(d.states[row, : int(d.counts[row])].float()), [place["prompt"], place["exact"][n]]
            for source, part in ((clean.STORED, FLOW), (f"{clean.RANDOM} as {clean.STORED}", RANDOM)):
                old = [r["kind"] for r in earlier or () if r["category"] == c and r["source"] == source]
                repeated += [about[f"{c}.{part}-{k}"]["nearest kind"] == old[k] for k in seeds if k < len(old)]
    trained = sorted({d.key[k] for k in d.known.nonzero()[:, 0].tolist()})
    return states, {"states": about, "known": known, "earlier answers repeated": [sum(repeated), len(repeated)], "trained kinds": trained}


# Images


def jobs_of(plan: Mapping, states: Mapping[str, torch.Tensor]) -> list[dict]:
    """A category is complete before the next one starts. The compared arms share the noise of each image seed."""
    out = []
    for c, about in plan["categories"].items():
        for k, seed in zip(plan["codes"], plan["evaluation"]["image_seeds"], strict=True):
            own = [f"{c}.{FLOW}-{k}", f"{c}.{RANDOM}-{k}"] + ([f"{c}.{POINT}", f"{c}.{EXACT}-0", f"{c}.{EXACT}-1"] if k == plan["codes"][0] else [])
            out.append({"prompt": about["prompt"], "seed": seed, "arms": {n: (states[n], None) for n in own}})
            out.append({"prompt": about["prompt"], "seed": seed, "arms": {f"{c}.{GENERIC}": None}})
    return out


# Result


def better(a: Mapping[str, Sequence], b: Mapping[str, Sequence]) -> bool:
    """More different valid kinds in at least three of four categories, and at most two valid images fewer."""
    wins = sum(len(set(a[c]) - {None}) > len(set(b[c]) - {None}) for c in a)
    count = lambda x: sum(k is not None for v in x.values() for k in v)  # noqa: E731
    return wins >= 3 and count(a) >= count(b) - 2


def conclude(exact: int, flow_generic: bool, random_generic: bool, flow_random: bool) -> str:
    if exact <= 3:
        return "check the conditioning path and the categories first"
    if flow_generic and flow_random:
        return "the learned direction adds valid kinds"
    if flow_generic and random_generic:
        return "both perturbations add valid kinds, prefer the simpler one"
    if random_generic:
        return "only the random perturbation adds valid kinds"
    if flow_generic:
        return "the flow adds valid kinds over the generic prompt, its direction is not shown to matter"
    if exact >= 5:
        return "only exact codes work, improve the identity before the image model"
    return "undecided"


def score(labels: Sequence[Mapping], key: Mapping, plan: Mapping, geometry: Mapping, levels: Sequence[str] = flow_images.SPECIFIC) -> dict:
    """``kind``: one valid specific kind of the category at an accepted level, or None."""
    rows, shapes, trained = [], geometry["states"], set(geometry["trained kinds"])
    for label in labels:
        where = key["images"][label["image_id"]]
        c, _, code = where["prompt_id"].partition(".")
        good = label["level"] in levels and label["valid"] and not label["hybrid"] and not label["invented"]
        rows.append({**label, "category": c, "arm": code.split("-")[0], "code": code, "seed": where["seed"], "kind": label["identity"] if good else None, "names": {s for n in (label["identity"], *label.get("also", ())) if n for s in spellings(n)}})
    part = lambda arm, c=None: sorted((r for r in rows if r["arm"] == arm and c in (None, r["category"])), key=lambda r: (r["category"], r["seed"], r["code"]))  # noqa: E731
    kinds = {a: {c: [r["kind"] for r in part(a, c)] for c in plan["categories"]} for a in (*COMPARED, POINT, EXACT)}
    distinct = lambda x: len(set(x) - {None})  # noqa: E731
    out: dict = {"arms": {}, "categories": {}, "codes": {}}
    for a in (*COMPARED, POINT, EXACT):
        own = part(a)
        new = {c: sorted(set(kinds[a][c]) - {None} - set(kinds[GENERIC][c])) for c in plan["categories"]}
        out["arms"][a] = {
            "images": len(own), "category right": sum(r["in_category"] == "yes" for r in own), "one valid kind": sum(r["kind"] is not None for r in own),
            "different valid kinds, mean of categories": round(statistics.fmean(distinct(v) for v in kinds[a].values()), 3), "valid kinds that no generic image shows": {c: v for c, v in new.items() if v},
            "valid kinds outside the training inventory": sum(r["kind"] is not None and not r["names"] & trained for r in own), "valid kinds outside the list": sum(r["kind"] is not None and not r["listed"] for r in own),
            "related but wrong": sum(r["related_wrong"] for r in own), "violated constraint": sum(r["violation"] for r in own), "hybrid": sum(r["hybrid"] for r in own), "invented": sum(r["invented"] for r in own),
            "morphology": dict(Counter(r["morphology"] for r in own)), "quality": dict(Counter(r["quality"] for r in own)), "scene beside the generic image": dict(Counter(r["scene"] for r in own if r.get("scene"))),
        }  # fmt: skip
    for c in plan["categories"]:
        out["categories"][c] = {a: [[r["code"], r["seed"], r["identity"], r["level"], r["kind"] is not None] for r in part(a, c)] for a in (*COMPARED, POINT, EXACT)} | {"different valid kinds": {a: distinct(kinds[a][c]) for a in COMPARED}}
    for r in rows:
        if r["arm"] != GENERIC:
            shape = shapes[f"{r['category']}.{r['code']}"]
            same = shape["nearest kind"] in r["names"]
            out["codes"][f"{r['category']}.{r['code']}"] = {"nearest kind": shape["nearest kind"], "ratio": shape["ratio"], "picture": r["identity"], "counted": r["kind"] is not None, "same kind": same}
    right = [r for r in part(EXACT) if r["kind"] is not None and r["names"] & spellings(shapes[f"{r['category']}.{r['code']}"]["name"])]
    out["exact kinds shown"] = [len(right), len(part(EXACT))]
    pairs = {f"{a} - {b}": (a, b) for a, b in ((FLOW, GENERIC), (RANDOM, GENERIC), (FLOW, RANDOM))}
    out["comparisons"] = {n: {"difference of different valid kinds": [distinct(kinds[a][c]) - distinct(kinds[b][c]) for c in plan["categories"]], "difference of valid images": sum(k is not None for v in kinds[a].values() for k in v) - sum(k is not None for v in kinds[b].values() for k in v), "better": better(kinds[a], kinds[b])} for n, (a, b) in pairs.items()}
    usual = {c: Counter(k for k in v if k).most_common(1) for c, v in kinds[GENERIC].items()}
    out["the point"] = {c: {"kind": v[0], "new against the generic prompt": v[0] is not None and v[0] not in kinds[GENERIC][c], "usual generic kind": usual[c][0][0] if usual[c] else None} for c, v in kinds[POINT].items()}
    out["the point works well"] = sum(v["kind"] is not None for v in out["the point"].values()) >= 3
    out["verdict"] = conclude(len(right), better(kinds[FLOW], kinds[GENERIC]), better(kinds[RANDOM], kinds[GENERIC]), better(kinds[FLOW], kinds[RANDOM]))
    return out


def spellings(name: str) -> set[str]:
    """The spellings under which a stored kind can appear."""
    return {name, teacher.key(name)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("select", "prepare", "run", "pack", "about", "score"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    for name in ("weights", "text-encoder", "tokenizer", "vae", "base", "widths", "flow", "clean-flows", "references", "states", "zip", "labels", "key", "geometry"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--minutes", type=float, default=7.5, help="limit for the whole process, loading included")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda path: json.loads(path.read_text("utf-8"))  # noqa: E731
    plan = load(args.plan)
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    needed = {"select": (), "prepare": ("base", "widths", "flow", "clean_flows", "references", "states", "geometry"), "run": ("base", "states", "geometry", "weights", "text_encoder", "tokenizer", "vae"), "pack": ("zip",), "about": ("key",), "score": ("labels", "key", "geometry")}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "select":
        with gzip.open(rebuilt_wide.MEASURED, "rt") as file:
            print(json.dumps(select(json.load(file), plan["domains"]), indent=1))
    elif args.command == "prepare":
        states, shapes = prepare(args, plan, earlier=load(clean.FOLDER / "answers.json"))
        torch.save(states, args.states)
        args.geometry.write_text(json.dumps({"code": generate.code_state(contract.ROOT), **shapes}, indent=1, ensure_ascii=False) + "\n", "utf-8")
        print("earlier answers repeated:", shapes["earlier answers repeated"])
    elif args.command == "run":
        return flow_images.run(args, plan, RUN_ID, jobs_of, {k: tuple(v) for k, v in load(args.geometry)["known"].items()})
    elif args.command == "pack":
        print(transfer.pack(args.out / RUN_ID, args.zip))
    elif args.command == "about":
        print(json.dumps(flow_images.about(load(args.key), plan), indent=1))
    else:
        labels = [json.loads(line) for line in args.labels.read_text("utf-8").splitlines() if line]
        print(json.dumps({n: score(labels, load(args.key), plan, load(args.geometry), v) for n, v in (("confirmed or probable", flow_images.SPECIFIC), ("confirmed", ("confirmed",)))}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
