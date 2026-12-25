"""Does the reader keep an exact kind, and do the flow pictures look like the nearest trained kinds?

Eight exact names pass through their code and the reader. Ten trained kinds that lie nearest to the flow codes after the
reader appear as exact states behind the same category prompts. All images share one image seed.

Order: ``prepare`` (states and their geometry, no GPU), ``run`` (images, with its own time limit), ``pack``, ``about``
(category and set of each blind image), ``score`` (answers of an independent blind rater).
Protocol: ``docs/experiments/krea2-reader-control.md``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, generate
from semantic_expansion.slots import choice, flow_images, loop, transfer

RUN_ID = "krea2-reader-control.turbo"
PLAN = contract.ROOT / "experiments" / "reader-control.json"


# States


@torch.no_grad()
def prepare(base: Path, folder: Path, flow: Path, plan: Mapping) -> tuple[dict[str, torch.Tensor], dict]:
    """Rows on the scale of the image model, the prompts under which exact states were read, and distances."""
    s, bank, relative, x = choice.stored(argparse.Namespace(base=base, widths=folder))
    d = choice.Data(s, bank, relative, x, torch.device("cpu"))
    saved = torch.load(flow / "codes.pt", weights_only=True, map_location="cpu")
    reader = choice.Reader(d.x.shape[1], d.states.shape[2], choice.load_plan().width)
    reader.load_state_dict(torch.load(flow / "arms.pt", weights_only=True, map_location="cpu")[flow_images.ARM]["reader"])
    reader.eval()
    natural = lambda v: (v * s.std + s.mean).float()  # noqa: E731
    states, known, about = {}, {}, {}
    for key, place in plan["categories"].items():
        c = int(key)
        if s.entries[c].prompt != place["prompt"] or s.entries[c].split != place["split"]:
            raise ValueError(f"category {c} is another one in the stored states")
        rows = [next(k for k in (d.category == c).nonzero()[:, 0].tolist() if name in (s.names[k], s.keys[k])) for name in place["exact"]]
        made, fixed = reader(d.x[rows]), torch.full((len(rows),), loop.ROWS)
        found = choice.identify(d, made, fixed)
        own = choice.own_distance(d, made, fixed, torch.tensor(rows))
        for i, row in enumerate(rows):
            states[f"{c}.reader-{i}"] = natural(made[i])
            about[f"{c}.reader-{i}"] = {"name": place["exact"][i], "tokens": int(d.counts[row]), "nearest after the reader": d.key[found["kind"][i]], "ratio": round(float(found["ratio"][i]), 4), "distance to its exact state": round(float(own[i]), 4)}
        cats, codes = saved[flow_images.ARM, place["split"], "own prompt"]
        drawn = choice.unit(codes[cats.tolist().index(c)][plan["codes"]].float())
        after = reader(drawn)
        for i, name in enumerate(place["neighbors"]):
            # The stored row that lies nearest to the rebuilt flow states. No row of the tested prompt counts.
            its = [k for k in range(len(s.keys)) if s.keys[k] == name and int(d.category[k]) != c]
            users = [k for k, n in enumerate(place["after the reader"]) if n == name]
            away = torch.stack([choice.own_distance(d, after[k][None].expand(len(its), -1, -1), torch.full((len(its),), loop.ROWS), torch.tensor(its)) for k in users]).mean(0)
            row = its[int(away.argmin())]
            states[f"{c}.near-{i}"] = natural(d.states[row, : int(d.counts[row])].float())
            known[f"{c}.near-{i}"] = [s.entries[int(d.category[row])].prompt, name]
            about[f"{c}.near-{i}"] = {"name": name, "read after": known[f"{c}.near-{i}"][0], "codes": users, "distance": round(float(away.min()), 4)}
    return states, {"states": about, "known": known}


def jobs_of(plan: Mapping, states: Mapping[str, torch.Tensor]) -> list[dict]:
    """One batch for each category. All images of a category share their noise."""
    return [{"prompt": a["prompt"], "seed": plan["seed"], "arms": {k: (states[k], None) for k in [f"{c}.reader-{i}" for i in range(2)] + [f"{c}.near-{i}" for i in range(len(a["neighbors"]))]}} for c, a in plan["categories"].items()]


def about(key: Mapping, plan: Mapping) -> dict[str, dict]:
    """What the preparation of the blind task may know: the category and the set of each image, not the name."""
    parts = {i: w["prompt_id"].partition(".") for i, w in sorted(key["images"].items())}
    return {i: {"category": c, "prompt": plan["categories"][c]["prompt"], "set": arm.split("-")[0]} for i, (c, _, arm) in parts.items()}


# Result


def assignment(chosen: Mapping[str, Sequence[Sequence[str]]], own: Mapping[str, Sequence[str]]) -> dict:
    """``chosen``: for each category and code, the picked neighbor of each picture. ``own``: the neighbor of each code.

    The neighbors change places between the codes of one category in all orders. A repeated neighbor stays repeated, and
    the pictures of one code stay together, so neither repeats nor shared image seeds count as independent evidence."""
    count = lambda c, order: sum(p == n for picks, n in zip(chosen[c], order) for p in picks)  # noqa: E731
    found = sum(count(c, own[c]) for c in chosen)
    total: Counter = Counter({0: 1})
    for c in chosen:
        part = Counter(count(c, order) for order in itertools.permutations(own[c]))
        joined: Counter = Counter()
        for (x, n), (y, m) in itertools.product(total.items(), part.items()):
            joined[x + y] += n * m
        total = joined
    n = sum(total.values())
    return {"right": found, "of": sum(len(p) for v in chosen.values() for p in v), "expected": round(sum(k * v for k, v in total.items()) / n, 3), "p, one-sided": round(sum(v for k, v in total.items() if k >= found) / n, 4)}


def join(blind: Mapping, names: Mapping, keys: Mapping[str, Mapping], plan: Mapping) -> dict:
    """Blind answers with the opaque names replaced. ``names``: the set ("new", "old") and the image of each opaque name."""
    where = {n: keys[part]["images"][i] for n, (part, i) in names.items()}
    split = lambda n: where[n]["prompt_id"].split(".")  # noqa: E731
    neighbor = lambda n: plan["categories"][split(n)[0]]["neighbors"][int(split(n)[1][-1])]  # noqa: E731
    flow: dict = {c: [[None, None] for _ in plan["codes"]] for c in plan["categories"]}
    for a in blind["assign"]:
        c, arm = split(a["image"])
        flow[c][int(arm[-1])][where[a["image"]]["seed"] - plan["seed"]] = neighbor(a["pick"])
    return {"flow": flow, "reader": {where[a["image"]]["prompt_id"]: {split(n)[1]: v for n, v in a["same"].items()} for a in blind["pairs"]}}


def score(answers: Mapping, plan: Mapping) -> dict:
    """``answers``: the blind answers after the opaque names are replaced.

    ``flow``: ``{category: [[pick, pick], ...]}`` with one list for each code. ``reader``: ``{"<category>.reader-<i>": {"exact-0": yes/partly/no, ...}}``."""
    out: dict = {"assignment": {}}
    for space in ("after the reader", "before the reader"):
        own = {c: plan["categories"][c][space] for c in answers["flow"]}
        # Before the reader some neighbors have no picture. Only codes whose neighbor was drawn can match there.
        out["assignment"][space] = {"all": assignment(answers["flow"], own)} | {c: assignment({c: v}, own) for c, v in answers["flow"].items()} | {"codes with a drawn neighbor": sum(n in plan["categories"][c]["neighbors"] for c, v in own.items() for n in v)}
    kept = {k: v[f"exact-{k[-1]}"] for k, v in answers["reader"].items()}
    usable = [k for k in kept if plan["shown"][k.replace("reader", "exact")]]
    n = sum(kept[k] == "yes" for k in usable)
    out["reader"] = {"same kind as its exact picture": kept, "usable": len(usable), "kept": n, "verdict": "the reader keeps exact kinds" if n >= 5 else "the reader changes the kind" if n <= 2 else "undecided"}
    out["verdict of the assignment"] = "supported" if out["assignment"]["after the reader"]["all"]["p, one-sided"] < 0.05 else "not shown"
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "run", "pack", "about", "score"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    for name in ("weights", "text-encoder", "tokenizer", "vae", "base", "widths", "flow", "states", "zip", "answers", "key", "geometry"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--minutes", type=float, default=4.5, help="limit for the whole process, loading included")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda path: json.loads(path.read_text("utf-8"))  # noqa: E731
    plan = load(args.plan)
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    needed = {"prepare": ("base", "widths", "flow", "states", "geometry"), "run": ("base", "states", "geometry", "weights", "text_encoder", "tokenizer", "vae"), "pack": ("zip",), "about": ("key",), "score": ("answers",)}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "prepare":
        states, shapes = prepare(args.base, args.widths, args.flow, plan)
        torch.save(states, args.states)
        args.geometry.write_text(json.dumps({"code": generate.code_state(contract.ROOT), **shapes}, indent=1, ensure_ascii=False) + "\n", "utf-8")
        print(args.geometry.read_text("utf-8"))
    elif args.command == "run":
        return flow_images.run(args, plan, RUN_ID, jobs_of, {k: tuple(v) for k, v in load(args.geometry)["known"].items()})
    elif args.command == "pack":
        print(transfer.pack(args.out / RUN_ID, args.zip))
    elif args.command == "about":
        print(json.dumps(about(load(args.key), plan), indent=1))
    else:
        folder = args.answers
        keys = {"new": load(folder / "key.json"), "old": load(contract.ROOT / "results" / "krea2-flow-images" / "key.json")}
        print(json.dumps(score(join(load(folder / "blind_answers.json"), load(folder / "blind_names.json"), keys, plan), plan), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
