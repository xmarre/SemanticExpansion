"""What does Krea 2 Turbo draw from the saved codes of the flow selector?

Four unseen categories. Three semantic codes each under two image seeds, the generic prompt under five image seeds, the
code of the linear map under both matched seeds, and the exact states of two listed names.

Order: ``select`` (fixed rule, no GPU), ``prepare`` (states and their geometry, no GPU), ``run`` (images, with its own
time limit), ``pack``, ``about`` (category of each blind image), ``score``.
Protocol: ``docs/experiments/krea2-flow-images.md``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, generate, records
from semantic_expansion.slots import choice, learned_feedback, loop, rebuilt_wide, train, transfer

RUN_ID = "krea2-flow-images.turbo"
PLAN = contract.ROOT / "experiments" / "flow-images.json"
ARM = "B flow"
SPECIFIC = ("confirmed", "probable")


# Selection


def select(rows: Sequence[Mapping], domains: Mapping[str, Sequence[int]], used: Sequence[int]) -> dict:
    """Two near and two far categories of four domains, and two listed names in each. By hash, without a look at any code."""
    order = lambda *item: hashlib.sha256(f"krea2-flow-images:{':'.join(map(str, item))}".encode()).hexdigest()  # noqa: E731
    where, own = {c: d for d, v in domains.items() for c in v if c not in used}, defaultdict(list)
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
    return {str(c): {"domain": d, "split": own[c][0]["part"].split()[0], "prompt": own[c][0]["prompt"], "exact": sorted((r["name"] for r in own[c]), key=lambda n, c=c: order("name", c, n))[:2]} for d, c in taken.items()}


# States


@torch.no_grad()
def prepare(base: Path, folder: Path, flow: Path, plan: Mapping) -> tuple[dict[str, torch.Tensor], dict]:
    """Rows on the scale of the image model for every arm, and what the state measures say about them."""
    s, bank, relative, x = choice.stored(argparse.Namespace(base=base, widths=folder))
    d = choice.Data(s, bank, relative, x, torch.device("cpu"))
    saved = torch.load(flow / "codes.pt", weights_only=True, map_location="cpu")
    weights = torch.load(flow / "arms.pt", weights_only=True, map_location="cpu")[ARM]["reader"]
    reader = choice.Reader(d.x.shape[1], d.states.shape[2], choice.load_plan().width)
    reader.load_state_dict(weights)
    reader.eval()
    natural = lambda v: (v * s.std + s.mean).float()  # noqa: E731
    linear, states, about = choice.unit(choice.mapped(d)[1]), {}, {}
    for key, place in plan["categories"].items():
        c = int(key)
        if s.entries[c].prompt != place["prompt"] or s.entries[c].split != place["split"]:
            raise ValueError(f"category {c} is another one in the stored states")
        cats, codes = saved[ARM, place["split"], "own prompt"]
        given = torch.cat([choice.unit(codes[cats.tolist().index(c)][plan["codes"]].float()), linear[c][None]])
        names = [f"{c}.flow-{k}" for k in plan["codes"]] + [f"{c}.linear"]
        made, fixed = reader(given), torch.full((len(given),), loop.ROWS)
        rows = choice.answers(d, ARM, "trained reader", "own prompt", place["split"], [c], made, fixed, len(given), given)
        for name, state, row in zip(names, made, rows):
            states[name] = natural(state)
            about[name] = {k: row[k] for k in ("kind", "ratio", "lean", "listed", "trained", "clean kind", "clean ratio", "clean listed", "code kind", "code ratio", "code listed")}
        for i, name in enumerate(place["exact"]):
            at = [k for k in (d.category == c).nonzero()[:, 0].tolist() if s.names[k] == name or s.keys[k] == name]
            if len(at) != 1:
                raise ValueError(f"{name!r} is not exactly one name of its category")
            states[f"{c}.exact-{i}"] = natural(d.states[at[0], : int(d.counts[at[0]])].float())
    cosine = {c: {f"{a}-{b}": round(float(choice.unit(states[f"{c}.{a}"].flatten()) @ choice.unit(states[f"{c}.{b}"].flatten())), 3) for a, b in itertools.combinations([f"flow-{k}" for k in plan["codes"]] + ["linear"], 2)} for c in plan["categories"]}
    return states, {"states": about, "cosine between the placed rows of a category": cosine}


# Images


def jobs_of(plan: Mapping, states: Mapping[str, torch.Tensor]) -> list[dict]:
    """A category is complete before the next one starts. Batches share the noise."""
    out, matched = [], plan["matched_seeds"]
    for c, about in plan["categories"].items():
        own = [f"{c}.flow-{k}" for k in plan["codes"]] + [f"{c}.linear"]
        out += [{"prompt": about["prompt"], "seed": seed, "arms": {k: (states[k], None) for k in own}} for seed in matched]
        out.append({"prompt": about["prompt"], "seed": matched[0], "arms": {f"{c}.exact-{i}": (states[f"{c}.exact-{i}"], None) for i in range(2)}})
        out += [{"prompt": about["prompt"], "seed": seed, "arms": {f"{c}.generic": None}} for seed in plan["evaluation"]["image_seeds"]]
    return out


def run(args, plan: Mapping, run_id: str = RUN_ID, jobs: Callable[[Mapping, Mapping], list[dict]] = jobs_of, known: Mapping[str, tuple[str, str]] | None = None, before: Callable | None = None) -> int:
    """``known``: the prompt and the name of every placed state that the encoder must give again. An empty one needs no stored states. ``before`` measures the conditioning before the images."""
    from semantic_expansion.baseline import ARMS as MODELS
    from semantic_expansion.baseline import Krea2Sampler

    budget, run_dir = transfer.Budget(args.minutes), args.out / run_id
    if run_dir.exists():
        raise FileExistsError(f"{run_dir.name} exists; one run is allowed")
    run_dir.mkdir(parents=True)
    timing: dict = {}
    write = lambda name, data: (run_dir / name).write_text(json.dumps(data, indent=1) + "\n")  # noqa: E731

    def log(text: str) -> None:
        print(text, flush=True)
        (run_dir / "progress.txt").write_text(text + "\n")
        timing[text] = round(budget.elapsed(), 1)
        write("timing.json", timing)

    placed = known is None or bool(known)
    states = torch.load(args.states, weights_only=True, map_location="cpu") if placed else {}
    s = learned_feedback.load_states(args.base / "states.pt") if placed else None
    sampler = Krea2Sampler(MODELS["turbo-native"], {"turbo": str(args.weights)}, str(args.text_encoder), str(args.tokenizer), str(args.vae), device=args.device)
    log("loaded")
    write("manifest.json", records.validate("run_manifest", {**sampler.manifest(run_id, plan["evaluation"]["image_seeds"], contract.ROOT), "experiment_id": run_id.partition(".")[0]}))
    if placed and not stored_states_return(sampler, s, states, plan, known, write):
        log("stopped: the encoder does not give the stored states again")
        return 1
    log("states ready")
    if before:
        found = before(sampler, s, states, plan)
        write("paths.json", found)
        log("paths compared")
        if found.get("stop"):
            log(f"stopped: {found['stop']}")
            return 1
    done = rebuilt_wide.draw(sampler, jobs(plan, states), run_dir, budget, log, run_id)
    if args.device == "cuda":
        write("memory.json", {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    log(f"done: {done} images")
    return 0


def stored_states_return(sampler, s, states: Mapping[str, torch.Tensor], plan: Mapping, known: Mapping[str, tuple[str, str]] | None, write: Callable) -> bool:
    """The encoder reads the names again and must give the stored states within 5%."""
    second = loop.SecondPass(train.Encoder(sampler.text, sampler.transformer.text_fusion), s.mean, s.std)
    names = known or {f"{c}.exact-{i}": (a["prompt"], n) for c, a in plan["categories"].items() for i, n in enumerate(a["exact"])}
    # The complete path of the positive control: the encoder must give the stored states again.
    spelled = [next(s.names[k] for k, (n, e) in enumerate(zip(s.keys, s.category.tolist())) if n == name and s.entries[e].prompt == p) for p, name in names.values()]
    with torch.no_grad():
        read, counts, _ = second.names([f"{p}," for p, _ in names.values()], spelled)
    checks = {k: round(float(((x[:n] * second.std + second.mean).float().cpu() - states[k]).norm() / states[k].norm()), 5) for k, x, n in zip(names, read, counts.tolist())}
    write("read-again.json", checks)
    return max(checks.values()) <= 0.05


# Result


def about(key: Mapping, plan: Mapping) -> dict[str, dict]:
    """What the labeler may know: the category of each image, and for the second pass the generic image with the same noise."""
    generic = {(w["prompt_id"].split(".")[0], w["seed"]): i for i, w in key["images"].items() if w["prompt_id"].endswith(".generic")}
    out = {}
    for i, w in sorted(key["images"].items()):
        c = w["prompt_id"].split(".")[0]
        out[i] = {"category": plan["categories"][c]["prompt"], "beside": generic.get((c, w["seed"]))}
    return out


def agreement(rows: Sequence[Mapping], pairs: Sequence[tuple[int, int]]) -> dict:
    """``rows`` hold ``kind`` or None. An image without a specific valid kind never agrees."""
    same = [rows[a]["kind"] is not None and rows[a]["kind"] == rows[b]["kind"] for a, b in pairs]
    return {"pairs": len(pairs), "same kind": sum(same), "share": round(sum(same) / len(pairs), 3) if pairs else None}


def stable(rows: Sequence[Mapping], draws: int = 20000) -> dict:
    """Same code under two image seeds against different codes. Within each category, the codes of the second seed are shuffled.

    A kind that appears for every code agrees as often after shuffling, so it adds nothing to the difference."""
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by[r["category"]][r["seed"]][r["code"]] = r["kind"]
    pairs = [(list(a.values()), [b[k] for k in a]) for own in by.values() for a, b in [[own[s] for s in sorted(own)]]]
    count = lambda sets: sum(x is not None and x == y for a, b in sets for x, y in zip(a, b))  # noqa: E731
    found = count(pairs)
    # All orders of three codes in each category are few enough to count them all.
    each = [Counter(count([(a, list(p))]) for p in itertools.permutations(b)) for a, b in pairs]
    total: Counter = Counter({0: 1})
    for part in each:
        total = sum((Counter({x + y: n * m}) for x, n in total.items() for y, m in part.items()), Counter()) if total else part
    n = sum(total.values())
    return {"same code, both seeds": found, "of": sum(len(a) for a, _ in pairs), "expected with shuffled codes": round(sum(k * v for k, v in total.items()) / n, 3), "p, one-sided": round(sum(v for k, v in total.items() if k >= found) / n, 4)}


def score(labels: Sequence[Mapping], key: Mapping, plan: Mapping, shapes: Mapping[str, Mapping], levels: Sequence[str] = SPECIFIC) -> dict:
    """Join blind labels and key. ``kind``: one valid specific kind of the category at an accepted level, or None."""
    rows = []
    for label in labels:
        where = key["images"][label["image_id"]]
        c, _, arm = where["prompt_id"].partition(".")
        good = label["level"] in levels and label["valid"] and not label["hybrid"] and not label["invented"]
        rows.append({**label, "category": c, "arm": arm.split("-")[0], "code": arm, "seed": where["seed"], "kind": label["identity"] if good else None})
    part = lambda arm, c=None, seeds=None: [r for r in rows if r["arm"] == arm and (c is None or r["category"] == c) and (seeds is None or r["seed"] in seeds)]  # noqa: E731
    matched, out = plan["matched_seeds"], {}
    counts = lambda own: {"images": len(own), "category right": sum(r["in_category"] == "yes" for r in own), "one valid kind": sum(r["kind"] is not None for r in own), "hybrid": sum(r["hybrid"] for r in own), "invented": sum(r["invented"] for r in own), "morphology": dict(Counter(r["morphology"] for r in own)), "quality": dict(Counter(r["quality"] for r in own)), "outside the list": sum(r["kind"] is not None and not r["listed"] for r in own)}  # noqa: E731
    out["arms"] = {a: counts(part(a)) for a in ("flow", "linear", "generic", "exact")} | {"generic, matched seeds": counts(part("generic", seeds=matched))}
    out["same code against shuffled codes"] = stable(part("flow"))
    out["categories"] = {}
    for c in plan["categories"]:
        flow, plain, linear = part("flow", c), part("generic", c), part("linear", c)
        usual = Counter(r["kind"] for r in plain if r["kind"])
        top = usual.most_common(1)[0][0] if usual else None
        distinct = lambda own: len({r["kind"] for r in own} - {None})  # noqa: E731
        line = {r["seed"]: r["kind"] for r in linear}
        base = {r["seed"]: r["kind"] for r in plain}
        out["categories"][c] = {
            "kinds": {a: [[r["code"], r["seed"], r["identity"], r["level"], r["kind"] is not None] for r in sorted(part(a, c), key=lambda r: (r["code"], r["seed"]))] for a in ("flow", "linear", "generic", "exact")},
            "usual kind of the generic prompt": top, "share of the flow with the usual kind": round(sum(r["kind"] == top and top is not None for r in flow) / max(len(flow), 1), 3),
            # Three images each: three codes under one seed, and every three of the generic images.
            "distinct valid kinds in three images": {"flow": statistics.mean(distinct([r for r in flow if r["seed"] == s]) for s in matched), "generic": round(statistics.mean(distinct(x) for x in itertools.combinations(plain, 3)), 3)},
            "distinct valid kinds, all images": {"flow": distinct(flow), "generic": distinct(plain), "linear": distinct(linear)},
            "valid kinds of the flow that no generic image shows": sorted({r["kind"] for r in flow} - {None} - set(usual)),
            "valid kinds of the flow that the linear map does not show": sorted({r["kind"] for r in flow} - {None} - set(line.values())),
            "same kind as the generic image with this noise": sum(r["kind"] is not None and r["kind"] == base.get(r["seed"]) for r in flow), "same kind as the linear map with this noise": sum(r["kind"] is not None and r["kind"] == line.get(r["seed"]) for r in flow),
            "agreement": {"same code, two seeds": agreement(flow, [(a, b) for a, b in itertools.combinations(range(len(flow)), 2) if flow[a]["code"] == flow[b]["code"]]),
                          "two codes, same seed": agreement(flow, [(a, b) for a, b in itertools.combinations(range(len(flow)), 2) if flow[a]["seed"] == flow[b]["seed"]]),
                          "two codes, two seeds": agreement(flow, [(a, b) for a, b in itertools.combinations(range(len(flow)), 2) if flow[a]["seed"] != flow[b]["seed"] and flow[a]["code"] != flow[b]["code"]]),
                          "generic, two seeds": agreement(plain, list(itertools.combinations(range(len(plain)), 2))), "linear map, two seeds": agreement(linear, list(itertools.combinations(range(len(linear)), 2)))},
        }  # fmt: skip
    out["codes"] = {}
    for c in plan["categories"]:
        for k in [f"flow-{k}" for k in plan["codes"]] + ["linear"]:
            own = sorted((r for r in rows if r["category"] == c and r["code"] == k), key=lambda r: r["seed"])
            kinds = [r["kind"] for r in own]
            mixed = any(r["hybrid"] or r["invented"] for r in own)
            word = "one kind, repeated" if len(kinds) == 2 and kinds[0] and kinds[0] == kinds[1] else "a kind for each image seed" if len(kinds) == 2 and all(kinds) else "mixture or invented form" if mixed else "no clear kind"
            out["codes"][f"{c}.{k}"] = {"outcome": word, "kinds": kinds, **shapes[f"{c}.{k}"]}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("select", "prepare", "run", "pack", "about", "score"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    for name in ("weights", "text-encoder", "tokenizer", "vae", "base", "widths", "flow", "states", "zip", "labels", "key", "geometry"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--minutes", type=float, default=11, help="limit for the whole process, loading included")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text("utf-8"))
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    needed = {"select": (), "prepare": ("base", "widths", "flow", "states", "geometry"), "run": ("base", "states", "weights", "text_encoder", "tokenizer", "vae"), "pack": ("zip",), "about": ("key",), "score": ("labels", "key", "geometry")}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    load = lambda path: json.loads(path.read_text("utf-8"))  # noqa: E731
    if args.command == "select":
        with gzip.open(rebuilt_wide.MEASURED, "rt") as file:
            print(json.dumps(select(json.load(file), load(rebuilt_wide.PLAN)["domains"], plan["used"]), indent=1))
    elif args.command == "prepare":
        states, shapes = prepare(args.base, args.widths, args.flow, plan)
        torch.save(states, args.states)
        args.geometry.write_text(json.dumps({"code": generate.code_state(contract.ROOT), **shapes}, indent=1, ensure_ascii=False) + "\n", "utf-8")
        print(args.geometry.read_text("utf-8"))
    elif args.command == "run":
        return run(args, plan)
    elif args.command == "pack":
        print(transfer.pack(args.out / RUN_ID, args.zip))
    elif args.command == "about":
        print(json.dumps(about(load(args.key), plan), indent=1))
    else:
        labels = [json.loads(line) for line in args.labels.read_text("utf-8").splitlines() if line]
        print(json.dumps({"confirmed or probable": score(labels, load(args.key), plan, load(args.geometry)["states"]), "confirmed": score(labels, load(args.key), plan, load(args.geometry)["states"], ("confirmed",))}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
