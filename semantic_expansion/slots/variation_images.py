"""Does a seeded change inside the frozen image transformer give more valid kinds?

Three arms in steps 2 to 7: ``a`` own directions, ``b`` the same change with a weakened spatial mean, ``c`` the weakened
mean with the same spatial fields in random directions. One diffusion seed for each category, four semantic seeds.

Order: ``run`` (checks, calibration, 36 images), ``pack`` (with ten earlier generic images), ``score``.
Protocol: ``docs/experiments/krea2-transformer-variation.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import statistics
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import control_images, flow_images, transfer, variation

RUN_ID = "krea2-transformer-variation.turbo"
PLAN = contract.ROOT / "experiments" / "transformer-variation.json"
RESULTS = contract.ROOT / "results"
CAP = 3  # the most that one category can add to a comparison


class Stop(RuntimeError):
    pass


class Category:
    """Everything that the images of one category share: the text, the states before the first active step, basis and scales."""

    def __init__(self, sampler, name: str, plan: Mapping):
        self.sampler, self.name, self.plan, self.about = sampler, name, plan, plan["categories"][name]
        self.sigmas, self.first, self.block = sampler.config.sigmas(), plan["site"]["first_step"], plan["site"]["block"]
        self.steps = range(self.first, len(self.sigmas) - 1)
        self.cond = sampler.text.encode([self.about["prompt"]])
        self.keep, self.scale, self.random = 1.0, 0.0, 1.0
        self.fields: dict = {}
        self.start = self.before(self.about["seed"])
        rows: list = []
        self.plain, _ = self.step(self.start, self.first, lambda h: rows.append(h) or h)
        self.rows = rows[0][0].float()
        self.v, self.s = variation.basis(self.rows, plan["field"]["components"])
        self.size = float((self.rows - self.rows.mean(0)).norm())
        self.r = variation.random_basis(self.v.shape[0], self.v.shape[1], name).to(self.v.device)

    def before(self, seed: int) -> torch.Tensor:
        s = self.sampler
        return krea2.denoise(s.transformer, krea2.initial_noise([seed], s.config, s.dtype, s.device), self.sigmas[: self.first + 1], s.config, self.cond)

    def step(self, latents: torch.Tensor, i: int, change=None) -> tuple[torch.Tensor, torch.Tensor]:
        """The velocity and the next state."""
        seen, s = [], self.sampler
        if isinstance(change, variation.Change):
            change.fraction = float(self.sigmas[i] / self.sigmas[self.first])
        with variation.changed(s.transformer, self.block, change) if change else contextlib.nullcontext():
            after = krea2.denoise(s.transformer, latents, self.sigmas[i : i + 2], s.config, self.cond, on_step=lambda _i, _t, v: seen.append(v[0].float().clone()))
        return seen[0], after

    def field(self, seed: int, directions: str) -> torch.Tensor:
        if (seed, directions) not in self.fields:
            weighted = variation.fields(seed, len(self.rows), self.v, self.s, self.plan["field"]["exponent"])
            for name, columns in (("own", self.v), ("random", self.r)):
                self.fields[seed, name] = variation.direction(weighted, columns, self.size)
        return self.fields[seed, directions]

    def change(self, arm: str, seed: int) -> variation.Change:
        a = self.plan["arms"][arm]
        own = a["directions"] == "own"
        return variation.Change(self.field(seed, a["directions"]), self.scale * (1.0 if own else self.random), self.keep if a["attenuated"] else 1.0)


def far(a: torch.Tensor, b: torch.Tensor, size: torch.Tensor) -> float:
    return float((a - b).norm() / size.norm())


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0))


# Checks and calibration


def prepare(categories: Mapping[str, Category], plan: Mapping) -> dict:
    """Zero strength, the strength of the weakening, the strength of the change. All on the shared state of the first active step."""
    t, one, out = plan["strength"], plan["measured_semantic_seed"], {}
    ladder: dict = {}
    for name, c in categories.items():
        zero, _ = c.step(c.start, c.first, variation.Change(c.field(one, "own"), 0.0, 1.0))
        weak = {k: c.step(c.start, c.first, variation.Change(None, 0.0, k))[0] for k in t["keep"]}
        ladder[name] = weak
        v = c.v.T @ c.v
        out[name] = {
            "zero strength, largest difference of the velocity": float((zero - c.plain).abs().max()),
            "attenuation, velocity change": {k: round(far(w, c.plain, c.plain), 4) for k, w in weak.items()},
            "spatial mean, share of the squared norm": round(float(c.rows.mean(0).square().sum() * len(c.rows) / c.rows.square().sum()), 4),
            "components": len(c.s), "orthogonality error": float((v - torch.eye(len(v), device=v.device)).abs().max()),
            "share of the centred variance": round(float(c.s.square().sum()) / c.size**2, 4), "effective components": round(float(c.s.square().sum() ** 2 / c.s.pow(4).sum()), 2),
            "uniform share of the change": {s: round(float(c.field(s, "own").mean(0).square().sum() * len(c.rows) / c.size**2), 3) for s in plan["semantic_seeds"]},
            "random basis, overlap with the own one": round(float((c.r.T @ c.v).square().sum() / len(c.s)), 4),
        }  # fmt: skip
    if wrong := [n for n, x in out.items() if x["zero strength, largest difference of the velocity"] > 0]:
        raise Stop(f"zero strength changes the velocity of {wrong}", out)
    allowed = [k for k in t["keep"] if max(x["attenuation, velocity change"][k] for x in out.values()) <= t["attenuation_velocity"]]
    keep = min(allowed) if allowed else max(t["keep"])
    names = list(categories)
    means = {n: c.rows.mean(0) for n, c in categories.items()}
    general = {"keep": keep, "attenuation within its limit": bool(allowed), "cosine of the spatial means between categories": {f"{a}, {b}": round(cosine(means[a], means[b]), 4) for a, b in itertools.combinations(names, 2)}, "cosine of the spatial means between two diffusion seeds": {}}
    for name, c in categories.items():
        c.keep, c.weak = keep, ladder[name][keep]
        rows: list = []
        c.step(c.before(c.about["seed"] + 1), c.first, lambda h: rows.append(h) or h)  # noqa: B023
        general["cosine of the spatial means between two diffusion seeds"][name] = round(cosine(means[name], rows[0][0].float().mean(0)), 4)

        def effect(scale: float, seed: int = one, directions: str = "own", kept: float = 1.0) -> float:
            v, _ = c.step(c.start, c.first, variation.Change(c.field(seed, directions), scale, kept))  # noqa: B023
            return far(v, c.plain if kept == 1.0 else c.weak, c.plain)  # noqa: B023

        high = t["largest_activation"]
        scale, seen = variation.match(effect, t["velocity"], 0.3, 0.01, high, 3)
        others = {s: effect(scale, s) for s in plan["semantic_seeds"] if s != one}
        # The last scale has no own reading for the first seed. The target is a fair estimate of it.
        mean = statistics.fmean([min(t["velocity"], seen[-1][1]) if scale == high else t["velocity"], *others.values()])
        c.scale = min(scale * t["velocity"] / mean, high)
        goal = effect(c.scale, kept=keep)
        low, top = t["random_range"]
        c.random, tried = variation.match(lambda x: effect(x * c.scale, directions="random", kept=keep), goal, 1.0, low, top, 2)  # noqa: B023
        out[name] |= {"scale, readings of the first seed": seen, "scale, the other seeds": others, "scale": c.scale, "effect of the change behind the attenuation": goal, "random directions, readings": tried, "random directions, first factor": c.random}
        c.expected = mean
    weak = [n for n, c in categories.items() if c.expected < 0.4 * t["velocity"]]
    if len(weak) > 1:
        raise Stop(f"the change hardly moves the velocity of {weak}", out | {"general": general})
    return {"general": general, "categories": out}


# Images


def draw(c: Category, arm: str, seed: int, measured: bool = False, probe: bool = False) -> tuple[torch.Tensor, dict, list[torch.Tensor]]:
    """One image from the first active step on.

    ``measured``: the same state also goes through the unmodified model and, if the arm weakens the mean, through the weakened
    model without the change. This separates the direct effect from the later divergence. ``probe`` reads the random directions too.
    """
    change, latents, rows, states = c.change(arm, seed), c.start, [], []
    attenuated = change.keep < 1
    sums = {k: 0.0 for k in ("own", "all", "change", "random")}
    paths = {k: 0.0 for k in ("all", "change", "random")}
    for i in c.steps:
        v, after = c.step(latents, i, change)
        row = {"step": i, "sigma": round(float(c.sigmas[i]), 4), "velocity": float(v.norm()), "site": change.table()}
        d = float(c.sigmas[i] - c.sigmas[i + 1])
        if i == c.first or measured:
            plain = c.plain if i == c.first else c.step(latents, i)[0]
            weak = (c.weak if i == c.first else c.step(latents, i, variation.Change(None, 0.0, c.keep))[0]) if attenuated else plain
            row |= {"velocity change": far(v, plain, plain), "cosine to the unmodified velocity": cosine(v, plain), "velocity change by the attenuation": far(weak, plain, plain), "velocity change by the directions": far(v, weak, plain)}
            parts = {"own": v, "all": v - plain, "change": v - weak}
            if probe:
                x = c.change("c", seed)
                r, _ = c.step(latents, i, x)
                parts["random"] = r - weak
                row["velocity change by random directions"] = far(r, weak, plain)
            for k, x in parts.items():
                sums[k] = sums[k] + d * x
                if k in paths:
                    paths[k] += d * float(x.norm())
        rows.append(row)
        latents = after
        states.append(latents[0].float().cpu())
    out = {"steps": rows}
    if measured:
        size = float(sums["own"].norm())
        out["sigma-weighted direct displacement"] = {k: {"sum": float(sums[k].norm()) / size, "path": paths[k] / size} for k in (("all", "change", "random") if probe else ("all", "change"))}
    return latents, out, states


def key_of(name: str, arm: str, seed: int) -> str:
    return f"{name}.{arm}{seed}"


def run(args, plan: Mapping, sampler=None) -> int:
    budget, run_dir = transfer.Budget(args.minutes, reserve=8.0), args.out / RUN_ID
    if run_dir.exists():
        raise FileExistsError(f"{run_dir.name} exists; one run is allowed")
    (run_dir / "images").mkdir(parents=True)
    timing: dict = {}
    write = lambda name, data: (run_dir / name).write_text(json.dumps(data, indent=1) + "\n")

    def log(text: str) -> None:
        print(text, flush=True)
        (run_dir / "progress.txt").write_text(text + "\n")
        timing[text] = round(budget.elapsed(), 1)
        write("timing.json", timing)

    if sampler is None:
        from semantic_expansion.baseline import ARMS as MODELS
        from semantic_expansion.baseline import Krea2Sampler

        sampler = Krea2Sampler(MODELS["turbo-native"], {"turbo": str(args.weights)}, str(args.text_encoder), str(args.tokenizer), str(args.vae), device=args.device)
        seeds = sorted({a["seed"] for a in plan["categories"].values()})
        write("manifest.json", records.validate("run_manifest", {**sampler.manifest(RUN_ID, seeds, contract.ROOT), "experiment_id": RUN_ID.partition(".")[0]}))
    log("loaded")
    with torch.no_grad():
        return images(sampler, plan, run_dir, budget, log, write)


def images(sampler, plan: Mapping, run_dir: Path, budget, log, write) -> int:
    categories = {n: Category(sampler, n, plan) for n in plan["categories"]}
    log("shared states ready")
    try:
        found = prepare(categories, plan)
    except Stop as stop:
        write("calibration.json", {"stop": stop.args[0], "categories": stop.args[1]})
        log(f"stopped: {stop.args[0]}")
        return 1
    write("calibration.json", found)
    log("calibrated")
    measures: dict = {}
    states: dict = {}
    one, seeds, arms = plan["measured_semantic_seed"], plan["semantic_seeds"], list(plan["arms"])
    total, done = len(seeds) * len(arms) * len(categories), 0

    def make(name: str, arm: str, seed: int, **how) -> None:
        nonlocal done
        c, began, key = categories[name], time.monotonic(), key_of(name, arm, seed)
        latents, measures[key], states[key] = draw(c, arm, seed, **how)
        ok = bool(latents.isfinite().all())
        row = {"schema_version": "1.0", "image_id": f"{RUN_ID}.{key}.s{c.about['seed']}", "run_id": RUN_ID, "prompt_id": key, "seed": c.about["seed"], "status": "ok" if ok else "failed", "failure": None if ok else "non-finite output",
               "path": None, "sha256": None, "batch_id": f"batch.{key}", "batch_size": 1, "batch_index": 0, "wall_time_s": 0.0}  # fmt: skip
        if ok:
            path = Path("images") / f"{key}.png"
            sampler.decoder.decode(latents, sampler.config)[0].save(run_dir / path, compress_level=1)
            row |= {"path": path.as_posix(), "sha256": hashlib.sha256((run_dir / path).read_bytes()).hexdigest()}
        row["wall_time_s"] = round(time.monotonic() - began, 4)
        records.append("image", run_dir / "images.jsonl", [row])
        write("measures.json", measures)
        done += 1
        if not how:
            budget.note(row["wall_time_s"])
        log(f"images: {done} of {total}, {budget.elapsed() / 60:.2f} min in total")

    t = plan["strength"]
    for name, c in categories.items():
        # The first image of arm b reads both kinds of directions on the same states, so their effect can be matched over all steps.
        make(name, "b", one, measured=True, probe=True)
        d = measures[key_of(name, "b", one)]["sigma-weighted direct displacement"]
        c.random = min(max(c.random * d["change"]["path"] / d["random"]["path"], t["random_range"][0]), t["random_range"][1])
        found["categories"][name]["random directions, factor"] = c.random
    write("calibration.json", found)
    for name in categories:
        for arm in arms:
            if arm != "b":
                make(name, arm, one, measured=True)
    for seed in seeds:
        if seed == one:
            continue
        # A semantic seed is drawn for all arms and categories or not at all.
        if budget.elapsed() + 1.05 * max(budget.longest, 4.5) * len(arms) * len(categories) + budget.reserve > budget.end - budget.started:
            log(f"stopped after {done} of {total} images: the time limit is near")
            break
        for name in categories:
            for arm in arms:
                make(name, arm, seed)
    write("spread.json", spread(states, plan))
    if str(sampler.device).startswith("cuda"):
        write("memory.json", {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    log(f"done: {done} images")
    return 0


def spread(states: Mapping[str, Sequence[torch.Tensor]], plan: Mapping) -> dict:
    """Mean relative distance of the states behind every active step: between semantic seeds in one arm, and between arms at one seed."""
    apart = lambda a, b: [float((x - y).norm() / x.norm()) for x, y in zip(states[a], states[b])]
    mean = lambda rows: [round(statistics.fmean(x), 4) for x in zip(*rows)]
    out: dict = {}
    for name in plan["categories"]:
        seeds = [s for s in plan["semantic_seeds"] if key_of(name, "a", s) in states]
        out[name] = {f"{arm}, between semantic seeds": mean([apart(key_of(name, arm, x), key_of(name, arm, y)) for x, y in itertools.combinations(seeds, 2)]) for arm in plan["arms"]}
        out[name] |= {f"{a} against {b}": mean([apart(key_of(name, a, s), key_of(name, b, s)) for s in seeds]) for a, b in itertools.combinations(plan["arms"], 2)}
    return out


# Blind copies


def pack(runs: Path, target: Path, plan: Mapping, size: int = 768) -> str:
    """The new images and the earlier generic ones, shuffled and renamed. ``runs`` holds the folders of all runs."""
    run_dir = runs / RUN_ID
    rows = [(run_dir / r["path"], r["sha256"], r["prompt_id"]) for r in records.load("image", run_dir / "images.jsonl") if r["path"]]
    prompts = {k: plan["categories"][k.partition(".")[0]]["prompt"] for _, _, k in rows}
    same = {}
    for name, about in plan["categories"].items():
        ref = about["references"]
        for r in records.load("image", RESULTS / ref["source"] / "images.jsonl"):
            if r["prompt_id"] == ref["prompt_id"] and r["seed"] in ref["seeds"]:
                here = [f for f in runs.glob(f"**/{Path(r['path']).name}") if hashlib.sha256(f.read_bytes()).hexdigest() == r["sha256"]]
                if not here:
                    raise FileNotFoundError(f"no file with the recorded hash for {r['image_id']}")
                key = f"{name}.generic.s{r['seed']}"
                rows.append((here[0], r["sha256"], key))
                prompts[key] = about["prompt"]
                if r["seed"] == about["seed"]:
                    same[about["prompt"]] = key
    # The key names one seed only as a mark of the plan.
    return control_images.blind(rows, run_dir, target, plan["evaluation"]["image_seeds"][0], prompts, size, same)


# Result


def kinds_of(label: Mapping, several: bool) -> set[str]:
    """Valid kinds of an image. Only a category with several plants or objects in one image counts more than the main one."""
    listed = label["kinds"] if several else label["kinds"][:1]
    if label["in_category"] != "yes" or label["invented"] or (label["hybrid"] and not several):
        return set()
    return {k["name"] for k in listed if k["level"] in flow_images.SPECIFIC and k["valid"]}


def compare(x: Mapping[str, float], y: Mapping[str, float]) -> str:
    """Fixed rule: on average one more kind and at least one more in two categories."""
    d = [min(max(x[n] - y[n], -CAP), CAP) for n in x]
    if statistics.fmean(d) >= 1 and sum(v >= 1 for v in d) >= 2:
        return "more"
    return "not more" if statistics.fmean(d) <= 0 else "undecided"


def score(labels: Sequence[Mapping], beside: Sequence[Mapping], key: Mapping, plan: Mapping) -> dict:
    """``labels``: open labels. ``beside``: composition and style beside the generic image of the same diffusion seed."""
    own, second = {r["image_id"]: r for r in labels}, {r["image_id"]: r for r in beside}
    groups: dict = {}
    for image, about in key["images"].items():
        name, _, rest = about["prompt_id"].partition(".")
        groups.setdefault((name, "generic" if rest.startswith("generic") else rest[0]), []).append(image)
    out: dict = {"categories": {}}
    counts: dict = {}
    for name, about in plan["categories"].items():
        generic = sorted(groups[name, "generic"])
        rows = {arm: sorted(groups.get((name, arm), [])) for arm in ("generic", *plan["arms"])}
        find = {i: kinds_of(own[i], about["several"]) for images in rows.values() for i in images}
        main = {i: next(iter(sorted(kinds_of(own[i], False))), None) for i in find}
        known = set().union(*(find[i] for i in generic))
        usual = Counter(main[i] for i in generic if main[i]).most_common(1)
        usual = usual[0][0] if usual else None
        n = min(map(len, rows.values()))
        entry: dict = {"dominant kind of the generic images": usual, "images compared": n}
        for arm, images in rows.items():
            sets = list(itertools.combinations(images, n))
            distinct = lambda f: round(statistics.fmean(len(set().union(*(f(i) for i in s))) for s in sets), 3)  # noqa: B023
            counts.setdefault(arm, {})[name] = distinct(lambda i: find[i])  # noqa: B023
            mains = Counter(main[i] for i in images if main[i])
            entry[arm] = {
                "images": len(images), "valid": sum(bool(find[i]) for i in images), "distinct kinds at equal counts": counts[arm][name], "distinct main kinds at equal counts": distinct(lambda i: {main[i]} - {None}),  # noqa: B023
                "main kinds": dict(mains), "all kinds": sorted(set().union(*(find[i] for i in images))), "kinds that no generic image shows": sorted(set().union(*(find[i] for i in images)) - known),
                "dominant kind present": sum(usual in find[i] for i in images), "one kind replaces the dominant one": bool(mains) and mains.most_common(1)[0][0] != usual and mains.most_common(1)[0][1] >= 3,
                "in category": sum(own[i]["in_category"] == "yes" for i in images), "hybrid": sum(own[i]["hybrid"] for i in images), "invented": sum(own[i]["invented"] for i in images),
                "correct form": sum(own[i]["morphology"] == "correct" for i in images), "good quality": sum(own[i]["quality"] == "good" for i in images),
                **{x: dict(Counter(second[i][x] for i in images if i in second)) for x in ("composition", "style")},
            }  # fmt: skip
        out["categories"][name] = entry
    rate = {arm: statistics.fmean(e[arm]["valid"] / e[arm]["images"] for e in out["categories"].values()) for arm in counts}
    # One image of twelve is the largest loss that counts as equal.
    keeps = {arm: rate[arm] >= rate["generic"] - 1 / 12 - 1e-9 for arm in plan["arms"]}
    against = {arm: compare(counts[arm], counts["generic"]) for arm in plan["arms"]}
    replaced = {arm: sum(e[arm]["one kind replaces the dominant one"] for e in out["categories"].values()) for arm in plan["arms"]}
    result = lambda arm: "success" if against[arm] == "more" and keeps[arm] and replaced[arm] < 2 else "failure" if against[arm] == "not more" or not keeps[arm] else "inconclusive"
    out |= {"valid share": rate, "keeps the valid share": keeps, "kinds against the generic images": against, "one kind replaces another, categories": replaced,
            "verdict": result("b"), "exploratory verdict": {a: result(a) for a in ("a", "c")}, "attenuation, b against a": compare(counts["b"], counts["a"]), "own directions, b against c": compare(counts["b"], counts["c"])}  # fmt: skip
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "pack", "score"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    for name in ("weights", "text-encoder", "tokenizer", "vae", "zip", "labels", "beside", "key"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--minutes", type=float, default=5.7, help="limit for the whole process, loading included")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda path: json.loads(path.read_text("utf-8"))
    lines = lambda path: [json.loads(x) for x in path.read_text("utf-8").splitlines() if x]
    plan = load(args.plan)
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    needed = {"run": ("weights", "text_encoder", "tokenizer", "vae"), "pack": ("zip",), "score": ("labels", "beside", "key")}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "run":
        return run(args, plan)
    if args.command == "pack":
        print(pack(args.out, args.zip, plan))
        return 0
    print(json.dumps(score(lines(args.labels), lines(args.beside), load(args.key), plan), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
