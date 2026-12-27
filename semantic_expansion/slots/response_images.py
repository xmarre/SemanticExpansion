"""Do extra text rows along the strongest response directions of the image transformer give more valid kinds?

Two arms in steps 2 to 7: ``a`` seeded mixtures of the leading right singular vectors of the velocity Jacobian, ``r`` the same
mixtures in a random subspace, with an equal velocity change. Names are measured only, and no image depends on them.

Order: ``run`` (checks, sketch, measures, 16 images), ``pack`` (with seven earlier generic images), ``score``.
Protocol: ``docs/experiments/krea2-response-directions.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import rebuilt, relations, residual, response, transfer, variation, variation_images

RUN_ID = "krea2-response-directions.turbo"
PLAN = contract.ROOT / "experiments" / "response-directions.json"
RESULTS = contract.ROOT / "results"
ARMS = ("a", "r")


class Stop(RuntimeError):
    pass


class Category:
    def __init__(self, sampler, model: response.Model, name: str, plan: Mapping):
        self.sampler, self.model, self.name, self.about = sampler, model, name, plan["categories"][name]
        self.sigmas, self.first = sampler.config.sigmas().to(sampler.device), plan["first_step"]
        self.steps = range(self.first, len(self.sigmas) - 1)
        prompt = self.about["prompt"]
        self.cond = sampler.text.encode([prompt])
        text = model.rows(self.cond)
        self.copies = response.Copies(text, rebuilt.span(sampler.text, prompt, "", prompt))
        noise = krea2.initial_noise([self.about["seed"]], sampler.config, sampler.dtype, sampler.device)
        self.start = krea2.denoise(sampler.transformer, noise, self.sigmas[: self.first + 1], sampler.config, self.cond)
        self.directions: dict = {}

    def velocity(self, latents, i: int, x: torch.Tensor | None = None) -> torch.Tensor:
        return self.model.velocity(latents, self.sigmas[i], self.copies.rows(x), self.copies.bias()).float()

    def after(self, latents: torch.Tensor, i: int, v: torch.Tensor) -> torch.Tensor:
        return (latents.float() + (self.sigmas[i + 1] - self.sigmas[i]) * v[None]).to(latents.dtype)

    def exactness(self) -> dict:
        """First velocity of the unmodified model against the same text without padding, with a mask of zeros, and with copies."""
        c, i, seen = self.copies, self.first, []
        krea2.denoise(self.sampler.transformer, self.start, self.sigmas[i : i + 2], self.sampler.config, self.cond, on_step=lambda _i, _t, v: seen.append(v[0].float().clone()))
        native = seen[0]
        run = lambda rows, bias: self.model.velocity(self.start, self.sigmas[i], rows, bias).float()
        n = len(c.text)
        bare, zeros = run(c.text, None), run(c.text, torch.zeros(n))
        self.zero = run(c.rows(), c.bias())
        doubled = run(c.rows(), c.bias(split=False))
        far = lambda a, b: round(response.far(a, b), 6)
        return {
            "text rows": n, "category rows": c.count, "effective weight of each half": round(math.exp(float(torch.tensor(-math.log(2), dtype=self.model.dtype))), 6),
            "padding removed": far(bare, native), "mask of zeros, other attention kernel": far(zeros, bare),
            "copies with split weight, against the mask of zeros": far(self.zero, zeros), "copies with split weight, against the unmodified model": far(self.zero, native),
            "copies without the split, against the mask of zeros": far(doubled, zeros),
        }  # fmt: skip


def named_rows(sampler, model: response.Model, prompt: str, names: Sequence[str]) -> dict[str, torch.Tensor]:
    """The rows of each name in ``<prompt>, <name>`` behind the projection. Names stay whole."""
    texts = [f"{prompt}, {n}" for n in names]
    out = {}
    for name, text in zip(names, texts):
        out[name] = model.rows(sampler.text.encode([text]))[rebuilt.span(sampler.text, text, f"{prompt},", f" {name}")]
    return out


def category_words(sampler, model: response.Model, plan: Mapping) -> list[torch.Tensor]:
    """The rows of other category prompts from the training part, in a hash order. No reserved category is read."""
    entries = relations.load(relations.ENTRIES)
    hidden = residual.reserved(entries)
    own = {c["prompt"] for c in plan["categories"].values()}
    prompts = [e["prompt"] for i, e in enumerate(entries) if e["split"] == "train" and i not in hidden and e["prompt"] not in own]
    prompts = sorted(set(prompts), key=lambda p: hashlib.sha256(p.encode()).hexdigest())
    return [model.rows(sampler.text.encode([p]))[rebuilt.span(sampler.text, p, "", p)] for p in prompts[: plan["category_words"]]]


# Strength


def calibrate(effect, directions: Mapping, plan: Mapping) -> tuple[float, dict]:
    """The largest common velocity change up to the target that every direction of both arms reaches, and a scale for each.

    A direction that does not reach even ``common`` at the largest scale keeps that scale and stays weaker, which is recorded."""
    t, seen = plan["strength"], {}
    for key in directions:
        _, seen[key] = variation.match(lambda s: effect(key, s), t["velocity"], 1.0, 0.02, t["largest"], 2)  # noqa: B023
    # A direction that stops at the largest scale limits all of them.
    lowest = min([t["velocity"], *(rows[-1][1] for rows in seen.values() if rows[-1][0] >= t["largest"])])
    target = min(t["velocity"], max(lowest, t["common"]))
    return target, {k: {"readings": rows, "scale": toward(rows, target, t["largest"])} for k, rows in seen.items()}


def toward(rows: Sequence[tuple[float, float]], target: float, largest: float) -> float:
    """One step in the logarithms from the nearest reading."""
    s, v = min(rows, key=lambda r: abs(math.log(max(r[1], 1e-9) / target)))
    others = [r for r in rows if r[0] != s]
    power = 1.0
    if others:
        o = others[-1]
        power = min(max(math.log(max(v, 1e-9) / max(o[1], 1e-9)) / math.log(s / o[0]), 0.5), 2.0)
    return min(max(s * (target / max(v, 1e-9)) ** (1 / power), 0.02), largest)


# Images


def key_of(name: str, arm: str, seed: int) -> str:
    return f"{name}.{arm}{seed}"


def draw(c: Category, x: torch.Tensor | None, measured: bool) -> tuple[torch.Tensor, list[dict]]:
    """The same change of the copies in every step. ``measured``: the unchanged copies run on the same latents too."""
    latents, rows = c.start, []
    for i in c.steps:
        v = c.velocity(latents, i, x)
        row = {"step": i}
        if x is not None and (measured or i == c.first):
            plain = c.zero if i == c.first else c.velocity(latents, i)
            change = v - plain
            grid = change.view(math.isqrt(len(v)), -1, v.shape[1])
            coarse = torch.nn.functional.avg_pool2d(grid.permute(2, 0, 1)[None], max(1, grid.shape[0] // 8)).square().mean() / change.square().mean()
            row |= {"velocity change": round(response.far(v, plain), 4), "share of the spatial mean": round(float(change.mean(0).square().sum() * len(v) / change.square().sum()), 4), "share of the coarse 8 by 8 pattern": round(float(coarse), 4)}
        rows.append(row)
        latents = c.after(latents, i, v)
    return latents, rows


def run(args, plan: Mapping, sampler=None) -> int:
    budget, run_dir = transfer.Budget(args.minutes, reserve=6.0), args.out / RUN_ID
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
    try:
        with torch.no_grad():
            return experiment(sampler, plan, run_dir, budget, log, write)
    except Stop as stop:
        write("stop.json", {"stop": str(stop)})
        log(f"stopped before the images: {stop}")
        return 1


def experiment(sampler, plan: Mapping, run_dir: Path, budget, log, write) -> int:
    cuda = str(sampler.device).startswith("cuda")
    model = response.Model(sampler.transformer, sampler.config, sampler.dtype, sampler.device)
    memory: dict = {}
    if cuda:
        # Some drivers move an overfull allocation to the system memory and get very slow. An error is better.
        torch.cuda.set_per_process_memory_fraction(0.94)

    def peak(name: str) -> None:
        if cuda:
            memory[name] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            torch.cuda.reset_peak_memory_stats()
            write("memory.json", memory)

    categories = {n: Category(sampler, model, n, plan) for n in plan["categories"]}
    checks = {n: c.exactness() for n, c in categories.items()}
    exact = all(x["copies with split weight, against the unmodified model"] <= plan["zero"]["velocity"] for x in checks.values())
    began = time.monotonic()
    float(categories[next(iter(categories))].zero.sum())
    c0 = next(iter(categories.values()))
    float(c0.velocity(c0.start, c0.first).sum())
    per_pass = time.monotonic() - began
    write("checks.json", {"copies count as exact": exact, "seconds of one pass": round(per_pass, 3), "categories": checks})
    names = {n: named_rows(sampler, model, c.about["prompt"], c.about["names"]) for n, c in categories.items()}
    unrelated = {n: named_rows(sampler, model, c.about["prompt"], plan["unrelated"]) for n, c in categories.items()}
    words = category_words(sampler, model, plan)
    encoder = getattr(sampler.text, "text_encoder", None)
    if cuda and encoder is not None:
        encoder.to("cpu")
        torch.cuda.empty_cache()
    peak("texts and checks")
    log("copies checked, texts read")

    # An inexact copy needs its own reference images. They replace the last semantic seed.
    seeds = plan["semantic_seeds"] if exact else plan["semantic_seeds"][:-1]
    total = len(categories) * (len(seeds) * len(ARMS) + (0 if exact else 1))
    steps, k = len(c0.steps), plan["sketch"]
    image_cost = (steps + 1) * per_pass + 0.8
    limit = budget.end - budget.started - budget.reserve
    calibration = 2 * len(ARMS) * len(seeds) * per_pass
    sketches: dict = {}
    gradients: dict = {"checkpoints": False, "seconds of one vector-Jacobian product": {}, "seconds of one sketch": {}}

    def sketch(name: str, position: int, checkpoint: bool) -> response.Sketch:
        c = categories[name]

        def gate(seconds: float) -> None:
            gradients["seconds of one vector-Jacobian product"][name] = round(seconds, 3)
            rest = (2 * k["probes"] - 2) * seconds + k["probes"] * per_pass
            later = (len(categories) - 1 - position) * (2 * k["probes"] * seconds + (k["probes"] + 3) * per_pass)
            need = budget.elapsed() + rest + later + len(categories) * calibration + total * image_cost + 4
            gradients["projected seconds, everything"] = round(need, 1)
            write("gradients.json", gradients)
            if need > limit:
                raise Stop(f"the whole experiment needs {need:.0f} s of {limit:.0f} s")

        return response.Sketch(model, c.start, c.sigmas[c.first], c.copies, k["probes"], k["keep"], k["step"], name, gate, checkpoint, time.monotonic)

    for position, name in enumerate(categories):
        began = time.monotonic()
        try:
            sketches[name] = sketch(name, position, gradients["checkpoints"])
        except torch.OutOfMemoryError:
            if gradients["checkpoints"]:
                raise
            gradients["checkpoints"] = True
        if name not in sketches:
            torch.cuda.empty_cache()
            sketches[name] = sketch(name, position, True)
        if cuda:
            torch.cuda.empty_cache()
        gradients["seconds of one sketch"][name] = round(time.monotonic() - began, 2)
        gradients[name] = sketches[name].report
        write("gradients.json", gradients)
        peak(f"gradients, {name}")
    log("response directions ready")

    # Measures of known names. Nothing behind this block reads them.
    held = {}
    ranges = {}
    for name, c in categories.items():
        held[name] = response.content(sketches[name], c.copies, names[name], unrelated[name], words, name)
        held[name]["reading, by row"] = response.reading(held[name]["by row"], plan["subspace_limits"])
        if {"between kinds", "between unrelated objects"} <= set(held[name]["whole"]):
            held[name]["reading, whole"] = response.reading(held[name]["whole"], plan["subspace_limits"])
        ranges[name] = response.Range(torch.cat([*names[name].values(), *unrelated[name].values(), *words]), c.copies)
        held[name]["natural rows"] = ranges[name].table()
    write("subspaces.json", held)
    torch.save({n: {"v": s.v.cpu(), "singular values": s.s.cpu()} for n, s in sketches.items()}, run_dir / "directions.pt")
    log("known names measured")

    strength: dict = {}
    for name, c in categories.items():
        v, r = sketches[name].v, c.copies.count
        for seed in seeds:
            c.directions["a", seed] = response.choice(v, seed, r)
            c.directions["r", seed] = response.random_like(c.directions["a", seed], seed, v.shape[1], name)
        effect = lambda key, s: response.far(c.velocity(c.start, c.first, s * math.sqrt(r) * c.directions[key]), c.zero)  # noqa: B023
        target, found = calibrate(effect, c.directions, plan)
        c.target, c.scales = target, {key: x["scale"] for key, x in found.items()}
        cosines = lambda arm: [round(float((c.directions[arm, a] * c.directions[arm, b]).sum()), 3) for a, b in itertools.combinations(seeds, 2)]  # noqa: B023
        strength[name] = {"common velocity change": target, "directions": {f"{arm}{seed}": x | {"reaches the common change": x["scale"] < plan["strength"]["largest"]} for (arm, seed), x in found.items()}, "cosine between semantic seeds": {arm: cosines(arm) for arm in ARMS}}
    write("strength.json", strength)
    best = [max(v for (arm, _), k in zip(c.directions, strength[n]["directions"].values()) if arm == "a" for _, v in k["readings"]) for n, c in categories.items()]
    if max(best) < plan["strength"]["least"]:
        raise Stop("the rows hardly move the velocity in both categories")
    left = limit - budget.elapsed()
    if left < total * image_cost:
        raise Stop(f"{total} images need {total * image_cost:.0f} s, {left:.0f} s are left")
    log("strength matched")

    measures: dict = {}
    order = [(n, "zero", 0) for n in categories if not exact] + [(n, arm, s) for s in seeds for n in categories for arm in ARMS]
    for at, (name, arm, seed) in enumerate(order):
        left = limit - budget.elapsed()
        if left < image_cost:
            log(f"stopped after {at} of {total} images: the time limit is near")
            break
        c, began = categories[name], time.monotonic()
        measured = arm != "zero" and left > (total - at) * image_cost * 1.05 + steps * per_pass
        x, entry = None, {}
        if arm != "zero":
            r = c.copies.count
            d, s = c.directions[arm, seed], c.scales[arm, seed]
            reached = response.far(c.velocity(c.start, c.first, s * math.sqrt(r) * d), c.zero)
            if abs(reached / c.target - 1) > plan["strength"]["close"]:
                s = toward([*strength[name]["directions"][f"{arm}{seed}"]["readings"], (s, reached)], c.target, plan["strength"]["largest"])
            x = s * math.sqrt(r) * d
            entry = {"scale": round(s, 4), "input change against the category rows": round(float(x.norm()) / math.sqrt(r), 4), "rows": ranges[name].of(x)}
        latents, rows = draw(c, x, measured)
        key, ok = key_of(name, arm, seed), bool(latents.isfinite().all())
        measures[key] = {**entry, "steps": rows}
        seed_ = c.about["seed"]
        row = {"schema_version": "1.0", "image_id": f"{RUN_ID}.{key}.s{seed_}", "run_id": RUN_ID, "prompt_id": key, "seed": seed_, "status": "ok" if ok else "failed", "failure": None if ok else "non-finite output",
               "path": None, "sha256": None, "batch_id": f"batch.{key}", "batch_size": 1, "batch_index": 0, "wall_time_s": 0.0}  # fmt: skip
        if ok:
            path = Path("images") / f"{key}.png"
            sampler.decoder.decode(latents, sampler.config)[0].save(run_dir / path, compress_level=1)
            row |= {"path": path.as_posix(), "sha256": hashlib.sha256((run_dir / path).read_bytes()).hexdigest()}
        row["wall_time_s"] = round(time.monotonic() - began, 4)
        records.append("image", run_dir / "images.jsonl", [row])
        write("measures.json", measures)
        log(f"images: {at + 1} of {total}, {budget.elapsed() / 60:.2f} min in total")
    peak("images")
    log(f"done: {len(measures)} images")
    return 0


# Blind copies


def pack(runs: Path, target: Path, plan: Mapping, size: int = 768) -> str:
    """The new images and the earlier generic ones, shuffled and renamed."""
    original = variation_images.RUN_ID
    try:
        variation_images.RUN_ID = RUN_ID
        return variation_images.pack(runs, target, plan, size)
    finally:
        variation_images.RUN_ID = original


# Result


def score(labels: Sequence[Mapping], beside: Sequence[Mapping], key: Mapping, plan: Mapping) -> dict:
    """``labels``: open labels of every image. ``beside``: against the generic image of the same noise."""
    own, look = {r["image_id"]: r for r in labels}, {r["image_id"]: r for r in beside}
    kinds_of = variation_images.kinds_of
    groups: dict = {}
    for image, about in key["images"].items():
        name, _, rest = about["prompt_id"].partition(".")
        groups.setdefault((name, "generic" if rest.startswith("generic") else "zero" if rest.startswith("zero") else rest[0]), []).append(image)
    out: dict = {"categories": {}}
    for name, about in plan["categories"].items():
        generic = groups[name, "generic"]
        find = {i: kinds_of(own[i], about["several"]) for (n, _), images in groups.items() if n == name for i in images}
        main = {i: next(iter(sorted(kinds_of(own[i], False))), None) for i in find}
        # A copy without a change is a reference too, if it was drawn.
        known = set().union(*(find[i] for i in [*generic, *groups.get((name, "zero"), [])]))
        usual = Counter(main[i] for i in generic if main[i]).most_common(1)
        usual = usual[0][0] if usual else None
        entry: dict = {"dominant kind of the generic images": usual, "kinds of the generic images": sorted(known)}
        for arm in ("generic", "zero", *ARMS):
            images = sorted(groups.get((name, arm), []))
            if not images:
                continue
            fresh = {i: find[i] - known for i in images}
            new = Counter(k for f in fresh.values() for k in f)
            carriers = sum(bool(f) for f in fresh.values())
            entry[arm] = {
                "images": len(images), "valid": sum(bool(find[i]) for i in images), "distinct kinds": len(set().union(*(find[i] for i in images))), "new kinds": dict(new), "images with a new kind": carriers,
                "opens the category": len(new) >= 2 and carriers >= 2, "one new kind repeated": len(new) == 1 and carriers >= 3, "main kinds": dict(Counter(main[i] for i in images if main[i])),
                "dominant kind present": sum(usual in find[i] for i in images), "in category": sum(own[i]["in_category"] == "yes" for i in images), "hybrid": sum(own[i]["hybrid"] for i in images), "invented": sum(own[i]["invented"] for i in images),
                "correct form": sum(own[i]["morphology"] == "correct" for i in images), "good quality": sum(own[i]["quality"] == "good" for i in images),
                **{x: dict(Counter(look[i][x] for i in images if i in look)) for x in ("composition", "background", "color", "light", "style", "main_object")},
            }  # fmt: skip
        out["categories"][name] = entry
    parts = [e for e in out["categories"].values()]
    drawn = {arm: sum(e.get(arm, {}).get("images", 0) for e in parts) for arm in ARMS}
    total = {arm: sum(len(e[arm]["new kinds"]) for e in parts if arm in e) for arm in ARMS}
    opened = {arm: sum(e[arm]["opens the category"] for e in parts if arm in e) for arm in ARMS}
    valid = {arm: sum(e[arm]["valid"] for e in parts if arm in e) for arm in ARMS}
    out |= {"images": drawn, "new kinds": total, "categories opened": opened, "valid images": valid, "verdict": verdict(total, opened, valid, drawn, len(parts))}
    return out


def verdict(new: Mapping, opened: Mapping, valid: Mapping, drawn: Mapping, categories: int) -> str:
    if min(drawn.values()) < 3 * categories or drawn["a"] != drawn["r"]:
        return "undecided, incomplete run"
    if opened["a"] == 0 or new["a"] <= new["r"]:
        return "failure"
    if opened["a"] == categories and new["a"] >= new["r"] + 2 and valid["a"] >= drawn["a"] - 1:
        return "success"
    return "partial"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "pack", "score"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    for name in ("weights", "text-encoder", "tokenizer", "vae", "zip", "labels", "beside", "key"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--minutes", type=float, default=5.3, help="limit for the whole process, loading included")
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
