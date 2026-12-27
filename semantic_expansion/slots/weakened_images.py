"""Do saved selector codes show their kinds in images when the category words are weakened?

The 36 coded images of ``clean_images`` again: the same states, prompts, noise and batches. The only change is a gain of
1/256 on the category words and their comma for image queries, in every block and step. The images with full strength and
those of the generic prompt exist already.

Order: ``run`` (checks, then 36 images), ``pack`` (with the 48 earlier images), ``score``.
Protocol: ``docs/experiments/krea2-weakened-codes.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import statistics
import sys
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import attenuation, clean_images, control_images, flow_images, rebuilt
from semantic_expansion.slots.clean_images import EXACT, FLOW, GENERIC, POINT, RANDOM, spellings
from semantic_expansion.slots.control_images import far

RUN_ID = "krea2-weakened-codes.turbo"
SOURCE = "krea2-clean-images"
EARLIER = contract.ROOT / "results" / SOURCE
GAIN = 2**-8
FULL, WEAK = "full", "weak"
CODED = (EXACT, POINT, FLOW, RANDOM)
PASS, GAINED, LOST, MORE = 5, 3, 1, 3
# The time limit stopped the run before these images: code and image seed.
MISSING = (("797.flow-1", 2112), ("797.random-1", 2112), ("797.flow-2", 2113), ("797.random-2", 2113))


def category_rows(text, prompt: str) -> slice:
    """The words of the category and the comma. The rows of the code start directly behind them."""
    before = len(text.tokenizer(text.PREFIX).input_ids)
    return slice(0, len(text.tokenizer(text.PREFIX + f"{prompt},").input_ids) - before)


def jobs_of(plan: Mapping, states: Mapping[str, torch.Tensor]) -> list[dict]:
    """The coded jobs of the earlier run in their old batches."""

    def around(prompt: str):
        @contextlib.contextmanager
        def context(sampler):
            with attenuation.weakened(sampler.transformer, category_rows(sampler.text, prompt), GAIN) as calls:
                yield
            if set(calls) != {len(sampler.config.sigmas()) - 1}:
                raise RuntimeError(f"not every block was weakened in every step: {calls}")

        return context

    return [{**j, "around": around(j["prompt"])} for j in clean_images.jobs_of(plan, states) if all(v is not None for v in j["arms"].values())]


# Checks


@torch.no_grad()
def compare(sampler, _s, states: Mapping[str, torch.Tensor], plan: Mapping) -> dict:
    """Tokens and rows of every category, and the first velocity of its first batch with full and weak category."""
    text, transformer = sampler.text, sampler.transformer
    words = getattr(text.tokenizer, "convert_ids_to_tokens", list)
    start = len(text.tokenizer(text.PREFIX).input_ids)

    def look(cond, noise, placed, rows, gain=None) -> dict:
        seen: dict = {}
        with rebuilt.placed(transformer, placed, rows):
            # After the hook that places the states, so the placed rows are what the refiner reads.
            hooks = [transformer.text_fusion.projector.register_forward_hook(lambda _m, _a, out: seen.__setitem__("projector", out[..., 0].clone())), transformer.text_fusion.register_forward_hook(lambda _m, _a, out: seen.__setitem__("refiner", out.clone()))]
            try:
                with attenuation.weakened(transformer, closed, gain) if gain else contextlib.nullcontext():
                    krea2.denoise(transformer, noise, sampler.config.sigmas()[:2], sampler.config, cond, on_step=lambda _i, _t, v: seen.__setitem__("velocity", v.float().clone()))
            finally:
                for h in hooks:
                    h.remove()
        return seen

    digest = lambda x: hashlib.sha256(x.contiguous().float().numpy().tobytes()).hexdigest()[:16]  # noqa: E731
    out: dict = {"gain": {"asked": GAIN, "in the precision of the queries": attenuation.effective_gain(GAIN, sampler.dtype)}, "states": {k: digest(v) for k, v in sorted(states.items())}, "categories": {}}
    wrong = []
    for job in jobs_of(plan, states):
        c = next(iter(job["arms"])).split(".")[0]
        if c in out["categories"]:
            continue
        names, prompt = list(job["arms"]), job["prompt"]
        placed = [states[n] for n in names]
        cond, rows = rebuilt.conditions(text, prompt, placed)
        closed = category_rows(text, prompt)
        noise = krea2.initial_noise([job["seed"]], sampler.config, sampler.dtype, sampler.device).repeat(len(names), 1, 1)
        full, same, weak = look(cond, noise, placed, rows), look(cond, noise, placed, rows, 1.0), look(cond, noise, placed, rows, GAIN)
        given = [torch.equal(weak["projector"][i, r].cpu(), x.to(weak["projector"].dtype).cpu()) for i, (r, x) in enumerate(zip(rows, placed))]
        length = cond.mask.shape[1]
        dense = attenuation.bias(torch.cat([cond.mask.to(noise.device), cond.mask.new_ones((len(names), noise.shape[1])).to(noise.device)], 1)[:, None, None], closed, GAIN, length, torch.float32)
        free = all(not dense[i, 0, length:, r].any() for i, r in enumerate(rows))
        found = {
            "weakened tokens": words(list(text.tokenizer(text.PREFIX + f"{prompt},").input_ids)[start:]), "weakened rows": [closed.start, closed.stop], "code rows": [[r.start, r.stop] for r in rows],
            "code rows arrive as saved": all(given), "code rows without a bias": free, "refiner": far(weak["refiner"], full["refiner"]),
            "first velocity against full strength": {"gain 1": far(same["velocity"], full["velocity"]), **{n: far(weak["velocity"][i], full["velocity"][i]) for i, n in enumerate(names)}},
        }  # fmt: skip
        out["categories"][c] = found
        if not all(given) or not free or found["refiner"] or found["first velocity against full strength"]["gain 1"] > 0.01 or any(r.start != closed.stop for r in rows) or min(found["first velocity against full strength"][n] for n in names) == 0:
            wrong.append(c)
    if wrong:
        out["stop"] = f"the weakening is not exact for {wrong}"
    return out


# Blind copies


def pack(runs: Path, target: Path, plan: Mapping, geometry: Mapping, size: int = 768) -> str:
    """New and earlier images, shuffled and renamed. Adds the kind that each code asks for, for the last pass."""
    rows, code = [], {}
    for folder, listed, strength in ((runs / RUN_ID, runs / RUN_ID / "images.jsonl", WEAK), (runs / f"{SOURCE}.turbo", EARLIER / "images.jsonl", FULL)):
        for r in records.load("image", listed):
            if r["path"]:
                key = f"{r['prompt_id']}.s{r['seed']}.{strength}"
                rows.append((folder / r["path"], r["sha256"], key))
                code[key] = r["prompt_id"]
    if len({k for _, _, k in rows}) != 84 - len(MISSING):
        raise ValueError(f"{len(rows)} images are not all images of the comparison")
    digest = control_images.blind(rows, runs / RUN_ID, target, plan["evaluation"]["image_seeds"][0], {k: plan["categories"][c.split(".")[0]]["prompt"] for k, c in code.items()}, size)
    key = json.loads((runs / RUN_ID / "key.json").read_text())
    asked = {i: target_of(code[w["prompt_id"]], geometry) for i, w in key["images"].items() if f".{GENERIC}" not in w["prompt_id"]}
    with zipfile.ZipFile(target, "a", zipfile.ZIP_STORED) as archive:
        archive.writestr("open-last/targets.json", json.dumps(dict(sorted(asked.items())), indent=1))
    return digest


def target_of(code: str, geometry: Mapping) -> str:
    """The name of an exact code, otherwise the nearest neutral reference of the code."""
    about = geometry["states"][code]
    return about.get("name") or about["nearest kind"]


# Result


def conclude(exact: bool, flow_more: bool, flow_better: bool, random_better: bool, point: bool) -> str:
    if not exact:
        return "the exact control fails, no statement about the selector and none about the cause"
    if flow_more:
        return "the weakening helps the learned direction more than a random one"
    if flow_better and random_better:
        return "both directions add kinds, prefer the simpler one"
    if point:
        return "the weakening shows what the linear anchor holds, the learned direction is not shown to add"
    return "the exact codes work, the selector codes do not"


def score(first: Sequence[Mapping], second: Sequence[Mapping], key: Mapping, plan: Mapping, geometry: Mapping) -> dict:
    """``first``: open labels with the category only. ``second``: is the kind that the code asks for recognizable?"""
    asked, rows = {r["image_id"]: r for r in second}, []
    for r in first:
        code, seed, strength = key["images"][r["image_id"]]["prompt_id"].rsplit(".", 2)
        c, _, arm = code.partition(".")
        good = r["level"] in flow_images.SPECIFIC and r["valid"] and not r["hybrid"] and not r["invented"]
        names = {s for n in (r["identity"], *r.get("also", ())) if n for s in spellings(n)}
        goal = None if arm == GENERIC else target_of(code, geometry)
        told = asked.get(r["image_id"], {})
        rows.append({**r, "category": c, "code": code, "arm": arm.split("-")[0], "seed": int(seed[1:]), "strength": strength, "kind": r["identity"] if good else None, "goal": goal, "named goal": goal is not None and good and bool(names & spellings(goal)), "goal recognizable": told.get("recognizable"), "goal form": told.get("morphology")})
    part = lambda arm, strength, c=None, seed=None: sorted((r for r in rows if r["arm"] == arm and r["strength"] == strength and c in (None, r["category"]) and seed in (None, r["seed"])), key=lambda r: (r["category"], r["seed"], r["code"]))  # noqa: E731
    kinds = lambda arm, strength: {c: [r["kind"] for r in part(arm, strength, c)] for c in plan["categories"]}  # noqa: E731
    marks = {"valid": lambda r: r["kind"] is not None, "goal recognizable": lambda r: r["goal recognizable"] == "yes", "goal named without help": lambda r: r["named goal"], "goal form correct": lambda r: r["goal form"] == "correct", "form correct": lambda r: r["morphology"] == "correct", "category right": lambda r: r["in_category"] == "yes", "no hybrid": lambda r: not r["hybrid"], "not invented": lambda r: not r["invented"], "no defect": lambda r: not r["defect"], "good quality": lambda r: r["quality"] == "good"}
    out: dict = {"arms": {}, "images": {}}
    for arm in CODED:
        weak = {(r["code"], r["seed"]): r for r in part(arm, WEAK)}
        pairs = [(r, weak[r["code"], r["seed"]]) for r in part(arm, FULL) if (r["code"], r["seed"]) not in MISSING]
        out["arms"][arm] = {"pairs": len(pairs), **{n: {FULL: sum(map(f, (a for a, _ in pairs))), WEAK: sum(map(f, (b for _, b in pairs))), "gained": [b["code"] for a, b in pairs if f(b) and not f(a)], "lost": [b["code"] for a, b in pairs if f(a) and not f(b)]} for n, f in marks.items()}}
        for a, b in pairs:
            out["images"][a["code"]] = {"goal": a["goal"], "ratio": geometry["states"][a["code"]]["ratio"], **{s: {k: r[k] for k in ("image_id", "identity", "level", "kind", "goal recognizable", "in_category", "hybrid", "invented", "defect", "morphology", "quality")} for s, r in ((FULL, a), (WEAK, b))}}
    out["arms"][GENERIC] = {n: {FULL: sum(map(f, part(GENERIC, FULL)))} for n, f in marks.items() if "goal" not in n}
    # Three draws for each category, equal budgets.
    three = {GENERIC: kinds(GENERIC, FULL), **{f"{a}, {s}": kinds(a, s) for a in (FLOW, RANDOM) for s in (FULL, WEAK)}}
    out["three draws"] = {n: {"different valid kinds, mean": round(statistics.fmean(len(set(v) - {None}) for v in x.values()), 3), "each": {c: sorted(set(v) - {None}) for c, v in x.items()}} for n, x in three.items()}
    # The anchor has one draw, so it meets the others under its own noise only.
    seed = plan["evaluation"]["image_seeds"][0]
    out["matched seed"] = {s: {a: [r["kind"] for r in part(a, FULL if a == GENERIC else s, None, seed)] for a in (GENERIC, POINT, FLOW, RANDOM)} for s in (FULL, WEAK)}
    exact, net = out["arms"][EXACT]["goal recognizable"], lambda a: len(out["arms"][a]["valid"]["gained"]) - len(out["arms"][a]["valid"]["lost"])  # noqa: E731
    out["exact control"] = {"recognizable": exact[WEAK], "recovered": len(exact["gained"]), "lost": len(exact["lost"]), "passes": exact[WEAK] >= PASS and len(exact["gained"]) >= GAINED and len(exact["lost"]) <= LOST}
    point = out["arms"][POINT]["valid"][WEAK] >= 3
    seen = {a: {c: [r["kind"] for r in part(a, WEAK, c)] for c in plan["categories"]} for a in (FLOW, RANDOM)}
    before = {(r["code"], r["seed"]): r["kind"] is not None for a in (FLOW, RANDOM) for r in part(a, FULL)}

    def judge(filled: Mapping[tuple[str, int], str | None]) -> dict:
        """The comparisons if the missing images showed ``filled``."""
        kinds, gain = {a: {c: list(v) for c, v in x.items()} for a, x in seen.items()}, {a: net(a) for a in seen}
        for (code, seed), kind in filled.items():
            c, arm = code.split("-")[0].split(".")
            kinds[arm][c].append(kind)
            gain[arm] += (kind is not None) - before[code, seed]
        flow_random = clean_images.better(kinds[FLOW], kinds[RANDOM])
        return {"flow better than random": flow_random, "flow better than generic": clean_images.better(kinds[FLOW], three[GENERIC]), "random better than generic": clean_images.better(kinds[RANDOM], three[GENERIC]), "flow gains more": gain[FLOW] - gain[RANDOM] >= MORE and flow_random}

    # Every missing image can show nothing valid, a new kind, or a kind that its arm shows already.
    ways = [(None, f"new {i}", next((k for k in seen[code.split("-")[0].split(".")[1]][code.split(".")[0]] if k), None)) for i, (code, _) in enumerate(MISSING)]
    cases = [judge(dict(zip(MISSING, x))) for x in itertools.product(*ways)]
    out["interaction"] = {"net valid images": {a: net(a) for a in CODED}, "anchor works well": point, **{k: next(iter(v)) if len(v) == 1 else "depends on the missing images" for k in cases[0] for v in [{c[k] for c in cases}]}}
    verdicts = {conclude(out["exact control"]["passes"], c["flow gains more"], c["flow better than generic"], c["random better than generic"], point) for c in cases}
    out["verdict"] = verdicts.pop() if len(verdicts) == 1 else "undecided, it depends on the missing images"
    out["possible verdicts"] = sorted({conclude(out["exact control"]["passes"], c["flow gains more"], c["flow better than generic"], c["random better than generic"], point) for c in cases})
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "pack", "score"))
    parser.add_argument("--plan", type=Path, default=clean_images.PLAN)
    parser.add_argument("--geometry", type=Path, default=EARLIER / "geometry.json")
    for name in ("weights", "text-encoder", "tokenizer", "vae", "base", "states", "zip", "labels", "key"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--rater", default="a")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--minutes", type=float, default=5.6, help="limit for the whole process, loading included")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda path: json.loads(path.read_text("utf-8"))  # noqa: E731
    plan, geometry = load(args.plan), load(args.geometry)
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    needed = {"run": ("base", "states", "weights", "text_encoder", "tokenizer", "vae"), "pack": ("zip",), "score": ("labels", "key")}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "run":
        return flow_images.run(args, plan, RUN_ID, jobs_of, {k: tuple(v) for k, v in geometry["known"].items()}, compare)
    if args.command == "pack":
        print(pack(args.out, args.zip, plan, geometry))
        return 0
    rows = [[json.loads(x) for x in (args.labels / f"rater-{args.rater}-pass-{k}.jsonl").read_text("utf-8").splitlines() if x] for k in (1, 2)]
    print(json.dumps(score(*rows, load(args.key), plan, geometry), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
