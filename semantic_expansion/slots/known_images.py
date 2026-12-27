"""Can the known difference between a named and a generic prompt set the kind from the image rows?

All arms draw with the generic text in steps 2 to 7. ``a`` and ``b`` add ``named - generic`` to the image rows behind block 7
or 10, computed again in every step on the same latents, timestep and model. At unit strength this equals a transplant of
the named image rows. ``c`` adds the difference of step 2 as one fixed tensor in all steps.

Order: ``run`` (checks, 24 images, measures), ``pack`` (with earlier references), ``score``.
Protocol: ``docs/experiments/krea2-known-difference.md``. Names are a diagnosis and no part of a runtime path.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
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
from semantic_expansion.slots import control_images, transfer, variation

RUN_ID = "krea2-known-difference.turbo"
PLAN = contract.ROOT / "experiments" / "known-difference.json"
RESULTS = contract.ROOT / "results"
ARMS = ("a", "b", "c")


class Reached(Exception):
    """The pass got as far as it is needed."""


class Tap:
    """Read the image rows behind blocks and change them behind one block."""

    def __init__(self, transformer, read: Sequence[int] = (), site: int | None = None, change=None, last: int | None = None):
        self.transformer, self.read, self.site, self.change, self.last = transformer, set(read), site, change, last
        self.rows: dict[int, torch.Tensor] = {}
        self.text: dict[int, torch.Tensor] = {}
        self.length = 0

    @contextlib.contextmanager
    def active(self):
        def lengths(_module, _args, kwargs):
            self.length = kwargs["encoder_hidden_states"].shape[1]

        def hook(index: int):
            def act(_module, _args, out):
                n = self.length
                if index == self.site:
                    out = torch.cat([out[:, :n], self.change(out[:, n:])], 1)
                if index in self.read:
                    self.rows[index], self.text[index] = out[0, n:], out[0, :n]
                if index == self.last:
                    raise Reached
                return out if index == self.site else None

            return act

        used = sorted(self.read | {x for x in (self.site, self.last) if x is not None})
        hooks = [self.transformer.register_forward_pre_hook(lengths, with_kwargs=True)] + [self.transformer.transformer_blocks[i].register_forward_hook(hook(i)) for i in used]
        try:
            yield self
        finally:
            for h in hooks:
                h.remove()


class Drawer:
    def __init__(self, sampler, plan: Mapping):
        self.sampler, self.plan, self.sigmas, self.first = sampler, plan, sampler.config.sigmas(), plan["first_step"]
        self.steps = range(self.first, len(self.sigmas) - 1)

    def text(self, prompt: str):
        return self.sampler.text.encode([prompt])

    def start(self, cond, seed: int) -> torch.Tensor:
        s = self.sampler
        return krea2.denoise(s.transformer, krea2.initial_noise([seed], s.config, s.dtype, s.device), self.sigmas[: self.first + 1], s.config, cond)

    def step(self, latents: torch.Tensor, i: int, cond, read: Sequence[int] = (), site: int | None = None, change=None, last: int | None = None):
        """Velocity, next latents and what the tap read. A pass that ends early has no velocity."""
        s, seen, after = self.sampler, [], None
        with Tap(s.transformer, read, site, change, last).active() as tap, contextlib.suppress(Reached):
            after = krea2.denoise(s.transformer, latents, self.sigmas[i : i + 2], s.config, cond, on_step=lambda _i, _t, v: seen.append(v[0].float().clone()))
        return (seen[0] if seen else None), after, tap


def replaced(rows: torch.Tensor):
    return lambda h: rows[None].to(h.dtype).expand_as(h)


def added(difference: torch.Tensor):
    return lambda h: (h.float() + difference).to(h.dtype)


# Measures. All reductions stay on the device until one list is read.


class Space:
    """The earlier subspace: leading right singular vectors of the generic image rows at the first active step."""

    def __init__(self, rows: torch.Tensor, name: str, plan: Mapping):
        n = plan["subspace"]["components"]
        self.sizes = [k for k in plan["subspace"]["sizes"] if k <= min(n, len(rows) - 1, rows.shape[1])]
        self.v, self.s = variation.basis(rows, n)
        self.r = variation.random_basis(self.v.shape[0], self.v.shape[1], name).to(self.v.device)

    def share(self, d: torch.Tensor) -> dict:
        """Part of the squared norm of ``d`` in the first columns, and how its feature covariance agrees with that of the earlier change."""
        total, square = d.square().sum(), (d @ d.T).norm()
        out = {}
        for name, columns in (("own", self.v), ("random", self.r)):
            energy = (d @ columns).square().sum(0)
            out[name] = [(energy.cumsum(0)[[k - 1 for k in self.sizes]] / total).tolist(), float((energy * self.s.square()).sum() / square / self.s.pow(4).sum().sqrt())]
        earlier = self.s.square().cumsum(0) / self.s.square().sum()
        return {"components": self.sizes, "own directions": out["own"][0], "random directions": out["random"][0], "earlier change": earlier[[k - 1 for k in self.sizes]].tolist(),
                "agreement of the covariance, own": out["own"][1], "agreement of the covariance, random": out["random"][1]}  # fmt: skip


def cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12)


def shape_of(d: torch.Tensor, generic: torch.Tensor, first: torch.Tensor, last: torch.Tensor) -> dict:
    centred, energy = d - d.mean(0), d.square().sum(1)
    top = energy.sort(descending=True).values[: max(1, len(d) // 10)].sum() / energy.sum()
    gram = centred @ centred.T
    rank = gram.diagonal().sum().square() / gram.square().sum()
    values = torch.stack([d.norm() / generic.norm(), d.norm() / (generic - generic.mean(0)).norm(), cos(d, first), cos(d, last), 1 - centred.square().sum() / d.square().sum(), top, energy.sum().square() / energy.square().sum() / len(d), rank, d.norm() / first.norm()])
    names = ("size against the states", "size against the centred states", "cosine to the first difference", "cosine to the previous difference", "share of the spatial mean", "share of the strongest tenth of the positions", "effective share of the positions", "effective rank of the varying part", "size against the first difference")
    return dict(zip(names, [round(x, 5) for x in values.tolist()]))


def progress(changed: torch.Tensor, plain: torch.Tensor, named: torch.Tensor) -> torch.Tensor:
    """How far a change goes toward the named result (1 is all of it), its size, and its cosine to the named change."""
    c, n = changed.float() - plain.float(), named.float() - plain.float()
    return torch.stack([(c * n).sum() / n.square().sum().clamp_min(1e-12), c.norm() / n.norm().clamp_min(1e-12), cos(c, n)])


def along(changed, plain, named, velocities, site: int) -> dict:
    """``progress`` behind every read block and in the velocity. All passes start from the same latents."""
    blocks = [b for b in sorted(plain.rows) if b >= site]
    table = torch.stack([progress(changed.rows[b], plain.rows[b], named.rows[b]) for b in blocks] + [progress(*velocities)]).tolist()
    keys = [f"block {b}" for b in blocks] + ["velocity"]
    v, p, n = velocities
    size = torch.stack([(v - p).norm() / p.norm(), (n - p).norm() / p.norm(), cos(v, p)]).tolist()
    return {"part of the named change": {k: round(r[0], 4) for k, r in zip(keys, table)}, "size against the named change": {k: round(r[1], 4) for k, r in zip(keys, table)}, "cosine to the named change": {k: round(r[2], 4) for k, r in zip(keys, table)},
            "velocity change": round(size[0], 4), "velocity change of the named text": round(size[1], 4), "cosine to the unmodified velocity": round(size[2], 4)}  # fmt: skip


# The run


class Kind:
    """The first active step of one kind: both sites, with the generic latents of its category."""

    def __init__(self, drawer: Drawer, name: str, category: Mapping, plan: Mapping):
        self.name, self.category, self.cond = name, category, drawer.text(plan["kinds"][name]["text"])
        i, read = drawer.first, plan["blocks"]
        plain = category["plain"]
        self.named_velocity, _, self.named = drawer.step(category["start"], i, self.cond, read)
        self.first: dict = {}
        self.checks: dict = {}
        self.difference: dict = {}
        for arm, site in plan["sites"].items():
            rows = self.named.rows[site]
            d = rows.float() - plain.rows[site].float()
            self.difference[site] = d
            v, after, tap = drawer.step(category["start"], i, category["cond"], read, site, replaced(rows))
            self.first[arm] = (v, after, along(tap, plain, self.named, (v, category["velocity"], self.named_velocity), site))
            self.checks[arm] = {
                "text rows at the site, largest change": float((tap.text[site].float() - plain.text[site].float()).abs().max()),
                "image rows at the site against the named ones": float((tap.rows[site].float() - rows.float()).abs().max()),
                "sum against the transplant": float(((plain.rows[site].float() + d).to(rows.dtype).float() - rows.float()).abs().max()),
            }


def fixed_site(shares: Sequence[float], plan: Mapping) -> int:
    rule = plan["fixed_site"]
    return rule["earlier"] if statistics.median(shares) >= rule["least_share"] else rule["later"]


def draw(drawer: Drawer, kind: Kind, arm: str, site: int, spaces: Mapping, plan: Mapping, measured: bool) -> tuple[torch.Tensor, list[dict]]:
    c, i = kind.category, drawer.first
    first = kind.difference[site]
    # In the first active step the fixed difference is the same as the computed one.
    _, latents, seen = kind.first["a" if site == plan["sites"]["a"] else "b"]
    rows = [{"step": i, **seen, "difference": shape_of(first, c["plain"].rows[site].float(), first, first), "subspace": spaces[site].share(first)}]
    last = first
    for i in list(drawer.steps)[1:]:
        row: dict = {"step": i}
        if measured:
            plain_v, _, plain = drawer.step(latents, i, c["cond"], plan["blocks"])
            named_v, _, named = drawer.step(latents, i, kind.cond, plan["blocks"])
        elif arm != "c":
            _, _, named = drawer.step(latents, i, kind.cond, [site], last=site)
        change = added(first) if arm == "c" else replaced(named.rows[site])
        v, after, tap = drawer.step(latents, i, c["cond"], plan["blocks"] if measured else (), site, change)
        if measured:
            d = named.rows[site].float() - plain.rows[site].float()
            row |= {**along(tap, plain, named, (v, plain_v, named_v), site), "difference": shape_of(d, plain.rows[site].float(), first, last), "subspace": spaces[site].share(d)}
            last = d
        rows.append(row)
        latents = after
    return latents, rows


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


def costs(passes: float, depth: int, plan: Mapping, steps: int, decode: float = 0.5) -> dict:
    """Seconds of one image behind the first active step, without and with all measures."""
    out = {arm: (steps * passes * (1 + (0 if arm == "c" else (plan["sites"][arm] + 1) / depth)) + decode, steps * passes * 3.1 + decode) for arm in ARMS}
    return out


def images(sampler, plan: Mapping, run_dir: Path, budget, log, write) -> int:
    drawer, sites = Drawer(sampler, plan), list(plan["sites"].values())
    categories: dict = {}
    spaces: dict = {}
    for name, about in plan["categories"].items():
        cond = drawer.text(about["prompt"])
        start = drawer.start(cond, about["seed"])
        velocity, _, plain = drawer.step(start, drawer.first, cond, plan["blocks"])
        categories[name] = {"cond": cond, "start": start, "velocity": velocity, "plain": plain, "seed": about["seed"]}
        spaces[name] = {s: Space(plain.rows[s].float(), name, plan) for s in sites}
    log("generic states ready")
    began = time.monotonic()
    kinds = {n: Kind(drawer, n, categories[a["category"]], plan) for n, a in plan["kinds"].items()}
    own = next(iter(categories.values()))
    zero, _, _ = drawer.step(own["start"], drawer.first, own["cond"], (), sites[0], replaced(own["plain"].rows[sites[0]]))
    per_pass = (time.monotonic() - began) / (3 * len(kinds) + 1)
    shares = {n: k.first["a"][2]["part of the named change"]["velocity"] for n, k in kinds.items()}
    site = fixed_site(list(shares.values()), plan)
    checks = {"own generic rows put back, largest difference of the velocity": float((zero - own["velocity"]).abs().max()), "kinds": {n: k.checks for n, k in kinds.items()}, "share of the named velocity change behind the earlier site": shares, "median": statistics.median(shares.values()), "fixed difference behind block": site, "seconds of one pass": round(per_pass, 3)}
    wrong = [n for n, k in kinds.items() if any(c["text rows at the site, largest change"] > 0 or c["image rows at the site against the named ones"] > 0 for c in k.checks.values())]
    if checks["own generic rows put back, largest difference of the velocity"] > 0 or wrong:
        write("checks.json", {**checks, "stop": f"the transplant is not exact {wrong}"})
        log("stopped: the transplant is not exact")
        return 1
    write("checks.json", checks)
    log("first step ready")

    todo = [(n, arm) for n in kinds for arm in ARMS]
    cost = costs(per_pass, len(sampler.transformer.transformer_blocks), plan, len(drawer.steps) - 1)
    measures: dict = {}
    for at, (name, arm) in enumerate(todo):
        rest = [x for _, x in todo[at + 1 :]]
        left = budget.end - budget.started - budget.elapsed() - budget.reserve
        if left < 1.1 * cost[arm][0]:
            log(f"stopped after {at} of {len(todo)} images: the time limit is near")
            break
        # Images come first. Then the measures of the computed differences, then those of the fixed one.
        later = sum(cost[x][0 if arm != "c" or x == "c" else 1] for x in rest)
        measured = left >= 1.05 * (cost[arm][1] + later)
        began, kind = time.monotonic(), kinds[name]
        s, key = plan["sites"].get(arm, site), f"{name}.{arm}"
        latents, measures[key] = draw(drawer, kind, arm, s, spaces[plan["kinds"][name]["category"]], plan, measured)
        seed, ok = kind.category["seed"], bool(latents.isfinite().all())
        row = {"schema_version": "1.0", "image_id": f"{RUN_ID}.{key}.s{seed}", "run_id": RUN_ID, "prompt_id": key, "seed": seed, "status": "ok" if ok else "failed", "failure": None if ok else "non-finite output",
               "path": None, "sha256": None, "batch_id": f"batch.{key}", "batch_size": 1, "batch_index": 0, "wall_time_s": 0.0}  # fmt: skip
        if ok:
            path = Path("images") / f"{key}.png"
            sampler.decoder.decode(latents, sampler.config)[0].save(run_dir / path, compress_level=1)
            row |= {"path": path.as_posix(), "sha256": hashlib.sha256((run_dir / path).read_bytes()).hexdigest()}
        row["wall_time_s"] = round(time.monotonic() - began, 4)
        records.append("image", run_dir / "images.jsonl", [row])
        write("measures.json", measures)
        log(f"images: {at + 1} of {len(todo)}, {'all' if measured else 'few'} measures, {budget.elapsed() / 60:.2f} min in total")
    if str(sampler.device).startswith("cuda"):
        write("memory.json", {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    log(f"done: {len(measures)} images")
    return 0


# Blind copies


def references(plan: Mapping) -> dict[str, tuple[str, str, int, str]]:
    """Key of each earlier image: source folder, prompt id, seed and prompt."""
    seed = lambda a: plan["categories"][a["category"]]["seed"]
    out = {f"generic.{c}": (*a["generic"], a["seed"], a["prompt"]) for c, a in plan["categories"].items()}
    for n, a in plan["kinds"].items():
        for kind in ("named", "late text"):
            if kind in a:
                out[f"{n}.{kind.replace(' ', '-')}"] = (*a[kind], seed(a), plan["categories"][a["category"]]["prompt"])
    return out


def pack(runs: Path, target: Path, plan: Mapping, size: int = 768) -> str:
    """The new images and the earlier references, shuffled and renamed. ``runs`` holds the folders of all runs."""
    run_dir = runs / RUN_ID
    rows = [(run_dir / r["path"], r["sha256"], r["prompt_id"]) for r in records.load("image", run_dir / "images.jsonl") if r["path"]]
    prompts = {k: plan["categories"][plan["kinds"][k.partition(".")[0]]["category"]]["prompt"] for _, _, k in rows}
    for key, (source, prompt_id, seed, prompt) in references(plan).items():
        r = next(r for r in records.load("image", RESULTS / source / "images.jsonl") if r["prompt_id"] == prompt_id and r["seed"] == seed)
        here = [f for f in runs.glob(f"**/{Path(r['path']).name}") if hashlib.sha256(f.read_bytes()).hexdigest() == r["sha256"]]
        if not here:
            raise FileNotFoundError(f"no file with the recorded hash for {r['image_id']}")
        rows.append((here[0], r["sha256"], key))
        prompts[key] = prompt
    same = {a["prompt"]: f"generic.{c}" for c, a in plan["categories"].items()}
    return control_images.blind(rows, run_dir, target, plan["evaluation"]["image_seeds"][0], prompts, size, same)


# Result


def verdict(hits: int, valid: int, plan: Mapping) -> str:
    if valid < 5:
        return "undecided, too few valid references"
    return "works" if hits >= plan["limits"]["works"] * valid else "fails" if hits <= plan["limits"]["fails"] * valid else "partial"


def score(told: Sequence[Mapping], beside: Sequence[Mapping], key: Mapping, plan: Mapping) -> dict:
    """``told``: every image against every target of its category. ``beside``: against the generic image of the same noise."""
    at = {w["prompt_id"]: i for i, w in key["images"].items()}
    seen, look = {(r["image_id"], r["target"]): r for r in told}, {r["image_id"]: r for r in beside}
    paths = ("generic", "named", "late-text", *ARMS)
    out: dict = {"kinds": {}}
    for name, a in plan["kinds"].items():
        entry = {}
        for p in paths:
            image = at.get(f"generic.{a['category']}" if p == "generic" else f"{name}.{p}")
            if image:
                r = seen[image, a["target"]]
                others = [t["target"] for t in plan["kinds"].values() if t["category"] == a["category"] and t["target"] != a["target"] and seen[image, t["target"]]["recognizable"] == "yes"]
                entry[p] = {**{k: r[k] for k in ("recognizable", "morphology", "hybrid", "default_present", "quality")}, "another target": others, **{k: look[image][k] for k in ("composition", "background", "style", "count") if image in look}}
        entry["eligible"] = entry["named"]["recognizable"] == "yes" and entry["generic"]["recognizable"] == "no"
        out["kinds"][name] = entry
    good = [n for n, e in out["kinds"].items() if e["eligible"]]
    out["eligible"] = good
    for p in paths:
        rows = {n: e[p] for n, e in out["kinds"].items() if p in e}
        hit = [n for n, r in rows.items() if r["recognizable"] == "yes"]
        out.setdefault("arms", {})[p] = {
            "images": len(rows), "target recognizable": len(hit), "partly": sum(r["recognizable"] == "partly" for r in rows.values()), "of eligible kinds": [sum(n in good for n in hit), sum(n in good for n in rows)],
            "correct form": sum(r["morphology"] == "correct" for r in rows.values()), "hybrid": sum(r["hybrid"] for r in rows.values()), "default still present": sum(r["default_present"] == "yes" for r in rows.values()), "good quality": sum(r["quality"] == "good" for r in rows.values()),
            **{k: dict(Counter(r[k] for r in rows.values() if k in r)) for k in ("composition", "background", "style", "count")},
        }  # fmt: skip
    out["verdict"] = {arm: verdict(*out["arms"][arm]["of eligible kinds"], plan) for arm in ARMS}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "pack", "score"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    for name in ("weights", "text-encoder", "tokenizer", "vae", "zip", "told", "beside", "key"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--minutes", type=float, default=5.4, help="limit for the whole process, loading included")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda path: json.loads(path.read_text("utf-8"))
    lines = lambda path: [json.loads(x) for x in path.read_text("utf-8").splitlines() if x]
    plan = load(args.plan)
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    needed = {"run": ("weights", "text_encoder", "tokenizer", "vae"), "pack": ("zip",), "score": ("told", "beside", "key")}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "run":
        return run(args, plan)
    if args.command == "pack":
        print(pack(args.out, args.zip, plan))
        return 0
    print(json.dumps(score(lines(args.told), lines(args.beside), load(args.key), plan), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
