"""For which unseen names does Krea 2 Turbo draw the kind from a rebuilt state?

Twenty names of five categories, each with its exact states and the states that the closed-form rule writes from 512
values. Two controls with the plants of ``rebuilt``: the trained constructor with its own closing rows, and exact states
with a doubled first token.

Order: ``select`` (fixed rule, no GPU), ``prepare`` (geometry of the states, no GPU), ``run`` (images, with its own time
limit), ``pack`` of ``rebuilt`` with this run, ``pairs`` (after the first labels), ``score``.
Protocol: ``docs/experiments/krea2-rebuilt-states-wide.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, generate, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import alignment, learned_feedback, loop, rebuilt, selection, train, transfer, widths

RUN_ID = "krea2-rebuilt-states-wide.turbo"
PLAN = contract.ROOT / "experiments" / "rebuilt-states-wide.json"
MEASURED = contract.ROOT / "results" / "krea2-constructor-widths" / "closed.json.gz"
ARMS = ("exact", "rule-512")
BANDS = (0.0, 0.55, 0.75, 0.85, 1.01)
LIMIT = 0.75  # candidate from three plants, fixed before the images
MAIN = 512


# Selection


def band(ratio: float) -> int:
    return next(i for i in range(len(BANDS) - 1) if BANDS[i] <= ratio < BANDS[i + 1])


def unseen(rows: Sequence[Mapping]) -> list[Mapping]:
    return [r for r in rows if r["width"] == "512" and r["part"] in ("near names", "far names")]


def usable(rows: Sequence[Mapping], domains: Mapping[str, Sequence[int]]) -> dict[int, list[list[Mapping]]]:
    """The names of every listed category in each band of the ratio. A category without a name in every band is left out."""
    listed, found = {c for own in domains.values() for c in own}, defaultdict(lambda: [[] for _ in BANDS[1:]])
    for r in unseen(rows):
        if r["category"] in listed:
            found[r["category"]][band(r["ratio"])].append(r)
    return {c: x for c, x in sorted(found.items()) if all(x)}


def select(rows: Sequence[Mapping], domains: Mapping[str, Sequence[int]]) -> dict:
    """Three near and two far categories of five domains, with one name for each band. The first draw that fits is taken.

    Long names have high ratios. A draw therefore needs at least three names of three or more tokens below ``LIMIT``.
    """
    ready, where = usable(rows, domains), {c: d for d, own in domains.items() for c in own}
    for draw in range(10_000):
        order = lambda *item, draw=draw: hashlib.sha256(f"krea2-rebuilt-states-wide:{draw}:{':'.join(map(str, item))}".encode()).hexdigest()  # noqa: E731
        taken: dict[str, int] = {}
        need = {"near names": 3, "far names": 2}
        for c in sorted(ready, key=lambda c: order("category", c)):
            part = ready[c][0][0]["part"]
            if need[part] and where[c] not in taken:
                taken[where[c]], need[part] = c, need[part] - 1
        names = [min(own, key=lambda r: order("name", r["category"], r["name"])) for c in taken.values() for own in ready[c]]
        if not any(need.values()) and sum(r["tokens"] >= 3 and r["ratio"] < LIMIT for r in names) >= 3 and len({r["name"] for r in names}) == len(names):
            share = lambda pool: [round(n / len(pool), 4) for _, n in sorted(Counter(band(r["ratio"]) for r in pool).items())]  # noqa: E731
            return {"draw": draw, "categories": {str(c): {"domain": d, "part": ready[c][0][0]["part"], "prompt": ready[c][0][0]["prompt"]} for d, c in taken.items()},
                    "names": [{"id": r["name"].replace(" ", "-"), "name": r["name"], "category": r["category"], "tokens": r["tokens"], "ratio": r["ratio"], "nearest": r["nearest"]} for r in names],
                    "band shares": {"all unseen names": share(unseen(rows)), "usable categories": share([r for x in ready.values() for own in x for r in own])}}  # fmt: skip
    raise ValueError("no draw fits")


# States


def states_of(base: Path, folder: Path, plan: Mapping) -> tuple[learned_feedback.States, dict[str, dict[str, torch.Tensor]]]:
    """Exact and rebuilt rows of every selected name on the scale of the image model."""
    s, saved = learned_feedback.load_states(base / "states.pt"), torch.load(folder / "closed-form-states.pt", weights_only=True, map_location="cpu")
    known, out = {k for k, u in zip(s.keys, s.used.tolist()) if u}, {}
    for n in plan["names"]:
        prompt = plan["categories"][str(n["category"])]["prompt"]
        at = [i for i, (k, p) in enumerate(zip(saved["names"], saved["prompts"])) if k == n["name"] and p == prompt]
        if len(at) != 1 or n["name"] in known:
            raise ValueError(f"{n['name']!r} is not exactly one unseen name of its prompt")
        exact, made = (saved["states"][k][at[0]].float() for k in ("exact", "512"))
        if exact.shape != made.shape or len(exact) != n["tokens"]:
            raise ValueError(f"{n['name']!r} has other rows than in the plan")
        out[n["id"]] = {"exact": exact, "rule-512": made}
    return s, out


@torch.no_grad()
def geometry(s: learned_feedback.States, bank: learned_feedback.Bank, states: Mapping[str, Mapping[str, torch.Tensor]], plan: Mapping) -> dict:
    """The forecasts of every rebuilt state, before any image."""
    real = torch.arange(s.states.shape[1]) < s.counts[:, None]
    _, directions = torch.linalg.eigh(torch.cov(s.states[real].float().T))
    directions = directions[:, -MAIN:]
    out = {}
    for n in plan["names"]:
        raw, right = states[n["id"]]["rule-512"], states[n["id"]]["exact"]
        x, exact = (raw - s.mean) / s.std, (right - s.mean) / s.std
        found, off = bank.read(x[None]), x - exact
        nearest = s.keys[int(found["kind"])]
        out[n["id"]] = {
            "nearest": nearest, "nearest is right": nearest == n["name"], "ratio": round(float(found["distance"] / found["other"]), 4),
            "distance": round(float(alignment.token_cost(x, exact).diagonal().mean()), 4), "relative error": round(float((raw - right).norm() / right.norm()), 4),
            "error in main directions": round(float((off @ directions).norm() / (exact @ directions).norm()), 4), "tokens": n["tokens"],
        }  # fmt: skip
    return out


def count_forecast(s: learned_feedback.States, inputs: torch.Tensor, plan: Mapping, ridge: float = 1e-2) -> dict:
    """Can the number of tokens be read from the 512 values? A linear rule, fitted on trained names only."""
    x, most = selection.unit(inputs.float()), int(s.counts.max())
    own = s.used.nonzero()[:, 0]
    a = torch.cat([x[own], torch.ones(len(own), 1)], 1)
    target = torch.nn.functional.one_hot(s.counts[own], most + 1).float()
    w = torch.linalg.solve(a.T @ a + ridge * a.square().sum(0).mean() * torch.eye(a.shape[1]), a.T @ target)
    guess = (torch.cat([x, torch.ones(len(x), 1)], 1) @ w).argmax(1)
    known = {k for k, u in zip(s.keys, s.used.tolist()) if u}
    out: dict = {}
    for split in ("near", "far"):
        rows = torch.tensor([i for i, c in enumerate(s.category.tolist()) if s.entries[c].split == split and s.keys[i] not in known], dtype=torch.long)
        off = (guess - s.counts)[rows]
        usual = int(s.counts[own].mode().values)
        out[split] = {"names": len(rows), "right": round(float((off == 0).float().mean()), 4), "off by one at most": round(float((off.abs() <= 1).float().mean()), 4), "right with the most frequent count": round(float((s.counts[rows] == usual).float().mean()), 4)}
    at = {(k, s.entries[c].prompt): i for i, (k, c) in enumerate(zip(s.keys, s.category.tolist()))}
    out["names"] = {n["id"]: int(guess[at[n["name"], plan["categories"][str(n["category"])]["prompt"]]]) for n in plan["names"]}
    return out


# Images


def draw(sampler, jobs: Sequence[Mapping], run_dir: Path, budget, log: Callable[[str], None], run_id: str = RUN_ID) -> int:
    """One batch for each job. A job holds the prompt, the seed and its arms with their rows and, if given, closing rows. ``hidden``: the start of the prompt whose rows are masked behind the encoder. ``span``: the same for words behind a given start. ``around``: opens a context for the drawing from the sampler."""
    (run_dir / "images").mkdir(parents=True, exist_ok=True)
    total, done, tail = sum(len(j["arms"]) for j in jobs), 0, sampler.text.prompt_template_encode_num_suffix_tokens
    for job in jobs:
        if not budget.allows_batch():
            log(f"stopped after {done} of {total} images: the time limit is near")
            break
        began, names, seed = time.monotonic(), list(job["arms"]), job["seed"]
        noise = krea2.initial_noise([seed], sampler.config, sampler.dtype, sampler.device).repeat(len(names), 1, 1)
        with contextlib.ExitStack() as hooks:
            if job["arms"][names[0]] is None:
                cond = sampler.text.encode([job["prompt"]])
                if job.get("span"):
                    cond = rebuilt.without(cond, rebuilt.span(sampler.text, job["prompt"], *job["span"]))
                if job.get("hidden"):
                    cond, _ = rebuilt.hidden(sampler.text, cond, job["hidden"])
            else:
                cond, rows = rebuilt.conditions(sampler.text, job["prompt"], [x for x, _ in job["arms"].values()])
                hooks.enter_context(rebuilt.placed(sampler.transformer, [x for x, _ in job["arms"].values()], rows))
                if any(end is not None for _, end in job["arms"].values()):
                    last = cond.mask.shape[1]
                    empty = torch.zeros(0, cond.embeds.shape[-1])
                    ends = [empty if end is None else end for _, end in job["arms"].values()]
                    if any(len(e) not in (0, tail) for e in ends):
                        raise ValueError("a state needs one closing row for each closing token")
                    hooks.enter_context(rebuilt.placed(sampler.transformer, ends, [slice(last - len(e), last) for e in ends]))
            if job.get("around"):
                hooks.enter_context(job["around"](sampler))
            latents = krea2.denoise(sampler.transformer, noise, sampler.config.sigmas(), sampler.config, cond)
        finite, images = latents.isfinite().flatten(1).all(1).tolist(), sampler.decoder.decode(latents.nan_to_num(), sampler.config)
        found = []
        for i, (key, image, ok) in enumerate(zip(names, images, finite)):
            row = {"schema_version": "1.0", "image_id": f"{run_id}.{key}.s{seed}", "run_id": run_id, "prompt_id": key, "seed": seed, "status": "ok" if ok else "failed", "failure": None if ok else "non-finite output",
                   "path": None, "sha256": None, "batch_id": f"batch.{names[0]}.s{seed}", "batch_size": len(names), "batch_index": i, "wall_time_s": round(time.monotonic() - began, 4)}  # fmt: skip
            if ok:
                path = Path("images") / f"{key}.s{seed}.png"
                image.save(run_dir / path)
                row |= {"path": path.as_posix(), "sha256": hashlib.sha256((run_dir / path).read_bytes()).hexdigest()}
            found.append(row)
        records.append("image", run_dir / "images.jsonl", found)
        done += len(names)
        budget.note(time.monotonic() - began)
        log(f"images: {done} of {total}, {budget.elapsed() / 60:.1f} min in total")
    return done


def jobs_of(plan: Mapping, states: Mapping, controls: Mapping[str, tuple]) -> list[dict]:
    """The controls first, then every category: its generic image, then two names with both arms in each batch."""
    out = [{"prompt": plan["controls"]["prompt"], "seed": seed, "arms": dict(controls)} for seed in plan["controls"]["seeds"]]
    for c, about in plan["categories"].items():
        own = [n["id"] for n in plan["names"] if str(n["category"]) == c]
        out.append({"prompt": about["prompt"], "seed": plan["seed"], "arms": {f"generic-{c}": None}})
        out += [{"prompt": about["prompt"], "seed": plan["seed"], "arms": {f"{n}.{a}": (states[n][a], None) for n in own[k : k + 2] for a in ARMS}} for k in range(0, len(own), 2)]
    return out


@torch.no_grad()
def control_states(encoder: train.Encoder, base: Path, folder: Path, plan: Mapping) -> tuple[dict[str, tuple], dict]:
    """Constructor rows with the closing rows that the second pass gives after them, and exact rows with a doubled first token."""
    about = plan["controls"]
    s, rows, places = rebuilt.stored(base, folder, about)
    second = loop.SecondPass(encoder, s.mean, s.std)
    module = rebuilt.constructor(second, s, folder)
    given = torch.load(folder / "inputs.pt", weights_only=True, map_location="cpu")["512"][list(places.values())].float()
    texts = [f"{about['prompt']},"] * len(places)
    made, after = second(texts, module(selection.unit(given).to(second.device), second=second, prompts=second.read(texts)))
    natural = lambda x: (x * second.std + second.mean).float().cpu()  # noqa: E731
    out = {f"{p}.constructor-closing": (natural(x), natural(e)) for p, x, e in zip(places, made, after)}
    out |= {f"{p}.exact-doubled": (rows[p]["exact"][[0, *range(len(rows[p]["exact"]))]], None) for p in about["doubled"]}
    return out, {"constructor rows": {p: x for p, x in zip(places, natural(made))}}


def run(args, plan: Mapping) -> int:
    from semantic_expansion.baseline import ARMS as MODELS
    from semantic_expansion.baseline import Krea2Sampler

    budget, run_dir = transfer.Budget(args.minutes), args.out / RUN_ID
    if run_dir.exists():
        raise FileExistsError(f"{run_dir.name} exists; one run is allowed")
    run_dir.mkdir(parents=True)
    timing: dict = {}

    def log(text: str) -> None:
        print(text, flush=True)
        (run_dir / "progress.txt").write_text(text + "\n")
        timing[text] = round(budget.elapsed(), 1)
        write("timing.json", timing)

    write = lambda name, data: (run_dir / name).write_text(json.dumps(data, indent=1) + "\n")  # noqa: E731
    s, states = states_of(args.base, args.widths, plan)
    sampler = Krea2Sampler(MODELS["turbo-native"], {"turbo": str(args.weights)}, str(args.text_encoder), str(args.tokenizer), str(args.vae), device=args.device)
    log("loaded")
    write("manifest.json", records.validate("run_manifest", {**sampler.manifest(RUN_ID, plan["evaluation"]["image_seeds"], contract.ROOT), "experiment_id": "krea2-rebuilt-states-wide"}))
    encoder = train.Encoder(sampler.text, sampler.transformer.text_fusion)
    second = loop.SecondPass(encoder, s.mean, s.std)
    at = {(k, s.entries[c].prompt): i for i, (k, c) in enumerate(zip(s.keys, s.category.tolist()))}
    prompts = [plan["categories"][str(n["category"])]["prompt"] for n in plan["names"]]
    read, counts, _ = second.names([f"{p}," for p in prompts], [s.names[at[n["name"], p]] for n, p in zip(plan["names"], prompts)])
    again = {n["id"]: (x[:k] * second.std + second.mean).float().cpu() for n, x, k in zip(plan["names"], read, counts.tolist())}
    checks = {k: round(float((again[k] - x["exact"]).norm() / x["exact"].norm()), 5) for k, x in states.items()}
    write("read-again.json", checks)
    controls, _ = control_states(encoder, args.base, args.widths, plan)
    torch.save({"names": states, "controls": {k: [x for x in v if x is not None] for k, v in controls.items()}}, run_dir / "states.pt")
    if max(checks.values()) > 0.05:
        log("stopped: the encoder does not give the stored states again")
        return 1
    log("states ready")
    done = draw(sampler, jobs_of(plan, states, controls), run_dir, budget, log)
    if args.device == "cuda":
        write("memory.json", {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    log(f"done: {done} images")
    return 0


# Result


def pairs(key: Mapping, plan: Mapping) -> dict[str, str]:
    """The generic image of the same category for every image, for the second pass. It says nothing about the arm."""
    of = {n["id"]: str(n["category"]) for n in plan["names"]}
    generic = {w["prompt_id"].removeprefix("generic-"): i for i, w in key["images"].items() if w["prompt_id"].startswith("generic-")}
    found = {i: generic.get(of.get(w["prompt_id"].partition(".")[0], "")) for i, w in key["images"].items()}
    return {i: g for i, g in sorted(found.items()) if g}


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    return [round((p + z * z / (2 * n) - half) / d, 3), round((p + z * z / (2 * n) + half) / d, 3)]


def rate(hits: Sequence[bool]) -> dict:
    k, n = sum(hits), len(hits)
    return {"right": k, "of": n, "share": round(k / n, 3) if n else None, "interval": wilson(k, n)}


def weighted(rows: Sequence[Mapping], shares: Sequence[float], hit: str, draws: int = 5000) -> dict | None:
    """Rate of a population with the given shares of the bands. The interval draws names again inside each band."""
    own = [[bool(r[hit]) for r in rows if r["band"] == b] for b in range(len(shares))]
    if not all(own):
        return None
    g, value = random.Random(0), lambda x: sum(w * sum(v) / len(v) for w, v in zip(shares, x)) / sum(shares)
    drawn = sorted(value([g.choices(v, k=len(v)) for v in own]) for _ in range(draws))
    return {"share": round(value(own), 3), "interval": [round(drawn[int(q * draws)], 3) for q in (0.025, 0.975)]}


def forecast(values: Sequence[float], hits: Sequence[bool], draws: int = 20000) -> dict | None:
    """Chance that a success has a *lower* value than a failure, with a two-sided permutation test."""
    good, bad = [v for v, h in zip(values, hits) if h], [v for v, h in zip(values, hits) if not h]
    if not good or not bad:
        return None
    area = lambda a, b: sum((x < y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))  # noqa: E731
    found, pool, g, more = area(good, bad), list(values), random.Random(0), 0
    for _ in range(draws):
        g.shuffle(pool)
        more += abs(area(pool[: len(good)], pool[len(good) :]) - 0.5) >= abs(found - 0.5) - 1e-12
    return {"area": round(found, 3), "p": round((more + 1) / (draws + 1), 4)}


def fisher(a: int, b: int, c: int, d: int) -> float:
    """One-sided exact test: is the success of the first row ``a`` of ``a + b`` higher than ``c`` of ``c + d``?"""
    from math import comb

    rows, first, total = a + b, a + c, a + b + c + d
    return round(sum(comb(rows, k) * comb(total - rows, first - k) for k in range(a, min(rows, first) + 1)) / comb(total, first), 4)


FORECASTS = ("ratio", "distance", "relative error", "error in main directions", "tokens")


def score(labels: Sequence[Mapping], key: Mapping, plan: Mapping, shapes: Mapping[str, Mapping]) -> dict:
    """Join blind labels, key and the geometry that was written before the images."""
    where = {(w["prompt_id"], w["seed"]): i for i, w in key["images"].items()}
    by, seed = {r["image_id"]: r for r in labels}, plan["seed"]
    out: dict = {}
    for level, fields in (("confirmed", ("confirmed",)), ("with probable", ("confirmed", "probable"))):
        has = lambda image, target, fields=fields: any(target in by[image][f] for f in fields)  # noqa: E731
        rows = []
        for n in plan["names"]:
            seen = {a: where.get((f"{n['id']}.{a}", seed)) for a in ARMS}
            if None in seen.values():
                continue
            row = {"id": n["id"], "category": n["category"], "domain": plan["categories"][str(n["category"])]["domain"], "band": band(n["ratio"]), **shapes[n["id"]]}
            row |= {a: has(i, n["id"]) for a, i in seen.items()}
            generic = where.get((f"generic-{n['category']}", seed))
            row["generic"] = has(generic, n["id"]) if generic else None
            row["below"] = row["nearest is right"] and row["ratio"] <= LIMIT
            rows.append(row)
        drawn = [r for r in rows if r["exact"]]
        informative = [r for r in drawn if not r["generic"]]
        part = {
            "names": rows, "exact": rate([r["exact"] for r in rows]), "rule, unconditional": rate([r["rule-512"] for r in rows]), "rule, where exact works": rate([r["rule-512"] for r in drawn]),
            "rule, where exact works and generic does not": rate([r["rule-512"] for r in informative]), "generic": rate([bool(r["generic"]) for r in rows]),
            "pairs": dict(Counter(f"exact {'yes' if r['exact'] else 'no'}, rule {'yes' if r['rule-512'] else 'no'}" for r in rows)),
            "by band": {str(b): {"rule": rate([r["rule-512"] for r in rows if r["band"] == b]), "rule, where exact works": rate([r["rule-512"] for r in drawn if r["band"] == b])} for b in range(len(BANDS) - 1)},
            "weighted": {k: {"exact": weighted(rows, w, "exact"), "rule": weighted(rows, w, "rule-512"), "rule, where exact works": weighted(drawn, w, "rule-512")} for k, w in plan["band shares"].items()},
        }  # fmt: skip
        hits = [r["rule-512"] for r in drawn]
        part["forecasts"] = {k: forecast([r[k] for r in drawn], hits) for k in FORECASTS} | {"nearest is right": forecast([-float(r["nearest is right"]) for r in drawn], hits)}
        low, high = [r["rule-512"] for r in drawn if r["below"]], [r["rule-512"] for r in drawn if not r["below"]]
        part["limit"] = {"below": rate(low), "above": rate(high), "p, one-sided": fisher(sum(low), len(low) - sum(low), sum(high), len(high) - sum(high)) if low and high else None}
        part["limit by category"] = {str(c): {k: rate([r["rule-512"] for r in drawn if r["category"] == c and r["below"] == b]) for k, b in (("below", True), ("above", False))} for c in dict.fromkeys(r["category"] for r in rows)}
        part["by domain"] = {d: {a: rate([r[a] for r in rows if r["domain"] == d]) for a in ARMS} for d in dict.fromkeys(r["domain"] for r in rows)}
        part["controls"] = {arm: {p: [has(where[f"{p}.{arm}", s], p) for s in plan["controls"]["seeds"] if (f"{p}.{arm}", s) in where] for p in names} for arm, names in (("constructor-closing", plan["controls"]["plants"]), ("exact-doubled", plan["controls"]["doubled"]))}
        out[level] = part
    arm_of = lambda i: "generic" if key["images"][i]["prompt_id"].startswith("generic-") else key["images"][i]["prompt_id"].partition(".")[2]  # noqa: E731
    out["other values"] = {}
    for field in ("identity", "morphology", "hybrid", "invented", "quality", "scene_kept"):
        table = defaultdict(Counter)
        for i, r in by.items():
            if field in r:
                table[arm_of(i)][str(r[field])] += 1
        out["other values"][field] = {k: dict(v) for k, v in table.items()}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("select", "prepare", "run", "pack", "pairs", "score"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    for name in ("weights", "text-encoder", "tokenizer", "vae", "base", "widths", "zip", "labels", "key", "geometry"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--minutes", type=float, default=11, help="limit for the whole process, loading included")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text("utf-8"))
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    stored, models = ("base", "widths"), ("weights", "text_encoder", "tokenizer", "vae")
    needed = {"select": (), "prepare": (*stored, *models), "run": (*stored, *models), "pack": ("zip",), "pairs": ("key",), "score": ("labels", "key", "geometry")}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    load = lambda path: json.loads(path.read_text("utf-8"))  # noqa: E731
    if args.command == "select":
        with gzip.open(MEASURED, "rt") as file:
            print(json.dumps(select(json.load(file), plan["domains"]), indent=1))
    elif args.command == "prepare":
        s, states = states_of(args.base, args.widths, plan)
        rebuilt.stored(args.base, args.widths, plan["controls"])
        inputs = torch.load(args.widths / "inputs.pt", weights_only=True, map_location="cpu")["512"]
        hashes = {n: krea2.sha256_file(f) for n in ("weights", "text_encoder", "vae") for f in krea2.resolve_weight_files(getattr(args, n))}
        print(json.dumps({"code": generate.code_state(contract.ROOT), "names": geometry(s, widths.bank_of(s, torch.device("cpu"), args.base / "bank.pt"), states, plan), "token count from 512 values": count_forecast(s, inputs, plan), "sha256": hashes}, indent=1))
    elif args.command == "run":
        return run(args, plan)
    elif args.command == "pack":
        print(transfer.pack(args.out / RUN_ID, args.zip))
    elif args.command == "pairs":
        print(json.dumps(pairs(load(args.key), plan), indent=1))
    else:
        labels = [json.loads(line) for line in args.labels.read_text("utf-8").splitlines() if line]
        print(json.dumps(score(labels, load(args.key), plan, load(args.geometry)["names"]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
