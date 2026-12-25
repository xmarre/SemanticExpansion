"""Where does an exact kind get lost between its name and the image?

Eight kinds of the earlier image test, under the same prompts, image seed and settings. Three paths:

- ``named``: the full text ``<prompt>, <name>``.
- ``stored``: the exact stored states of the name behind ``<prompt>,``, closing rows from the prompt alone.
- ``reader``: four rows from the exact code. These images exist already.

Order: ``run`` (tensors of the three paths, then 16 images), ``pack`` (with the earlier images of reader and generic
prompt), ``score``. Protocol: ``docs/experiments/krea2-control-images.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import secrets
import sys
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import clean_images, flow_images, rebuilt

RUN_ID = "krea2-control-images.turbo"
PLAN = contract.ROOT / "experiments" / "control-images.json"
EARLIER = contract.ROOT / "results" / "krea2-clean-images"
PATHS = ("named", "stored", "reader")


def pairs(plan: Mapping) -> list[tuple[str, int, str, str]]:
    """Category, index, prompt and name of every kind."""
    return [(c, i, a["prompt"], n) for c, a in plan["categories"].items() for i, n in enumerate(a["exact"])]


def jobs_of(plan: Mapping, states: Mapping[str, torch.Tensor]) -> list[dict]:
    seed, out = plan["evaluation"]["image_seeds"][0], []
    for c, about in plan["categories"].items():
        out += [{"prompt": f"{about['prompt']}, {n}", "seed": seed, "arms": {f"{c}.named-{i}": None}} for i, n in enumerate(about["exact"])]
        out.append({"prompt": about["prompt"], "seed": seed, "arms": {f"{c}.stored-{i}": (states[f"{c}.stored-{i}"], None) for i in range(len(about["exact"]))}})
    return out


# Tensors


def far(a: torch.Tensor, b: torch.Tensor) -> float:
    """Length of the difference against the length of ``b``."""
    a, b = a.float(), b.float()
    return round(float((a - b).norm() / b.norm().clamp_min(1e-12)), 5)


@torch.no_grad()
def compare(sampler, s, states: Mapping[str, torch.Tensor], plan: Mapping) -> dict:
    """Tokens, masks and rows of the three paths, behind the projector and behind the refiner, and the first velocity."""
    text, transformer, seed = sampler.text, sampler.transformer, plan["evaluation"]["image_seeds"][0]
    tail, start = text.prompt_template_encode_num_suffix_tokens, len(text.tokenizer(text.PREFIX).input_ids)
    ids = lambda t: list(text.tokenizer(text.PREFIX + t).input_ids)[start:]  # noqa: E731
    words = getattr(text.tokenizer, "convert_ids_to_tokens", list)
    noise = krea2.initial_noise([seed], sampler.config, sampler.dtype, sampler.device)
    kept: list[torch.Tensor] = []

    def look(cond, rows=None, placed=()) -> dict[str, torch.Tensor]:
        """The rows behind the projector and the refiner, and the velocity of the first step."""
        seen, found = [], {}
        with rebuilt.placed(transformer, placed, rows) if rows else torch.no_grad():
            hooks = [transformer.text_fusion.projector.register_forward_hook(lambda _m, _a, out: seen.append(out[..., 0].clone())), transformer.text_fusion.register_forward_hook(lambda _m, _a, out: seen.append(out.clone()))]
            try:
                krea2.denoise(transformer, noise.repeat(len(cond.mask), 1, 1), sampler.config.sigmas()[:2], sampler.config, cond, on_step=lambda _i, _t, v: kept.append(v.clone()))
            finally:
                for h in hooks:
                    h.remove()
        found["projector"], found["refiner"], found["velocity"], found["mask"], found["taps"] = seen[0], seen[1], kept.pop(), cond.mask, cond.embeds
        return found

    out: dict = {}
    for c, about in plan["categories"].items():
        prompt, names = about["prompt"], about["exact"]
        base = look(text.encode([prompt]))
        first = len(ids(f"{prompt},"))
        exact = [states[f"{c}.stored-{i}"] for i in range(len(names))]
        read = [states[f"{c}.exact-{i}"] for i in range(len(names))]
        cond, rows = rebuilt.conditions(text, prompt, exact)
        stored = look(cond, rows, exact)
        cond, rows = rebuilt.conditions(text, prompt, read)
        reader = look(cond, rows, read)
        for i, name in enumerate(names):
            full = look(text.encode([f"{prompt}, {name}"]))
            all_ids, count = ids(f"{prompt}, {name}"), len(exact[i])
            own = {"named": (full, 0), "stored": (stored, i), "reader": (reader, i)}
            get = lambda path, place, part, own=own: own[path][0][place][own[path][1]][part]  # noqa: E731
            parts = {"prompt and comma": slice(0, first), "closing rows": slice(-tail, None)}
            block = slice(first, first + count)
            natural = [(x.float().cpu() - s.mean) / s.std for x in (exact[i], read[i])]
            cos = torch.nn.functional.normalize(natural[0], dim=-1) @ torch.nn.functional.normalize(natural[1], dim=-1).T
            out[f"{c}.{i}"] = {
                "name": name,
                "tokens": {"prompt": words(ids(prompt)), "name": words(all_ids[first:]), "the full text starts with the prompt and the comma": all_ids[:first] == ids(f"{prompt},"), "name tokens as stored": len(all_ids) - first == count},
                "active rows": {p: int(get(p, "mask", slice(None)).sum()) for p in PATHS} | {"generic": int(base["mask"].sum())},
                "same mask, named and stored": bool(torch.equal(get("named", "mask", slice(None)), get("stored", "mask", slice(None)))),
                "encoder states, stored against named": {k: far(get("stored", "taps", v), get("named", "taps", v)) for k, v in parts.items()},
                **{f"behind the {place}": {f"{a} against {b}": {k: far(get(a, place, v), get(b, place, v)) for k, v in parts.items()} for a, b in (("stored", "named"), ("reader", "named"))}
                    | {f"{a} against the generic prompt": {"prompt": far(get(a, place, slice(0, first - 1)), base[place][0][: first - 1]), "closing rows": far(get(a, place, parts["closing rows"]), base[place][0][-tail:])} for a in PATHS} for place in ("projector", "refiner")},
                "name rows, stored against named": {place: far(get("stored", place, block), get("named", place, block)) for place in ("projector", "refiner")},
                "name rows, reader": {"rows": len(read[i]), "of the name": count, "length against the exact rows": round(float(read[i].float().norm(dim=-1).mean() / exact[i].float().norm(dim=-1).mean()), 4), "best cosine of each exact row": [round(float(v), 3) for v in cos.max(1).values], "best cosine of each reader row": [round(float(v), 3) for v in cos.max(0).values]},
                "first velocity": {f"{a} against {b}": far(get(a, "velocity", slice(None)), get(b, "velocity", slice(None))) for a, b in (("stored", "named"), ("reader", "named"), ("reader", "stored"))} | {f"{a} against the generic prompt": far(get(a, "velocity", slice(None)), base["velocity"][0]) for a in PATHS},
            }  # fmt: skip
    return out


# Blind copies


def pack(run_dir: Path, earlier_dir: Path, target: Path, plan: Mapping, size: int = 768) -> str:
    """The new images and the earlier ones of the reader and the generic prompt under one image seed, shuffled and renamed."""
    seed = plan["evaluation"]["image_seeds"][0]
    wanted = {f"{c}.{clean_images.GENERIC}": f"{c}.{clean_images.GENERIC}" for c in plan["categories"]} | {f"{c}.{clean_images.EXACT}-{i}": f"{c}.reader-{i}" for c, i, _, _ in pairs(plan)}
    rows = [(run_dir / r["path"], r["sha256"], r["prompt_id"]) for r in records.load("image", run_dir / "images.jsonl") if r["path"]]
    rows += [(earlier_dir / r["path"], r["sha256"], wanted[r["prompt_id"]]) for r in records.load("image", EARLIER / "images.jsonl") if r["path"] and r["seed"] == seed and r["prompt_id"] in wanted]
    if len(rows) != 2 * len(pairs(plan)) + len(wanted):
        raise ValueError(f"{len(rows)} images are not all images of the three paths")
    return blind(rows, run_dir, target, seed, prompts_of(rows, plan), size, {a["prompt"]: f"{c}.{clean_images.GENERIC}" for c, a in plan["categories"].items()})


def prompts_of(rows: Sequence[tuple[Path, str, str]], plan: Mapping) -> dict[str, str]:
    """The category prompt of every image."""
    return {k: plan["categories"][k.split(".")[0]]["prompt"] for _, _, k in rows}


def blind(rows: list[tuple[Path, str, str]], run_dir: Path, target: Path, seed: int, prompts: Mapping[str, str], size: int = 768, references: Mapping[str, str] | None = None) -> str:
    """Write shuffled and renamed copies of ``rows`` (file, hash, prompt id). The key stays in ``run_dir``. Returns its hash.

    ``prompts``: what the raters may read for each prompt id. ``references``: a prompt id for each prompt, for the last pass."""
    from PIL import Image

    if (run_dir / "key.json").exists():
        raise FileExistsError("the images already have a key")
    if wrong := [k for f, sha, k in rows if hashlib.sha256(f.read_bytes()).hexdigest() != sha]:
        raise ValueError(f"changed since their run: {wrong}")
    random.SystemRandom().shuffle(rows)
    names = {k: f"img{i:03d}" for i, (_, _, k) in enumerate(rows)}
    text = json.dumps({"salt": secrets.token_hex(16), "images": {n: {"prompt_id": k, "seed": seed} for k, n in names.items()}}, indent=1)
    digest = hashlib.sha256(text.encode()).hexdigest()
    prompt = {n: prompts[k] for k, n in names.items()}
    with zipfile.ZipFile(target, "x", zipfile.ZIP_STORED) as archive:
        for f, _, k in rows:
            with Image.open(f) as image:
                buffer = io.BytesIO()
                image.convert("RGB").resize((size, size), Image.LANCZOS).save(buffer, "PNG")
            archive.writestr(f"{names[k]}.png", buffer.getvalue())
        archive.writestr("key.sha256", digest + "\n")
        archive.writestr("categories.json", json.dumps(dict(sorted(prompt.items())), indent=1))
        if references:
            # Only for the last pass. It names the generic image of each category.
            archive.writestr("open-last/references.json", json.dumps({p: names[k] for p, k in references.items()}, indent=1))
    (run_dir / "key.json").write_text(text)
    return digest


# Result


def mode(named: bool, stored: bool, reader: bool) -> str:
    if named and stored and reader:
        return "all paths carry the kind"
    if named and stored:
        return "lost by the reader"
    if named and reader:
        return "lost with the exact states only, not explained by the reader"
    if named:
        return "lost by the placed states"
    if stored or reader:
        return "the full text fails, placed states work"
    return "no path carries the kind behind this prompt"


def score(first: Sequence[Mapping], second: Sequence[Mapping], third: Sequence[Mapping], key: Mapping, plan: Mapping) -> dict:
    """``first``: open labels. ``second``: both names of the category for every image. ``third``: beside the generic image."""
    at = {w["prompt_id"]: i for i, w in key["images"].items()}
    open_, target, beside = {r["image_id"]: r for r in first}, {(r["image_id"], r["target"]): r for r in second}, {r["image_id"]: r for r in third}
    out: dict = {"kinds": {}, "paths": {}}
    for c, i, _, name in pairs(plan):
        own = {}
        for p in (*PATHS, "generic"):
            image = at[f"{c}.generic" if p == "generic" else f"{c}.{p}-{i}"]
            a, b = open_[image], target[image, name]
            names = {s for n in (a["identity"], *a.get("also", ())) if n for s in clean_images.spellings(n)}
            strict = a["level"] in flow_images.SPECIFIC and a["valid"] and not a["hybrid"] and not a["invented"] and bool(names & clean_images.spellings(name))
            own[p] = {"strict": strict, "open identity": a["identity"], "level": a["level"], **{k: b[k] for k in ("recognizable", "morphology", "partial")}, "hybrid": a["hybrid"], "invented": a["invented"], "competing": a["competing"], "violation": a["violation"], "quality": a["quality"], "generic features": beside.get(image, {}).get("generic_features"), "scene": beside.get(image, {}).get("scene"), "other name recognizable": max((target[image, n]["recognizable"] for n in plan["categories"][c]["exact"] if n != name), key=("no", "partly", "yes").index)}
        out["kinds"][f"{c}.{i}"] = {"name": name, "recognizable": mode(*(own[p]["recognizable"] == "yes" for p in PATHS)), "strict": mode(*(own[p]["strict"] for p in PATHS)), "paths": own}
    for p in (*PATHS, "generic"):
        rows = [k["paths"][p] for k in out["kinds"].values()]
        count = lambda field, value, rows=rows: sum(r[field] == value for r in rows)  # noqa: E731
        out["paths"][p] = {"kinds": len(rows), "strict": count("strict", True), "recognizable": count("recognizable", "yes"), "recognizable or partly": count("recognizable", "yes") + count("recognizable", "partly"), "correct form of the kind": count("morphology", "correct"), "partial transfer": count("partial", True), "hybrid": count("hybrid", True), "invented": count("invented", True), "competing object": count("competing", True), "violation": count("violation", True), "good quality": count("quality", "good"), "generic features, strong": count("generic features", "strong"), "generic features, some": count("generic features", "some")}
    n = {p: out["paths"][p]["recognizable"] for p in PATHS}
    out["verdict"] = "the full text mostly fails, so the prompts or kinds limit all paths" if n["named"] <= 3 else "the placed states lose kinds" if n["named"] - n["stored"] >= 3 else "the reader loses kinds" if n["stored"] - n["reader"] >= 3 else "no single place of loss, see each kind"
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "pack", "score"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    for name in ("weights", "text-encoder", "tokenizer", "vae", "base", "states", "earlier-run", "zip", "labels", "key"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--rater", default="a")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--minutes", type=float, default=3.7, help="limit for the whole process, loading included")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda path: json.loads(path.read_text("utf-8"))  # noqa: E731
    plan = load(args.plan)
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    needed = {"run": ("base", "states", "weights", "text_encoder", "tokenizer", "vae"), "pack": ("earlier_run", "zip"), "score": ("labels", "key")}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "run":
        return flow_images.run(args, plan, RUN_ID, jobs_of, {f"{c}.stored-{i}": (p, n) for c, i, p, n in pairs(plan)}, compare)
    if args.command == "pack":
        print(pack(args.out / RUN_ID, args.earlier_run, args.zip, plan))
        return 0
    rows = [[json.loads(x) for x in (args.labels / f"rater-{args.rater}-pass-{k}.jsonl").read_text("utf-8").splitlines() if x] for k in (1, 2, 3)]
    print(json.dumps(score(*rows, load(args.key), plan), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
