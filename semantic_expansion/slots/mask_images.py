"""Do the separate category words mix generic parts into the image of a specific kind?

Eight kinds of the earlier control, same image seed and settings:

- ``bare``: the text ``a <name>``.
- ``masked``: the full text ``<prompt>, <name>``. Behind the encoder, the rows of ``<prompt>,`` are closed in the mask.
- ``named``: the full text, unchanged. These images exist already, as do the ``generic`` ones.

Order: ``run`` (checks of the mask, then 16 images), ``pack``, ``score``. The run stops before the images if the mask leaks.
Protocol: ``docs/experiments/krea2-mask-images.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import clean_images, control_images, flow_images, rebuilt
from semantic_expansion.slots.control_images import far, pairs

RUN_ID = "krea2-mask-images.turbo"
PLAN = contract.ROOT / "experiments" / "mask-images.json"
EARLIER = {"generic": contract.ROOT / "results" / "krea2-clean-images", "named": contract.ROOT / "results" / "krea2-control-images"}
PATHS = ("named", "masked", "bare")


def jobs_of(plan: Mapping, _states: Mapping) -> list[dict]:
    seed = plan["evaluation"]["image_seeds"][0]
    masked = [{"prompt": f"{p}, {n}", "seed": seed, "hidden": f"{p},", "arms": {f"{c}.masked-{i}": None}} for c, i, p, n in pairs(plan)]
    return masked + [{"prompt": f"a {n}", "seed": seed, "arms": {f"{c}.bare-{i}": None}} for c, i, _, n in pairs(plan)]


# Checks of the mask


@torch.no_grad()
def compare(sampler, _s, _states: Mapping, plan: Mapping) -> dict:
    """Rows, masks and first velocity of all paths, and three checks that the mask really removes rows."""
    text, transformer, seed = sampler.text, sampler.transformer, plan["evaluation"]["image_seeds"][0]
    fusion, tail = transformer.text_fusion, text.prompt_template_encode_num_suffix_tokens
    start = len(text.tokenizer(text.PREFIX).input_ids)
    ids = lambda t: list(text.tokenizer(text.PREFIX + t).input_ids)[start:]  # noqa: E731
    noise = krea2.initial_noise([seed], sampler.config, sampler.dtype, sampler.device)
    readers = {"refiner": [b.attn for b in fusion.refiner_blocks], "transformer": [b.attn for b in transformer.transformer_blocks]}

    def look(cond) -> dict:
        seen: dict = {"mask": cond.mask[0], "taps": cond.embeds[0], "refiner masks": [], "transformer masks": []}
        hooks = [fusion.projector.register_forward_hook(lambda _m, _a, out: seen.__setitem__("projector", out[0, ..., 0].clone())), fusion.register_forward_hook(lambda _m, _a, out: seen.__setitem__("refiner", out[0].clone()))]
        for place, modules in readers.items():
            hooks += [m.register_forward_pre_hook(lambda _m, _a, k, place=place: seen[f"{place} masks"].append(k["attention_mask"][0, 0, 0].clone()), with_kwargs=True) for m in modules]
        try:
            krea2.denoise(transformer, noise, sampler.config.sigmas()[:2], sampler.config, cond, on_step=lambda _i, _t, v: seen.__setitem__("velocity", v[0].clone()))
        finally:
            for h in hooks:
                h.remove()
        return seen

    def rows(cond, keep: torch.Tensor):
        return krea2.TextConditioning(cond.embeds[:, keep], cond.mask[:, keep])

    out: dict = {"kinds": {}}
    generic = {c: look(text.encode([a["prompt"]])) for c, a in plan["categories"].items()}
    for c, i, prompt, name in pairs(plan):
        cond = text.encode([f"{prompt}, {name}"])
        closed, first = rebuilt.hidden(text, cond, f"{prompt},")
        all_ids, bare_ids = ids(f"{prompt}, {name}"), ids(f"a {name}")
        block, end = slice(first, len(all_ids)), slice(-tail, None)
        full, masked, bare = look(cond), look(closed), look(text.encode([f"a {name}"]))
        # Other numbers in the closed rows, ten times as large. Nothing may read them.
        noisy = closed.embeds.clone()
        noisy[:, :first] = 10 * noisy[:, :first].std() * torch.randn(noisy[:, :first].shape, generator=torch.Generator().manual_seed(0)).to(noisy)
        tampered = look(krea2.TextConditioning(noisy, closed.mask))
        # The same rows cut out of the sequence, and as a scale of rounding the cut of rows that were never open.
        place = torch.arange(cond.mask.shape[1], device=cond.mask.device)
        cut, spare = look(rows(closed, place >= first)), look(rows(cond, (place < len(all_ids)) | (place >= len(all_ids) + first)))
        again = look(cond)
        zero = closed.embeds.clone()
        zero[:, :first] = 0
        zeroed = look(krea2.TextConditioning(zero, cond.mask))
        image = len(noise[0])
        shut = {p: all(not m[:first].any() and torch.equal(m[: len(closed.mask[0])], closed.mask[0].to(m.device)) and bool(m[len(closed.mask[0]) :].all()) for m in masked[f"{p} masks"]) for p in readers}
        same_names = len(bare_ids) >= len(all_ids) - first and bare_ids[-(len(all_ids) - first) :] == all_ids[first:]
        at = slice(len(bare_ids) - (len(all_ids) - first), len(bare_ids))
        out["kinds"][f"{c}.{i}"] = {
            "name": name,
            "masked tokens": first, "name tokens": len(all_ids) - first, "the full text starts with the masked tokens": all_ids[:first] == ids(f"{prompt},"),
            "open text rows": {"named": int(full["mask"].sum()), "masked": int(masked["mask"].sum()), "bare": int(bare["mask"].sum())},
            "sequence length": {"text": len(cond.mask[0]), "image": image},
            "consumers with the closed mask": {p: f"{sum(not m[:first].any() for m in masked[f'{p} masks'])} of {len(readers[p])}" for p in readers},
            "every consumer has exactly the closed mask": shut,
            "masked against named": {"name rows, encoder": far(masked["taps"][block], full["taps"][block]), "name rows, projector": far(masked["projector"][block], full["projector"][block]), "closing rows, projector": far(masked["projector"][end], full["projector"][end]), "name rows, refiner": far(masked["refiner"][block], full["refiner"][block]), "closing rows, refiner": far(masked["refiner"][end], full["refiner"][end]), "first velocity": far(masked["velocity"], full["velocity"])},
            "bare against named": {**({f"name rows, {k}": far(bare[p][at], full[p][block]) for k, p in (("encoder", "taps"), ("projector", "projector"), ("refiner", "refiner"))} if same_names else {}), "closing rows, projector": far(bare["projector"][end], full["projector"][end]), "closing rows, refiner": far(bare["refiner"][end], full["refiner"][end]), "first velocity": far(bare["velocity"], full["velocity"])},
            "first velocity against the generic prompt": {p: far(x["velocity"], generic[c]["velocity"]) for p, x in (("named", full), ("masked", masked), ("bare", bare))},
            "first velocity, bare against masked": far(bare["velocity"], masked["velocity"]),
            "checks, difference of the first velocity": {"sham: the full text again": far(again["velocity"], full["velocity"]), "noise in the closed rows": far(tampered["velocity"], masked["velocity"]), "closed rows cut out": far(cut["velocity"], masked["velocity"]), "rounding: unused rows cut out of the full text": far(spare["velocity"], full["velocity"]), "zeros in open rows are not a mask": far(zeroed["velocity"], masked["velocity"])},
        }  # fmt: skip
    wrong = [k for k, v in out["kinds"].items() if not all(v["every consumer has exactly the closed mask"].values()) or not v["the full text starts with the masked tokens"] or v["masked against named"]["name rows, encoder"] or v["masked against named"]["name rows, projector"]
             or v["checks, difference of the first velocity"]["noise in the closed rows"] > max(1e-6, 2 * v["checks, difference of the first velocity"]["sham: the full text again"]) or v["checks, difference of the first velocity"]["sham: the full text again"] > 0.01 or not v["masked against named"]["first velocity"]]  # fmt: skip
    if wrong:
        out["stop"] = f"the mask is not exact for {wrong}"
    return out


# Result


def score(first: Sequence[Mapping], second: Sequence[Mapping], third: Sequence[Mapping], fourth: Sequence[Mapping], key: Mapping, plan: Mapping) -> dict:
    """``first``: open labels. ``second``: both names. ``third``: list of generic parts. ``fourth``: beside the generic image."""
    at = {w["prompt_id"]: i for i, w in key["images"].items()}
    open_, target, parts, beside = {r["image_id"]: r for r in first}, {(r["image_id"], r["target"]): r for r in second}, {r["image_id"]: r["parts"] for r in third}, {r["image_id"]: r for r in fourth}
    out: dict = {"kinds": {}, "paths": {}}
    for c, i, _, name in pairs(plan):
        own = {}
        for p in (*PATHS, "generic"):
            image = at[f"{c}.generic" if p == "generic" else f"{c}.{p}-{i}"]
            a, b = open_[image], target[image, name]
            names = {s for n in (a["identity"], *a.get("also", ())) if n for s in clean_images.spellings(n)}
            strict = a["level"] in flow_images.SPECIFIC and a["valid"] and not a["hybrid"] and not a["invented"] and bool(names & clean_images.spellings(name))
            own[p] = {"strict": strict, "open identity": a["identity"], "level": a["level"], **{k: b[k] for k in ("recognizable", "morphology", "partial")}, **{k: a[k] for k in ("hybrid", "invented", "competing", "violation", "quality")}, "foreign parts": {x: parts[image][x] for x in plan["foreign"][name]}, "generic features": beside.get(image, {}).get("generic_features"), "scene": beside.get(image, {}).get("scene")}
        out["kinds"][f"{c}.{i}"] = {"name": name, "paths": own}
    kinds = out["kinds"].values()
    for p in (*PATHS, "generic"):
        own = [k["paths"][p] for k in kinds]
        out["paths"][p] = {"kinds": len(own), "strict": sum(x["strict"] for x in own), "recognizable": sum(x["recognizable"] == "yes" for x in own), "recognizable or partly": sum(x["recognizable"] != "no" for x in own), "correct form of the kind": sum(x["morphology"] == "correct" for x in own),
                           **{n: sum(x[f] for x in own) for n, f in (("partial transfer", "partial"), ("hybrid", "hybrid"), ("invented", "invented"), ("competing object", "competing"), ("violation", "violation"))}, "good quality": sum(x["quality"] == "good" for x in own), "foreign generic parts": sum(v == "present" for x in own for v in x["foreign parts"].values()), "scene kept": sum(x["scene"] == "kept" for x in own)}  # fmt: skip
    shown = lambda k, p: k["paths"][p]["recognizable"] == "yes"  # noqa: E731
    out["against the full text"] = {p: {"gained": [k["name"] for k in kinds if shown(k, p) and not shown(k, "named")], "lost": [k["name"] for k in kinds if shown(k, "named") and not shown(k, p)],
                                        "foreign parts gone": sorted(f"{k['name']}: {x}" for k in kinds for x, v in k["paths"]["named"]["foreign parts"].items() if v == "present" and k["paths"][p]["foreign parts"][x] == "absent"), "foreign parts new": sorted(f"{k['name']}: {x}" for k in kinds for x, v in k["paths"]["named"]["foreign parts"].items() if v == "absent" and k["paths"][p]["foreign parts"][x] == "present")} for p in ("masked", "bare")}  # fmt: skip
    helps = {p: len(x["gained"]) >= 3 and len(x["lost"]) <= 1 for p, x in out["against the full text"].items()}
    out["verdict"] = "the separate category rows compete with the name" if helps["masked"] else "the category context limits the kinds, but not shown by its separate rows" if helps["bare"] else "removing the category is not shown to help"
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "pack", "score"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    for name in ("weights", "text-encoder", "tokenizer", "vae", "base", "states", "generic-run", "named-run", "zip", "labels", "key"):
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
    needed = {"run": ("base", "states", "weights", "text_encoder", "tokenizer", "vae"), "pack": ("generic_run", "named_run", "zip"), "score": ("labels", "key")}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "run":
        return flow_images.run(args, plan, RUN_ID, jobs_of, {f"{c}.stored-{i}": (p, n) for c, i, p, n in pairs(plan)}, compare)
    if args.command == "pack":
        print(pack(args.out / RUN_ID, {"generic": args.generic_run, "named": args.named_run}, args.zip, plan))
        return 0
    rows = [[json.loads(x) for x in (args.labels / f"rater-{args.rater}-pass-{k}.jsonl").read_text("utf-8").splitlines() if x] for k in (1, 2, 3, 4)]
    print(json.dumps(score(*rows, load(args.key), plan), indent=1, ensure_ascii=False))
    return 0


def pack(run_dir: Path, earlier: Mapping[str, Path], target: Path, plan: Mapping, size: int = 768) -> str:
    """The new images, the full-text images and the generic images, shuffled and renamed."""
    seed = plan["evaluation"]["image_seeds"][0]
    wanted = {"generic": {f"{c}.generic" for c in plan["categories"]}, "named": {f"{c}.named-{i}" for c, i, _, _ in pairs(plan)}}
    rows = [(run_dir / r["path"], r["sha256"], r["prompt_id"]) for r in records.load("image", run_dir / "images.jsonl") if r["path"]]
    for source, ids in wanted.items():
        rows += [(earlier[source] / r["path"], r["sha256"], r["prompt_id"]) for r in records.load("image", EARLIER[source] / "images.jsonl") if r["path"] and r["seed"] == seed and r["prompt_id"] in ids]
    if len(rows) != 3 * len(pairs(plan)) + len(plan["categories"]):
        raise ValueError(f"{len(rows)} images are not all images of the comparison")
    return control_images.blind(rows, run_dir, target, seed, control_images.prompts_of(rows, plan), size, {a["prompt"]: f"{c}.generic" for c, a in plan["categories"].items()})


if __name__ == "__main__":
    sys.exit(main())
