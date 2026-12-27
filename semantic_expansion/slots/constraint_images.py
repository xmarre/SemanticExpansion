"""Does a mask on the category words alone keep the explicit conditions of a prompt?

Eight prompts ``<count and color> <category>, specifically <kind>, <other objects>``. Two conditions with the same noise:
``named`` is the full text, ``masked`` closes only the tokens of ``<category>`` behind the encoder.

Order: ``run`` (token spans and checks of the mask, then 16 images), ``pack``, ``score``. The run stops before the images
if a span is not clean or the mask leaks. Protocol: ``docs/experiments/krea2-constraint-images.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import clean_images, control_images, flow_images, rebuilt
from semantic_expansion.slots.control_images import far

RUN_ID = "krea2-constraint-images.turbo"
PLAN = contract.ROOT / "experiments" / "constraint-images.json"
CONDITIONS = ("named", "masked")
KINDS_OF_CONDITIONS = ("count", "object color", "other color", "relation", "binding", "scene")
GAIN, LOSS, BREAKS = 3, 1, 2


def key_of(name: str) -> str:
    return name.replace(" ", "-")


def text_of(about: Mapping) -> str:
    return "".join(about["parts"])


def chosen(plan: Mapping) -> list[str]:
    """The first two names of each category in the order of a hash."""
    order = lambda n: hashlib.sha256((plan["order_salt"] + n).encode()).hexdigest()  # noqa: E731
    return [n for names in plan["categories"].values() for n in sorted(names, key=order)[:2]]


def jobs_of(plan: Mapping, _states: Mapping) -> list[dict]:
    """The two images of a prompt follow each other, so a stop leaves complete pairs."""
    seed = plan["evaluation"]["image_seeds"][0]
    return [{"prompt": text_of(a), "seed": seed, "arms": {f"{key_of(n)}.{c}": None}, **({"span": a["parts"][:2]} if c == "masked" else {})} for n, a in plan["prompts"].items() for c in CONDITIONS]


# Checks of the mask


@torch.no_grad()
def compare(sampler, _s, _states: Mapping, plan: Mapping) -> dict:
    """The masked tokens of every prompt, the open ones, and the effect of the mask at every reader."""
    text, transformer, seed = sampler.text, sampler.transformer, plan["evaluation"]["image_seeds"][0]
    fusion, tail, start = transformer.text_fusion, text.prompt_template_encode_num_suffix_tokens, len(text.tokenizer(text.PREFIX).input_ids)
    ids = lambda t: list(text.tokenizer(text.PREFIX + t).input_ids)[start:]  # noqa: E731
    words = getattr(text.tokenizer, "convert_ids_to_tokens", list)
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

    out: dict = {"prompts": {}}
    wrong = []
    for name, about in plan["prompts"].items():
        prompt = text_of(about)
        rows, all_ids = rebuilt.span(text, prompt, *about["parts"][:2]), ids(prompt)
        lead = prompt[: prompt.index(about["name"], len("".join(about["parts"][:2])))]
        own = rebuilt.span(text, prompt, lead, about["name"])
        cond = text.encode([prompt])
        closed = rebuilt.without(cond, rows)
        full, masked, again = look(cond), look(closed), look(cond)
        noisy = closed.embeds.clone()
        noisy[:, rows] = 10 * noisy[:, rows].std() * torch.randn(noisy[:, rows].shape, generator=torch.Generator().manual_seed(0)).to(noisy)
        tampered = look(krea2.TextConditioning(noisy, closed.mask))
        keep = torch.ones(len(closed.mask[0]), dtype=torch.bool, device=closed.mask.device)
        keep[rows] = False
        cut = look(krea2.TextConditioning(closed.embeds[:, keep], closed.mask[:, keep]))
        # Every open row of the full text that is not masked: count, color, name, relation, template.
        spared = full["mask"] & keep.to(full["mask"].device)
        length = len(closed.mask[0])
        expected = closed.mask[0]
        shut = {p: all(torch.equal(m[:length], expected.to(m.device)) and bool(m[length:].all()) for m in masked[f"{p} masks"]) for p in readers}
        tokens = words(all_ids)
        found = {
            "prompt": prompt, "masked tokens": tokens[rows], "masked rows": [rows.start, rows.stop], "open tokens before": tokens[: rows.start], "open tokens after": tokens[rows.stop :], "name rows": [own.start, own.stop], "name tokens": tokens[own],
            "open text rows": {"named": int(full["mask"].sum()), "masked": int(masked["mask"].sum())}, "sequence length": {"named": length, "masked": len(masked["mask"])},
            "consumers with exactly the closed mask": {p: f"{len(masked[f'{p} masks'])} of {len(readers[p])}" if shut[p] else "wrong" for p in readers},
            "open rows against the full text": {"encoder": far(masked["taps"][spared], full["taps"][spared]), "projector": far(masked["projector"][spared], full["projector"][spared]), "refiner": far(masked["refiner"][spared], full["refiner"][spared])},
            "name rows, refiner": far(masked["refiner"][own], full["refiner"][own]), "closing rows, refiner": far(masked["refiner"][-tail:], full["refiner"][-tail:]),
            "first velocity": {"masked against named": far(masked["velocity"], full["velocity"]), "sham: the full text again": far(again["velocity"], full["velocity"]), "noise in the closed rows": far(tampered["velocity"], masked["velocity"]), "closed rows cut out": far(cut["velocity"], masked["velocity"])},
        }  # fmt: skip
        out["prompts"][name] = found
        v = found["first velocity"]
        exact = not found["open rows against the full text"]["encoder"] and not found["open rows against the full text"]["projector"]
        if not all(shut.values()) or not exact or rows.stop > own.start or not v["masked against named"] or v["sham: the full text again"] > 0.01 or v["noise in the closed rows"] > max(1e-6, 2 * v["sham: the full text again"]) or found["open text rows"]["named"] - found["open text rows"]["masked"] != rows.stop - rows.start:
            wrong.append(name)
    if wrong:
        out["stop"] = f"the mask is not exact for {wrong}"
    return out


# Blind copies


def pack(run_dir: Path, target: Path, plan: Mapping, size: int = 768) -> str:
    rows = [(run_dir / r["path"], r["sha256"], r["prompt_id"]) for r in records.load("image", run_dir / "images.jsonl") if r["path"]]
    if len(rows) != 2 * len(plan["prompts"]):
        raise ValueError(f"{len(rows)} images are not all pairs")
    prompts = {f"{key_of(n)}.{c}": text_of(a) for n, a in plan["prompts"].items() for c in CONDITIONS}
    return control_images.blind(rows, run_dir, target, plan["evaluation"]["image_seeds"][0], prompts, size)


# Result


def change(named: bool, masked: bool) -> str:
    return {(True, True): "preserved in both", (False, True): "corrected by masking", (True, False): "broken by masking", (False, False): "failed in both"}[named, masked]


def score(first: Sequence[Mapping], second: Sequence[Mapping], key: Mapping, plan: Mapping) -> dict:
    """``first``: open labels without the prompt. ``second``: kind and conditions, with the prompt."""
    at = {w["prompt_id"]: i for i, w in key["images"].items()}
    open_, told = {r["image_id"]: r for r in first}, {r["image_id"]: r for r in second}
    out: dict = {"prompts": {}, "conditions": {}, "totals": {}}
    for name, about in plan["prompts"].items():
        own = {}
        for c in CONDITIONS:
            a, b = open_[at[f"{key_of(name)}.{c}"]], told[at[f"{key_of(name)}.{c}"]]
            said = {s for n in (a["identity"], *a.get("also", ())) if n for s in clean_images.spellings(n)}
            right = {s for n in (name, *about["also"]) for s in clean_images.spellings(n)}
            kept = {k: b["constraints"][k] == "yes" for k in KINDS_OF_CONDITIONS}
            own[c] = {"recognizable": b["recognizable"] == "yes", "partly": b["recognizable"] == "partly", "strict": a["level"] in flow_images.SPECIFIC and not a["hybrid"] and not a["invented"] and bool(said & right), "open identity": a["identity"], "level": a["level"], "correct form": b["morphology"] == "correct",
                      "generic prototype": b["prototype"], "hybrid": a["hybrid"] or b["hybrid"], "constraints": kept, "labels": b["constraints"], "all conditions": all(kept.values()), "joint": b["recognizable"] == "yes" and all(kept.values()), "quality": b["quality"]}  # fmt: skip
        out["prompts"][name] = {**own, "identity": change(own["named"]["recognizable"], own["masked"]["recognizable"]), "joint": change(own["named"]["joint"], own["masked"]["joint"]), "constraints": {k: change(own["named"]["constraints"][k], own["masked"]["constraints"][k]) for k in KINDS_OF_CONDITIONS}}
    prompts = out["prompts"].values()
    states = ("preserved in both", "corrected by masking", "broken by masking", "failed in both")
    out["conditions"] = {k: {s: sum(p["constraints"][k] == s for p in prompts) for s in states} for k in KINDS_OF_CONDITIONS}
    out["paired"] = {k: {s: sum(p[k] == s for p in prompts) for s in states} for k in ("identity", "joint")}
    out["totals"] = {c: {"prompts": len(prompts), **{k: sum(p[c][k] for p in prompts) for k in ("recognizable", "partly", "strict", "correct form", "hybrid", "all conditions", "joint")}, "generic prototype present": sum(p[c]["generic prototype"] == "present" for p in prompts), "conditions kept": sum(sum(p[c]["constraints"].values()) for p in prompts), "good quality": sum(p[c]["quality"] == "good" for p in prompts)} for c in CONDITIONS}  # fmt: skip
    gained, lost, failed = out["paired"]["identity"]["corrected by masking"], out["paired"]["identity"]["broken by masking"], len(prompts) - out["totals"]["named"]["recognizable"]
    broken, corrected = (sum(v[s] for v in out["conditions"].values()) for s in ("broken by masking", "corrected by masking"))
    out["identity gain"] = "gain" if gained >= GAIN and lost <= LOSS else "no room for a gain" if failed < GAIN and lost <= LOSS else "no gain"
    out["conditions survive"] = broken - corrected <= BREAKS
    out["verdict"] = {("gain", True): "a selective mask improves the kind and keeps the conditions", ("gain", False): "a selective mask improves the kind and costs conditions", ("no room for a gain", True): "the mask is safe here, a gain could not show", ("no room for a gain", False): "the mask costs conditions, a gain could not show", ("no gain", True): "the gain is not repeated, the conditions survive", ("no gain", False): "the gain is not repeated and conditions are lost"}[out["identity gain"], out["conditions survive"]]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "pack", "score"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    for name in ("weights", "text-encoder", "tokenizer", "vae", "zip", "labels", "key"):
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
    needed = {"run": ("weights", "text_encoder", "tokenizer", "vae"), "pack": ("zip",), "score": ("labels", "key")}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "run":
        return flow_images.run(args, plan, RUN_ID, jobs_of, {}, compare)
    if args.command == "pack":
        print(pack(args.out / RUN_ID, args.zip, plan))
        return 0
    rows = [[json.loads(x) for x in (args.labels / f"rater-{args.rater}-pass-{k}.jsonl").read_text("utf-8").splitlines() if x] for k in (1, 2)]
    print(json.dumps(score(*rows, load(args.key), plan), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
