"""Does weakening the category words for image queries only do what the full mask does?

Eight prompts where the full mask changed the image, the same noise, two constant gains (``low`` 1/256, ``quarter`` 1/4).
The images of the full text (``named``) and of the full mask (``masked``) exist already.

Order: ``run`` (numerical checks and attention shares, then 16 images), ``pack`` (with the 16 earlier images), ``score``.
Protocol: ``docs/experiments/krea2-attenuation-images.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import attenuation, clean_images, control_images, flow_images, rebuilt
from semantic_expansion.slots.control_images import far

RUN_ID = "krea2-attenuation-images.turbo"
PLAN = contract.ROOT / "experiments" / "attenuation-images.json"
RESULTS = contract.ROOT / "results"
GAINS = ("low", "quarter")
CONDITIONS = ("named", "masked", *GAINS)
ENOUGH, FEW, ORNAMENTS = 5, 2, 2


def key_of(name: str) -> str:
    return name.replace(" ", "-")


def rows_of(text, about: Mapping) -> slice:
    """The rows that the earlier mask closed."""
    return rebuilt.span(text, about["prompt"], *about["masked"])


class Shares:
    """The attention shares of every image, written when its drawing ends."""

    def __init__(self, plan: Mapping):
        self.plan, self.path, self.found = plan, None, {}

    def around(self, name: str, gain: str):
        about, p = self.plan["prompts"][name], self.plan["probe"]

        @contextlib.contextmanager
        def context(sampler):
            probe = attenuation.Probe(p["blocks"], p["steps"], p["stride"])
            with attenuation.weakened(sampler.transformer, rows_of(sampler.text, about), self.plan["gains"][gain], probe) as calls:
                yield
            if set(calls) != {len(sampler.config.sigmas()) - 1}:
                raise RuntimeError(f"not every block was weakened in every step: {calls}")
            self.found[f"{key_of(name)}.{gain}"] = probe.table()
            self.path.write_text(json.dumps(self.found, indent=1) + "\n")

        return context

    def jobs(self, plan: Mapping, _states: Mapping) -> list[dict]:
        """The two images of a prompt follow each other, so a stop leaves complete pairs."""
        return [{"prompt": a["prompt"], "seed": a["seed"], "arms": {f"{key_of(n)}.{g}": None}, "around": self.around(n, g)} for n, a in plan["prompts"].items() for g in GAINS]


# Numerical checks


@torch.no_grad()
def compare(sampler, _s, _states: Mapping, plan: Mapping) -> dict:
    """The first velocity of every condition, what stays untouched, and the bias against joined partitions."""
    text, transformer, p = sampler.text, sampler.transformer, plan["probe"]
    words = getattr(text.tokenizer, "convert_ids_to_tokens", list)
    start = len(text.tokenizer(text.PREFIX).input_ids)

    def look(cond, noise, rows=None, gain=None, check=False) -> dict:
        seen: dict = {}
        probe = attenuation.Probe(p["blocks"], [0], p["stride"], check)
        hooks = [transformer.text_fusion.register_forward_hook(lambda _m, _a, out: seen.__setitem__("refiner", out[0].clone())), transformer.transformer_blocks[0].attn.register_forward_hook(lambda _m, _a, out: seen.__setitem__("first attention", out[0].clone()))]
        try:
            with attenuation.weakened(transformer, rows, gain, probe) if gain else contextlib.nullcontext():
                krea2.denoise(transformer, noise, sampler.config.sigmas()[:2], sampler.config, cond, on_step=lambda _i, _t, v: seen.__setitem__("velocity", v[0].float().clone()))
        finally:
            for h in hooks:
                h.remove()
        return {**seen, "shares": probe.table(), "worst": probe.worst()}

    out: dict = {"gains": {g: {"asked": x, "in the precision of the queries": attenuation.effective_gain(x, sampler.dtype)} for g, x in plan["gains"].items()}, "prompts": {}}
    wrong = []
    for name, about in plan["prompts"].items():
        rows, cond = rows_of(text, about), text.encode([about["prompt"]])
        length = cond.mask.shape[1]
        noise = krea2.initial_noise([about["seed"]], sampler.config, sampler.dtype, sampler.device)
        full, again, masked = look(cond, noise), look(cond, noise, rows, 1.0), look(rebuilt.without(cond, rows), noise)
        made = {g: look(cond, noise, rows, x, True) for g, x in plan["gains"].items()}
        change = masked["velocity"] - full["velocity"]
        found = {
            "masked tokens": words(list(text.tokenizer(text.PREFIX + about["prompt"]).input_ids)[start:][rows]), "masked rows": [rows.start, rows.stop],
            "first velocity against the full text": {"full mask": far(masked["velocity"], full["velocity"]), "gain 1": far(again["velocity"], full["velocity"]), **{g: far(m["velocity"], full["velocity"]) for g, m in made.items()}},
            "first velocity against the full mask": {g: far(m["velocity"], masked["velocity"]) for g, m in made.items()},
            "part of the mask's change in the first velocity": {g: round(float(((m["velocity"] - full["velocity"]) * change).sum() / change.square().sum().clamp_min(1e-12)), 4) for g, m in made.items()},
            "untouched": {g: {"refiner": far(m["refiner"], full["refiner"]), "text rows, first attention": far(m["first attention"][:length], full["first attention"][:length]), "image rows, first attention": far(m["first attention"][length:], full["first attention"][length:])} for g, m in made.items()},
            "numerical error": {g: m["worst"] for g, m in made.items()}, "shares at the first step": {g: m["shares"] for g, m in made.items()},
        }  # fmt: skip
        out["prompts"][name] = found
    return judged(out)


def judged(out: dict) -> dict:
    """Mark the prompts whose checks fail. A mark stops the run before the images."""
    wrong = []
    for name, found in out["prompts"].items():
        # The first block may give the category little attention, so any change of the image rows counts.
        exact = all(u["refiner"] == 0 and u["text rows, first attention"] <= 0.01 and u["image rows, first attention"] > 0 for u in found["untouched"].values())
        numbers = all(e["dense bias against joined partitions, FP32"] < 1e-4 and e["attention as used against joined partitions, FP32"] < 0.2 for e in found["numerical error"].values())
        formula = max(s["against the formula"] for m in found["shares at the first step"].values() for s in m) < 1e-3
        if not (exact and numbers and formula) or found["first velocity against the full text"]["gain 1"] > 0.01:
            wrong.append(name)
    out.pop("stop", None)
    if wrong:
        out["stop"] = f"the weakening is not exact for {wrong}"
    return out


# Blind copies


def pack(runs: Path, target: Path, plan: Mapping, size: int = 768) -> str:
    """The new images and the 16 earlier ones, shuffled and renamed. ``runs`` holds the folders of all runs."""
    run_dir = runs / RUN_ID
    rows = [(run_dir / r["path"], r["sha256"], r["prompt_id"]) for r in records.load("image", run_dir / "images.jsonl") if r["path"]]
    for name, about in plan["prompts"].items():
        for c, (source, own) in about["references"].items():
            r = next(r for r in records.load("image", RESULTS / source / "images.jsonl") if r["prompt_id"] == own and r["seed"] == about["seed"])
            rows.append((runs / f"{source}.turbo" / r["path"], r["sha256"], f"{key_of(name)}.{c}"))
    if len(rows) != len(CONDITIONS) * len(plan["prompts"]):
        raise ValueError(f"{len(rows)} images are not all images of the comparison")
    prompts = {f"{key_of(n)}.{c}": a["prompt"] for n, a in plan["prompts"].items() for c in CONDITIONS}
    # The seed is not the same for all images, so the key names the first one only as a mark of the plan.
    return control_images.blind(rows, run_dir, target, plan["evaluation"]["image_seeds"][0], prompts, size, {a["prompt"]: f"{key_of(n)}.named" for n, a in plan["prompts"].items()})


# Result


def reached(about: Mapping, own: Mapping) -> bool:
    """The image shows what the full mask improved."""
    need = about["improvement"]
    return own["recognizable"] in need.get("recognizable", ("yes", "partly", "no")) and all(own["parts"][x] == "absent" for x in need.get("parts absent", ())) and all(own["constraints"][x] == "yes" for x in need.get("constraints", ()))


def verdict(count: int, confirmed: int) -> str:
    if confirmed < ENOUGH:
        return "undecided, the raters do not see the improvements of the full mask again"
    return "the weakening for image queries reproduces the mask" if count >= ENOUGH else "the weakening does not reproduce the mask" if count <= FEW else "undecided"


def score(first: Sequence[Mapping], second: Sequence[Mapping], third: Sequence[Mapping], key: Mapping, plan: Mapping) -> dict:
    """``first``: open labels without the prompt. ``second``: kind, parts, ornaments and conditions. ``third``: beside the full-text image."""
    at = {w["prompt_id"]: i for i, w in key["images"].items()}
    open_, told, beside = ({r["image_id"]: r for r in rows} for rows in (first, second, third))
    out: dict = {"prompts": {}, "totals": {}}
    for name, about in plan["prompts"].items():
        own = {}
        for c in CONDITIONS:
            image = at[f"{key_of(name)}.{c}"]
            a, b, d = open_[image], told[image], beside.get(image, {})
            said = {s for n in (a["identity"], *a.get("also", ())) if n for s in clean_images.spellings(n)}
            right = {s for n in (name, *about["also"]) for s in clean_images.spellings(n)}
            own[c] = {"recognizable": b["recognizable"], "strict": a["level"] in flow_images.SPECIFIC and not a["hybrid"] and not a["invented"] and bool(said & right), "open identity": a["identity"], "level": a["level"], "morphology": b["morphology"], "prototype": b["prototype"], "hybrid": bool(a["hybrid"] or b["hybrid"]),
                      "parts": {x: b["parts"][x] for x in about["parts"]}, "ornaments": {x: b["ornaments"][x] for x in about.get("ornaments", ())}, "constraints": {x: b["constraints"][x] for x in about["constraints"]}, "defect": bool(a["defect"]), "quality": a["quality"], "composition": d.get("composition"), "details": d.get("details")}  # fmt: skip
            if about["improvement"]:
                own[c]["improvement"] = reached(about, own[c])
        better = lambda x: {"kind": x["recognizable"] == "yes", "strict": x["strict"], "form": x["morphology"] == "correct", "no prototype": x["prototype"] == "absent", "no hybrid": not x["hybrid"], "no defect": not x["defect"], "good quality": x["quality"] == "good", **{f"part gone: {k}": v == "absent" for k, v in x["parts"].items()}, **{f"ornament: {k}": v == "present" for k, v in x["ornaments"].items()}, **{f"condition: {k}": v == "yes" for k, v in x["constraints"].items()}}  # noqa: E731
        out["prompts"][name] = {**own, "changes": {g: {f"{mark} against {r}": [k for k, v in better(own[g]).items() if v is want and better(own[r])[k] is not want] for r in ("named", "masked") for mark, want in (("better", True), ("worse", False))} for g in GAINS}}
    kinds = list(out["prompts"].values())
    seven = [n for n, a in plan["prompts"].items() if a["improvement"]]
    confirmed = [n for n in seven if out["prompts"][n]["masked"]["improvement"] and not out["prompts"][n]["named"]["improvement"]]
    for c in CONDITIONS:
        x = [k[c] for k in kinds]
        out["totals"][c] = {"recognizable": sum(i["recognizable"] == "yes" for i in x), "strict": sum(i["strict"] for i in x), "correct form": sum(i["morphology"] == "correct" for i in x), "prototype present": sum(i["prototype"] == "present" for i in x), "hybrid": sum(i["hybrid"] for i in x), "foreign parts present": sum(v == "present" for i in x for v in i["parts"].values()), "conditions kept": sum(v == "yes" for i in x for v in i["constraints"].values()), "conditions": sum(len(i["constraints"]) for i in x), "defect": sum(i["defect"] for i in x), "good quality": sum(i["quality"] == "good" for i in x), "composition kept": sum(i["composition"] == "kept" for i in x)}  # fmt: skip
    reach = {g: [n for n in seven if out["prompts"][n][g]["improvement"]] for g in GAINS}
    out["improvements"] = {"of": len(seven), "seen again in the references": confirmed, **reach, **{f"{g}, of those seen again": [n for n in reach[g] if n in confirmed] for g in GAINS}}
    out["verdict"] = {g: verdict(len(reach[g]), len(confirmed)) for g in GAINS}
    ornaments = {n: {c: sum(v == "present" for v in out["prompts"][n][c]["ornaments"].values()) for c in CONDITIONS} for n, a in plan["prompts"].items() if a.get("ornaments")}
    out["ornaments present"] = ornaments
    keeps = all(o["quarter"] >= ORNAMENTS and o["quarter"] > o["masked"] and out["prompts"][n]["quarter"]["recognizable"] == "yes" for n, o in ornaments.items())
    out["partial strength keeps the ornament"] = keeps
    out["partial strength improves the tradeoff"] = keeps and len(reach["quarter"]) >= ENOUGH and len(confirmed) >= ENOUGH
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "pack", "score"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    for name in ("weights", "text-encoder", "tokenizer", "vae", "zip", "labels", "key"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--checks", type=Path, help="run: checks that an earlier start stored, so they are not computed again")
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
        return run(args, plan)
    if args.command == "pack":
        print(pack(args.out, args.zip, plan))
        return 0
    rows = [[json.loads(x) for x in (args.labels / f"rater-{args.rater}-pass-{k}.jsonl").read_text("utf-8").splitlines() if x] for k in (1, 2, 3)]
    print(json.dumps(score(*rows, load(args.key), plan), indent=1, ensure_ascii=False))
    return 0


def run(args, plan: Mapping) -> int:
    shares = Shares(plan)
    shares.path = args.out / RUN_ID / "shares.json"
    stored = getattr(args, "checks", None)
    if stored:
        found = json.loads(stored.read_text("utf-8"))
        if set(found["prompts"]) != set(plan["prompts"]):
            raise ValueError("the stored checks belong to other prompts")
    return flow_images.run(args, plan, RUN_ID, shares.jobs, {}, (lambda *_: judged(found)) if stored else compare)


if __name__ == "__main__":
    sys.exit(main())
