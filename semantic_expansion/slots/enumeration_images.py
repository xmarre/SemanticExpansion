"""Does Krea 2 draw the kinds that only the encoder's own list reaches?

Arms: ``generic`` the prompt alone, ``single`` ordinary single answers, ``list`` names from the first places of the list. The answers are
saved ones. Their token ids stand behind the prompt and pass through the complete encoder of the image model, equally in both arms.

Order: ``draw`` (fixes categories, places and names, CPU), ``run`` (images), ``pack``, ``score``.
Protocol: ``docs/experiments/krea2-enumeration-images.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import control_images, enumeration, relations, residual, transfer
from semantic_expansion.slots import every_token as single
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots.control_images import far
from semantic_expansion.slots.recurrence_images import PLACE, Layout, kind_of

RUN_ID = "krea2-enumeration-images.turbo"
PLAN = contract.ROOT / "experiments" / "enumeration-images.json"
DRAWS = contract.ROOT / "experiments" / "enumeration-images-draws.json"
GENERIC, SINGLE, LIST = ARMS = ("generic", "single", "list")


def draw(plan: Mapping, got: Mapping, saved: Mapping, score: Mapping, label: Mapping) -> dict:
    """The first narrow categories in the random order of the encoder run. Nothing about their lists enters."""
    ref = plan["reference"]
    narrow = [k for k, r in got.items() if r["part"] == single.UNSEEN and score["by category"][k][ref][0] <= plan["narrow"]]
    out = {}
    for k in narrow[: plan["categories"]]:
        r, s = got[k], saved[k]
        plain = [single.text(s, j) for j in s["arms"][ref]]
        look = lambda t, own=label[k]: own[last.words(t)]
        items = enumeration.different(r["list"]["items"])[: plan["places"]]
        g = np.random.default_rng([plan["seed"], single.shift(k, 2**31)])

        def about(name: str, a: Mapping | None, place: int | None, plain=plain, look=look) -> dict:
            x = look(name)
            extra = a["ordinary request: log chance, first token against the strongest"] if a else None
            return {"answer": name, "place": place, "letter": x[0], "identity": x[1], "visual kind": x[2], "times in 48 single answers": sum(last.words(t) == last.words(name) for t in plain), "times its visual kind in 48 single answers": sum(bool(x[2]) and look(t)[2] == x[2] for t in plain if t != last.UNFINISHED),
                    **({"probability in the single request": float(np.exp(extra[0])), "first token inside the gate of the single request": bool(extra[1] >= np.log(0.01))} if extra else {})}  # fmt: skip

        places = [int(i) for i in g.integers(len(items), size=plan["draws"][LIST])]
        chosen = {SINGLE: [about(t, next((a for a in items if last.words(a["text"]) == last.words(t)), None), None) for t in plain[: plan["draws"][SINGLE]]], LIST: [about(items[i]["text"], items[i], i + 1) for i in places]}
        used = {last.words(x["answer"]) for v in chosen.values() for x in v}
        kinds = {x["visual kind"] for v in chosen.values() for x in v}
        spare = []
        for a in enumeration.different(r["list"]["items"]):
            x = look(a["text"])
            if x[0] == "V" and last.words(a["text"]) not in used and x[2] not in kinds and len(spare) < plan["other_names"]:
                spare.append(a["text"])
                kinds.add(x[2])
        out[k] = {"prompt": r["prompt"], **chosen, "names nobody chose": spare}
    return out


def names_of(about: Mapping) -> list[str]:
    return sorted({x["answer"].lower(): x["answer"] for x in (*about[SINGLE], *about[LIST])}.values()) + about["names nobody chose"]


def allocate(draws: Mapping, plan: Mapping) -> list[tuple[str, str, int]]:
    """Category, arm and draw. Draw 1 of every category comes first, so an early stop loses the third list draw."""
    return [(c, arm, i) for i in range(1, plan["draws"][LIST] + 1) for c in draws for arm in ARMS if i <= plan["draws"][arm]]


def key_of(c: str, arm: str, i: int) -> str:
    return f"{c}.{arm}{i}"


def run(args, plan: Mapping, draws: Mapping, sampler=None, entries=None) -> int:
    budget, run_dir = transfer.Budget(args.minutes, reserve=3.0), args.out / RUN_ID
    if run_dir.exists():
        raise FileExistsError(f"{run_dir.name} exists; one run is allowed")
    entries = entries or relations.load(relations.ENTRIES)
    if {int(c) for c in draws} & residual.reserved(entries):
        raise ValueError("a reserved category would be read")
    (run_dir / "images").mkdir(parents=True)
    timing: dict = {}
    write = lambda name, data: (run_dir / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", "utf-8")

    def log(text: str) -> None:
        print(text, flush=True)
        (run_dir / "progress.txt").write_text(text + "\n")
        timing[text] = round(budget.elapsed(), 1)
        write("timing.json", timing)

    if sampler is None:
        from semantic_expansion.baseline import ARMS as MODELS
        from semantic_expansion.baseline import Krea2Sampler

        sampler = Krea2Sampler(MODELS["turbo-native"], {"turbo": str(args.weights)}, str(args.text_encoder), str(args.tokenizer), str(args.vae), device=args.device)
        write("manifest.json", records.validate("run_manifest", {**sampler.manifest(RUN_ID, plan["evaluation"]["image_seeds"], contract.ROOT), "experiment_id": RUN_ID.partition(".")[0]}))
    log("loaded")
    layout, tokenizer = Layout(sampler.text, plan["text_rows"]), sampler.text.tokenizer
    words = getattr(tokenizer, "convert_ids_to_tokens", list)
    conds, states = {}, {}
    prompt = next(iter(draws.values()))["prompt"]
    native, own = sampler.text.encode([prompt]), layout(layout.ids(prompt))
    states["generic text, own layout against the native one"] = far(own.embeds[0].float().cpu(), native.embeds[0].float().cpu())
    if states["generic text, own layout against the native one"] > plan["layout_limit"]:
        write("conditioning.json", states)
        log("stopped: this layout does not repeat the native text path")
        return 1
    for c, about in draws.items():
        conds[c, GENERIC, 1] = layout(layout.ids(about["prompt"]))
        for arm in (SINGLE, LIST):
            for i, x in enumerate(about[arm], 1):
                ids = list(tokenizer(x["answer"]).input_ids)
                kept = ids[: plan["rows"]]
                conds[c, arm, i] = layout(layout.ids(about["prompt"] + PLACE) + kept)
                states[key_of(c, arm, i)] = {"answer": x["answer"], "tokens": list(words(kept)), "count": len(ids), "over four": len(ids) > 4, "cut": len(ids) > plan["rows"], "rows before the padding": int(conds[c, arm, i].mask.sum()) - len(layout.tail)}
    jobs, noise = allocate(draws, plan), plan["evaluation"]["image_seeds"]
    write("conditioning.json", states)
    log(f"conditioning ready: {len(jobs)} images")

    longest, config, done = 0, sampler.config, 0
    with torch.no_grad():
        for job in jobs:
            if budget.elapsed() + 1.15 * longest + budget.reserve > budget.end - budget.started:
                log(f"stopped after {done} of {len(jobs)} images: the time limit is near")
                break
            began, key, seed = time.monotonic(), key_of(*job), noise[job[2] - 1]
            latents = krea2.denoise(sampler.transformer, krea2.initial_noise([seed], config, sampler.dtype, sampler.device), config.sigmas(), config, conds[job])
            ok = bool(latents.isfinite().all())
            row = {"schema_version": "1.0", "image_id": f"{RUN_ID}.{key}", "run_id": RUN_ID, "prompt_id": key, "seed": seed, "status": "ok" if ok else "failed", "failure": None if ok else "non-finite output",
                   "path": None, "sha256": None, "batch_id": f"batch.{key}", "batch_size": 1, "batch_index": 0, "wall_time_s": 0.0}  # fmt: skip
            if ok:
                path = Path("images") / f"{key}.png"
                sampler.decoder.decode(latents, config)[0].save(run_dir / path, compress_level=1)
                row |= {"path": path.as_posix(), "sha256": hashlib.sha256((run_dir / path).read_bytes()).hexdigest()}
            longest = max(longest, time.monotonic() - began)
            row["wall_time_s"] = round(time.monotonic() - began, 4)
            records.append("image", run_dir / "images.jsonl", [row])
            done += 1
            log(f"images: {done} of {len(jobs)}, {budget.elapsed():.0f} s in total")
    if str(sampler.device).startswith("cuda"):
        write("memory.json", {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    log(f"done: {done} images")
    return 0


def pack(run_dir: Path, target: Path, plan: Mapping, draws: Mapping, size: int = 768) -> str:
    rows = [(run_dir / r["path"], r["sha256"], r["prompt_id"]) for r in records.load("image", run_dir / "images.jsonl") if r["path"]]
    prompts = {k: draws[k.partition(".")[0]]["prompt"] for _, _, k in rows}
    return control_images.blind(rows, run_dir, target, plan["evaluation"]["image_seeds"][0], prompts, size, {a["prompt"]: key_of(c, GENERIC, 1) for c, a in draws.items()})


def score(first: Sequence[Mapping], second: Sequence[Mapping], third: Sequence[Mapping], key: Mapping, draws: Mapping, plan: Mapping) -> dict:
    """``first``: every image alone, with one string for one visual kind inside a category. ``second``: every name for every image. ``third``: beside the generic image."""
    at = {w["prompt_id"]: i for i, w in key["images"].items()}
    open_, named, beside = {r["image_id"]: r for r in first}, {(r["image_id"], r["name"].lower()): r for r in second}, {r["image_id"]: r for r in third}
    requests, categories = {}, {}
    for c, about in draws.items():
        base = open_[at[key_of(c, GENERIC, 1)]]
        shown: dict = {SINGLE: [], LIST: []}
        for arm in (SINGLE, LIST):
            for i, x in enumerate(about[arm], 1):
                image = at.get(key_of(c, arm, i))
                if image is None:
                    continue
                r, kind = open_[image], kind_of(open_[image])
                shown[arm].append(kind)
                a = named[image, x["answer"].lower()]
                requests[key_of(c, arm, i)] = {
                    **x, "category": c, "arm": arm, "draw": i, "recognizable": a["recognizable"], "form of the answer": a["morphology"], "answer recognizable in the generic image": named[at[key_of(c, GENERIC, 1)], x["answer"].lower()]["recognizable"],
                    "kind": r["kind"], "valid kind": kind, "another valid kind than the answer": kind if a["recognizable"] != "yes" else None, "beyond the generic image": kind if kind != kind_of(base) else None, **{m: r[m] for m in ("in_category", "hybrid", "invented", "morphology", "quality", "others", "background", "note")}, "beside": beside.get(image),
                }  # fmt: skip
        kinds = lambda v: len(set(v) - {None})
        pairs = [kinds(p) for p in combinations(shown[LIST], 2)]
        default = kind_of(base)
        categories[c] = {
            "prompt": about["prompt"], "generic": {k: base[k] for k in ("kind", "level", "valid", "quality")}, "kinds": shown, "two single answers": kinds(shown[SINGLE]), "two list draws, exact mean of all pairs": round(float(np.mean(pairs)), 3) if pairs else None, "first two list draws": kinds(shown[LIST][:2]), "three list draws": kinds(shown[LIST]),
            "list kinds beyond generic and single": sorted(set(shown[LIST]) - set(shown[SINGLE]) - {None, default}), "with the generic image: single, list pairs": [kinds([*shown[SINGLE], default]), round(float(np.mean([kinds([*p, default]) for p in combinations(shown[LIST], 2)])), 3) if pairs else None],
        }  # fmt: skip
    rows, out = list(requests.values()), {"requests": requests, "categories": categories, "arms": {}}
    yes = lambda v: sum(r["recognizable"] == "yes" for r in v)
    for arm in (SINGLE, LIST):
        own = [r for r in rows if r["arm"] == arm]
        good = [r for r in own if r["letter"] == "V"]
        groups = {"all choices": own, "valid choices": good, "valid, not shown by the generic image": [r for r in good if r["answer recognizable in the generic image"] != "yes"], "valid, kind never in 48 single answers": [r for r in good if not r["times its visual kind in 48 single answers"]], "valid, first token shut out": [r for r in good if r.get("first token inside the gate of the single request") is False]}
        out["arms"][arm] = {**{g: {"recognizable": yes(v), "of": len(v), "different answers": len({(r["category"], r["answer"].lower()) for r in v})} for g, v in groups.items()}, "end to end: valid choice, recognizable, correct form": [sum(r["recognizable"] == "yes" and r["form of the answer"] == "correct" for r in good), len(own)],
                            **{m: sum(f(r) for r in own) for m, f in (("valid specific kind in the image", lambda r: bool(r["valid kind"])), ("another valid kind", lambda r: bool(r["another valid kind than the answer"])), ("in category", lambda r: r["in_category"] == "yes"), ("hybrid", lambda r: r["hybrid"]), ("invented", lambda r: r["invented"]), ("correct form", lambda r: r["morphology"] == "correct"), ("good quality", lambda r: r["quality"] == "good"), ("same main object as generic", lambda r: (r["beside"] or {}).get("main_object") == "same"), ("secondary objects changed", lambda r: (r["beside"] or {}).get("secondary_objects") == "changed"))}}  # fmt: skip
    n = out["arms"][LIST]["valid choices"]
    more = [categories[c]["two list draws, exact mean of all pairs"] - categories[c]["two single answers"] for c in categories if categories[c]["two list draws, exact mean of all pairs"] is not None]
    rule = plan["rule"]
    out["verdict"] = {
        "rendering": "not testable" if n["of"] < rule["valid_choices"] else "drawn" if n["recognizable"] >= rule["drawn"] * n["of"] else "partly drawn" if 2 * n["recognizable"] >= n["of"] else "mostly not drawn",
        "coverage at two draws": {"mean, single and list": [round(float(np.mean([categories[c][m] for c in categories])), 3) for m in ("two single answers", "two list draws, exact mean of all pairs")], "categories more / same / fewer": [sum(x > 0 for x in more), sum(x == 0 for x in more), sum(x < 0 for x in more)], "reading": "wider" if sum(x > 0 for x in more) >= 3 and sum(more) > 0 else "partly wider" if sum(more) > 0 else "not wider"},
    }  # fmt: skip
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("draw", "run", "pack", "score"))
    for name in ("weights", "text-encoder", "tokenizer", "vae", "zip", "labels"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--rater", default="a")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--minutes", type=float, default=4.75, help="limit for the whole process, loading included")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda path: json.loads(path.read_text("utf-8"))
    lines = lambda path: [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]
    plan = load(PLAN)
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    if args.command == "draw":
        if DRAWS.exists():
            raise FileExistsError("the draws are fixed already")
        got = load(enumeration.FOLDER / "answers.json")
        sets = [last.read_labels(lines(f / a), lines(f / b)) for f, a, b in ((single.FOLDER, "labels-evaluation.jsonl", "blind-evaluation.jsonl"), (enumeration.FOLDER, "labels.jsonl", "blind.jsonl"))]
        made = draw(plan, got, load(single.FOLDER / "answers.json"), load(enumeration.FOLDER / "score.json"), {k: sets[0][k] | sets[1][k] for k in got})
        DRAWS.write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n", "utf-8")
        return 0
    draws = load(DRAWS)
    needed = {"run": ("weights", "text_encoder", "tokenizer", "vae"), "pack": ("zip",), "score": ("labels",)}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "run":
        return run(args, plan, draws)
    if args.command == "pack":
        print(pack(args.out / RUN_ID, args.zip, plan, draws))
        return 0
    rows = [lines(args.labels / f"rater-{args.rater}-pass-{k}.jsonl") for k in (1, 2, 3)]
    print(json.dumps(score(*rows, load(args.labels / "key.json"), draws, plan), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
