"""Does the encoder's own seeded choice, read back through its embedding matrix, reach a Turbo image?

Arms: ``generic`` the prompt alone, ``strongest`` the rows of the strongest tokens behind the prompt, ``text`` the same answer as
ordinary prompt text (the control), ``mixed`` weighted means of all embeddings at one temperature. All arms use the complete
encoder pass of the image model, with its layout and closing rows.

Order: ``run`` (choices, comparison of the paths, fixed allocation, images), ``pack``, ``score``.
No answer that is known from the plan reaches the run. Protocol: ``docs/experiments/krea2-recurrence-images.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import control_images, flow_images, relations, residual, transfer
from semantic_expansion.slots import encoder_recurrence as recurrence
from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots.control_images import far

RUN_ID = "krea2-recurrence-images.turbo"
PLAN = contract.ROOT / "experiments" / "recurrence-images.json"
SEEDED = before.FOLDER / "seeded.json"
GENERIC, HARD, TEXT, MIXED = ARMS = ("generic", "strongest", "text", "mixed")
PLACE = ", "  # stands between the prompt and the rows, chosen in the encoder test on training categories


def draw_categories(judged: Sequence[int], entries, salt: str, count: int) -> list[int]:
    """In a hash order, one category for each domain. Nothing about the answers enters."""
    out, seen = [], set()
    for c in sorted(judged, key=lambda c: hashlib.sha256(f"{salt}{c}".encode()).hexdigest()):
        if entries[c]["domain"] not in seen:
            seen.add(entries[c]["domain"])
            out.append(c)
    return out[:count]


# The conditioning


class Layout:
    """The encoder pass of the image model for token ids and continuous rows: ``[template | prompt | rows | padding | closing rows]``."""

    def __init__(self, text, length: int):
        self.text, self.length = text, length
        model = text.text_encoder
        self.model = getattr(model, "language_model", model)
        self.table = self.model.embed_tokens.weight
        self.start, self.tail = list(text.tokenizer(text.PREFIX).input_ids), list(text.tokenizer(text.SUFFIX).input_ids)
        self.pad = getattr(text.tokenizer, "pad_token_id", None) or 0

    def ids(self, words: str) -> list[int]:
        found = list(self.text.tokenizer(self.text.PREFIX + words).input_ids)
        if found[: len(self.start)] != self.start:
            raise ValueError(f"{words!r} changes the template")
        return found[len(self.start) :]

    @torch.no_grad()
    def __call__(self, ids: Sequence[int], rows: torch.Tensor | None = None) -> krea2.TextConditioning:
        count = 0 if rows is None else len(rows)
        head = self.start + list(ids)
        middle = len(self.start) + self.length - len(self.tail)
        tokens = torch.tensor([head + [self.pad] * (middle - len(head)) + self.tail], device=self.table.device)
        x = self.table[tokens].clone()
        if count:
            x[0, len(head) : len(head) + count] = rows.to(x)
        mask = torch.ones(tokens.shape, dtype=torch.bool, device=tokens.device)
        mask[:, len(head) + count : middle] = False
        places = (mask.long().cumsum(-1) - 1).clamp(min=0)[None].expand(3, -1, -1)
        states = self.model(inputs_embeds=x, attention_mask=mask, position_ids=places, output_hidden_states=True).hidden_states
        skip = len(self.start)
        return krea2.TextConditioning(torch.stack([states[i] for i in krea2.TAP_LAYERS], 2)[:, skip:], mask[:, skip:])


@torch.no_grad()
def choices(sampler, layout: Layout, categories: Sequence[int], entries, plan: Mapping) -> dict:
    """The seeded request and its feedback, as in the encoder test. Row 0 is the request without a change."""
    tokenizer, old = sampler.text.tokenizer, json.loads(before.PLAN.read_text("utf-8"))
    strength = {r["category"]: r["strength"] for r in json.loads(SEEDED.read_text("utf-8"))}
    site = recurrence.Loop(layout.model, tokenizer)
    site.wording = sites.WORDINGS[old["wording"]]
    table = site.table.float()
    basis = recurrence.Basis(table, site.ends, min(len(tokenizer) if hasattr(tokenizer, "__len__") else len(table), len(table)))
    ways = before.pushes(old, table.shape[1])[[s - 1 for s in plan["semantic_seeds"]]]
    out = {}
    for c in categories:
        ids, at = site.place([entries[c]["prompt"]])
        norm = site.norms(ids, at, old["site"])
        delta = torch.cat([torch.zeros(1, table.shape[1]), ways * strength[c]]).to(site.device) * norm
        size = len(delta)
        state, store = site.begin(ids.repeat_interleave(size, 0), (old["site"], at.repeat_interleave(size, 0), delta))
        out[c] = {HARD: site.feed(state, store, basis, None, plan["rows"]), MIXED: site.feed(state, store, basis, plan["temperature"], plan["rows"])}
        share = site._logits(state).softmax(-1).topk(5)
        out[c]["first"] = [[[tokenizer.decode([t]), round(p, 4)] for t, p in zip(a, b)] for a, b in zip(share.indices.tolist(), share.values.tolist())]
    return out


def answer(tokenizer, got: Mapping, i: int) -> str:
    return tokenizer.decode(got["top"][i, : int(got["stop"][i])].tolist())


def described(tokenizer, found: Mapping, plan: Mapping) -> dict:
    out = {}
    for c, got in found.items():
        for i, seed in enumerate((0, *plan["semantic_seeds"])):
            out[f"{c}.{seed}"] = {"five strongest first tokens": got["first"][i]} | {arm: {
                "answer": answer(tokenizer, got[arm], i), "tokens": got[arm]["top"][i, : int(got[arm]["stop"][i])].tolist(), "rows": int(got[arm]["stop"][i]), "ended by itself": bool(got[arm]["ended"][i]),
                "measures of each row": [dict(zip(recurrence.MEASURES, (round(v, 4) for v in row))) for row in got[arm]["notes"][i, : int(got[arm]["stop"][i])].tolist()],
            } for arm in (HARD, MIXED)}  # fmt: skip
    return out


# The first step, which also compares the paths


@torch.no_grad()
def first_step(sampler, cond: krea2.TextConditioning, seed: int) -> dict:
    """The latents after one native step, its velocity, and the text rows behind the projector and the refiner."""
    config, seen, kept = sampler.config, [], []
    fusion = sampler.transformer.text_fusion
    hooks = [fusion.projector.register_forward_hook(lambda _m, _a, out: seen.append(out[..., 0].float().cpu())), fusion.register_forward_hook(lambda _m, _a, out: seen.append(out.float().cpu()))]
    try:
        noise = krea2.initial_noise([seed], config, sampler.dtype, sampler.device)
        latents = krea2.denoise(sampler.transformer, noise, config.sigmas()[:2], config, cond, on_step=lambda _i, _t, v: kept.append(v.float().cpu()))
    finally:
        for h in hooks:
            h.remove()
    return {"latents": latents, "velocity": kept[0], "projector": seen[0][0], "refiner": seen[1][0], "taps": cond.embeds[0].float().cpu(), "mask": cond.mask[0].cpu(), "cond": cond, "seed": seed}


def compare(a: Mapping, b: Mapping, prompt: int, tail: int) -> dict:
    """``a`` against ``b``: the prompt rows, the last row of the answer and the closing rows. The last one before the padding ends the answer."""
    ends = [int(x["mask"][:-tail].sum()) for x in (a, b)]

    def parts(place):
        x, y = a[place], b[place]
        rows = {"prompt": (x[:prompt], y[:prompt]), "closing rows": (x[-tail:], y[-tail:])}
        if min(ends) > prompt:
            rows["last row of the answer"] = (x[ends[0] - 1], y[ends[1] - 1])
        return rows

    return {
        "rows before the padding": ends, "first velocity": far(a["velocity"], b["velocity"]),
        **{f"behind the {place}": {k: far(*v) for k, v in parts(place).items()} for place in ("projector", "refiner")},
        "12 encoder layers": {k: [far(x[..., i, :], y[..., i, :]) for i in range(x.shape[-2])] for k, (x, y) in parts("taps").items()},
    }  # fmt: skip


def largest(x) -> float:
    """The largest difference in a comparison, without the row counts."""
    if isinstance(x, Mapping):
        return max(largest(v) for k, v in x.items() if k != "rows before the padding")
    return max(map(largest, x)) if isinstance(x, list) else float(x)


def allocate(equivalent: bool, same: Mapping[tuple[str, int], bool], plan: Mapping) -> list[tuple[int, str, int, int]]:
    """Category, arm, semantic seed (0 for the generic prompt) and diffusion seed, in the order of drawing.

    ``same``: whether both semantic seeds of a category give one conditioning in an arm. Such an image is drawn once and counts for both.
    Images that become free go to the mixed rows of the second semantic seed, in the order of the categories."""
    noise, cats, (one, two) = plan["evaluation"]["image_seeds"], plan["categories"], plan["semantic_seeds"]
    if equivalent:
        return [(c, arm, 0 if arm == GENERIC else s, n) for s, n in zip((one, two), noise) for c in cats for arm in (GENERIC, HARD, MIXED)]
    jobs = [(c, arm, 0 if arm == GENERIC else one, noise[0]) for c in cats for arm in ARMS]
    jobs += [(c, arm, two, noise[0]) for c in cats for arm in (HARD, TEXT) if not same[arm, c]]
    jobs += [(c, MIXED, two, noise[0]) for c in cats if not same[MIXED, c]][: plan["images"] - len(jobs)]
    return jobs


def key_of(c: int, arm: str, semantic: int, noise: int) -> str:
    return f"{c}.{arm}{semantic or ''}.n{noise}"


def run(args, plan: Mapping, sampler=None, entries=None) -> int:
    budget, run_dir = transfer.Budget(args.minutes, reserve=3.0), args.out / RUN_ID
    if run_dir.exists():
        raise FileExistsError(f"{run_dir.name} exists; one run is allowed")
    entries = entries or relations.load(relations.ENTRIES)
    if set(plan["categories"]) & residual.reserved(entries):
        raise ValueError("a reserved category would be read")
    (run_dir / "images").mkdir(parents=True)
    timing: dict = {}
    write = lambda name, data: (run_dir / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", "utf-8")  # noqa: E731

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
    found = choices(sampler, layout, plan["categories"], entries, plan)
    write("choices.json", described(tokenizer, found, plan))
    log("choices of the encoder recorded")

    noise, tail = plan["evaluation"]["image_seeds"], len(layout.tail)
    conds, steps, paths = {}, {}, {"pairs": {}}
    for c in plan["categories"]:
        prompt = entries[c]["prompt"]
        conds[c, GENERIC, 0] = layout(layout.ids(prompt))
        for i, s in enumerate(plan["semantic_seeds"], 1):
            for arm in (HARD, MIXED):
                conds[c, arm, s] = layout(layout.ids(prompt + PLACE), found[c][arm]["rows"][i, : int(found[c][arm]["stop"][i])])
            conds[c, TEXT, s] = sampler.text.encode([f"{prompt}{PLACE}{answer(tokenizer, found[c][HARD], i).strip()}"])

    def step(job: tuple[int, str, int, int]) -> dict:
        if job not in steps:
            steps[job] = first_step(sampler, conds[job[:3]], job[3])
        return steps[job]

    # The floor: the same text again, in another batch, and as token ids through the layout of this module
    c, s = plan["categories"][0], plan["semantic_seeds"][0]
    prompt, own = entries[c]["prompt"], found[c][HARD]
    said = f"{prompt}{PLACE}{answer(tokenizer, own, 1).strip()}"
    base, count = step((c, TEXT, s, noise[0])), len(layout.ids(prompt))
    again = first_step(sampler, sampler.text.encode([said]), noise[0])
    paths["floor"] = {"the same text again": compare(again, base, count, tail), "the same text as token ids": compare(first_step(sampler, layout(layout.ids(said)), noise[0]), base, count, tail)}
    listed = layout(layout.ids(prompt + PLACE) + own["top"][1, : int(own["stop"][1])].tolist())
    hard = step((c, HARD, s, noise[0]))
    paths["strongest rows against their own token ids"] = compare(hard, first_step(sampler, listed, noise[0]), count, tail)
    if paths["floor"]["the same text as token ids"]["first velocity"] > plan["layout_limit"]:
        write("paths.json", paths)
        log("stopped: this layout does not repeat the native text path")
        return 1
    floor = largest(paths["floor"])
    limit = plan["equivalent"]["times_the_floor"] * floor
    for c in plan["categories"]:
        prompt = entries[c]["prompt"]
        count, generic = len(layout.ids(prompt)), step((c, GENERIC, 0, noise[0]))
        for i, s in enumerate(plan["semantic_seeds"], 1):
            a, b, m = (step((c, arm, s, noise[0])) for arm in (HARD, TEXT, MIXED))
            ids = [layout.ids(prompt + PLACE) + found[c][HARD]["top"][i, : int(found[c][HARD]["stop"][i])].tolist(), layout.ids(f"{prompt}{PLACE}{answer(tokenizer, found[c][HARD], i).strip()}")]
            row = {"tokens, strongest": list(words(ids[0])), "tokens, text": list(words(ids[1])), "same tokens": ids[0] == ids[1], "same mask": bool(torch.equal(a["mask"], b["mask"])), "strongest against text": compare(a, b, count, tail), "mixed against strongest": compare(m, a, count, tail)}
            row["first velocity against the generic prompt"] = {arm: far(x["velocity"], generic["velocity"]) for arm, x in ((HARD, a), (TEXT, b), (MIXED, m))}
            row["equivalent"] = row["same tokens"] and largest(row["strongest against text"]) <= limit
            paths["pairs"][f"{c}.{s}"] = row
    equivalent = all(r["equivalent"] for r in paths["pairs"].values())
    one, two = plan["semantic_seeds"]
    same = {(arm, c): bool(torch.equal(conds[c, arm, one].mask, conds[c, arm, two].mask) and torch.equal(conds[c, arm, one].embeds, conds[c, arm, two].embeds)) for arm in (HARD, TEXT, MIXED) for c in plan["categories"]}
    jobs = allocate(equivalent, same, plan)
    paths |= {"largest difference of the floor": floor, "limit": limit, "strongest tokens and text are equivalent": equivalent, "one conditioning for both semantic seeds": {f"{c}.{arm}": v for (arm, c), v in same.items()}, "images": [key_of(*j) for j in jobs]}
    write("paths.json", paths)
    for j in [j for j in steps if j not in jobs]:
        del steps[j]
    log(f"paths compared, {'equivalent' if equivalent else 'different'}: {len(jobs)} images")

    done, longest, config = 0, 0.0, sampler.config
    with torch.no_grad():
        for job in jobs:
            if budget.elapsed() + 1.15 * longest + budget.reserve > budget.end - budget.started:
                log(f"stopped after {done} of {len(jobs)} images: the time limit is near")
                break
            began, key = time.monotonic(), key_of(*job)
            latents = krea2.denoise(sampler.transformer, step(job)["latents"], config.sigmas()[1:], config, conds[job[:3]])
            ok = bool(latents.isfinite().all())
            row = {"schema_version": "1.0", "image_id": f"{RUN_ID}.{key}", "run_id": RUN_ID, "prompt_id": key, "seed": job[3], "status": "ok" if ok else "failed", "failure": None if ok else "non-finite output",
                   "path": None, "sha256": None, "batch_id": f"batch.{key}", "batch_size": 1, "batch_index": 0, "wall_time_s": 0.0}  # fmt: skip
            if ok:
                path = Path("images") / f"{key}.png"
                sampler.decoder.decode(latents, config)[0].save(run_dir / path, compress_level=1)
                row |= {"path": path.as_posix(), "sha256": hashlib.sha256((run_dir / path).read_bytes()).hexdigest()}
            del steps[job]
            longest = max(longest, time.monotonic() - began)
            row["wall_time_s"] = round(time.monotonic() - began, 4)
            records.append("image", run_dir / "images.jsonl", [row])
            done += 1
            log(f"images: {done} of {len(jobs)}, {budget.elapsed():.0f} s in total")
    if str(sampler.device).startswith("cuda"):
        write("memory.json", {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    log(f"done: {done} images")
    return 0


# Blind copies


def pack(run_dir: Path, target: Path, plan: Mapping, size: int = 768) -> str:
    rows = [(run_dir / r["path"], r["sha256"], r["prompt_id"]) for r in records.load("image", run_dir / "images.jsonl") if r["path"]]
    about, noise = plan["judgment only"], plan["evaluation"]["image_seeds"][0]
    prompts = {k: about[k.partition(".")[0]]["prompt"] for _, _, k in rows}
    return control_images.blind(rows, run_dir, target, noise, prompts, size, {about[str(c)]["prompt"]: key_of(c, GENERIC, 0, noise) for c in plan["categories"]})


# Result


def kind_of(label: Mapping) -> str | None:
    """The valid specific kind of the main object."""
    return label["kind"] if label["in_category"] == "yes" and label["valid"] and label["level"] in flow_images.SPECIFIC and not label["invented"] and not label["hybrid"] else None


def score(first: Sequence[Mapping], second: Sequence[Mapping], third: Sequence[Mapping], key: Mapping, paths: Mapping, chosen: Mapping, plan: Mapping) -> dict:
    """``first``: every image alone. ``second``: every name of the category for every image. ``third``: beside the generic image."""
    at = {w["prompt_id"]: i for i, w in key["images"].items()}
    open_, named, beside = {r["image_id"]: r for r in first}, {(r["image_id"], r["name"].lower()): r for r in second}, {r["image_id"]: r for r in third}
    drawn = sorted({int(k.rpartition(".n")[2]) for k in at})
    one, two = plan["semantic_seeds"]
    noise_of = {one: drawn[0], two: drawn[-1]}
    out: dict = {"requests": {}, "arms": {}, "categories": {}}
    for c in plan["categories"]:
        about = plan["judgment only"][str(c)]
        seen = {n: open_[at[key_of(c, GENERIC, 0, n)]] for n in drawn if key_of(c, GENERIC, 0, n) in at}
        known = {k for x in seen.values() if (k := kind_of(x))}
        out["categories"][str(c)] = {"prompt": about["prompt"], "generic": {n: {"kind": x["kind"], "level": x["level"], "valid": x["valid"]} for n, x in seen.items()}}
        for n, s in enumerate((one, two)):
            for arm in (HARD, TEXT, MIXED):
                image = at.get(key_of(c, arm, s, noise_of[s]))
                repeated = image is None and paths["one conditioning for both semantic seeds"][f"{c}.{arm}"]
                image = at.get(key_of(c, arm, one, noise_of[one])) if repeated else image
                if image is None:
                    continue
                source = MIXED if arm == MIXED else HARD
                a, letter = about["choices"][source][n], about["letters"][source][n]
                if chosen[f"{c}.{s}"][source]["answer"].strip() != a:
                    a, letter = chosen[f"{c}.{s}"][source]["answer"].strip(), "?"
                x, target = open_[image], named.get((image, a.lower()), {})
                plain = named.get((at[key_of(c, GENERIC, 0, noise_of[s])], a.lower()), {})
                kind = kind_of(x)
                out["requests"][f"{c}.{s}.{arm}"] = {
                    "category": str(c), "arm": arm, "semantic seed": s, "answer": a, "letter of the answer": letter, "image counted for both seeds": repeated,
                    "answer recognizable": target.get("recognizable"), "form of the answer": target.get("morphology"), "answer recognizable in the generic image": plain.get("recognizable"),
                    "kind": x["kind"], "valid kind": kind, "new kind": kind if kind and kind not in known else None, **{k: x[k] for k in ("in_category", "hybrid", "invented", "morphology", "quality", "others", "background")}, "beside": beside.get(image),
                }  # fmt: skip
    rows = list(out["requests"].values())
    for arm in (HARD, TEXT, MIXED):
        for label, own in {"all requests": [r for r in rows if r["arm"] == arm], "first semantic seed": [r for r in rows if r["arm"] == arm and r["semantic seed"] == one]}.items():
            good = [r for r in own if r["letter of the answer"] == "V"]
            told = [r for r in good if r["answer recognizable in the generic image"] != "yes"]
            yes = lambda v: sum(r["answer recognizable"] == "yes" for r in v)  # noqa: E731
            out["arms"].setdefault(arm, {})[label] = {
                "requests": len(own), "answer recognizable": yes(own), "valid answers": len(good), "valid answer recognizable": yes(good), "valid answers that the generic image does not show": len(told), "of these recognizable": yes(told),
                "valid kind": sum(bool(r["valid kind"]) for r in own), "different valid kinds": len({(r["category"], r["valid kind"]) for r in own if r["valid kind"]}), "new kinds": len({(r["category"], r["new kind"]) for r in own if r["new kind"]}), "categories with a new kind": len({r["category"] for r in own if r["new kind"]}),
                "in category": sum(r["in_category"] == "yes" for r in own), "hybrid": sum(r["hybrid"] for r in own), "invented": sum(r["invented"] for r in own), "correct form": sum(r["morphology"] == "correct" for r in own), "good quality": sum(r["quality"] == "good" for r in own),
            }  # fmt: skip
    out["verdict"] = verdict(out["arms"], rows)
    return out


def verdict(arms: Mapping, rows: Sequence[Mapping]) -> dict:
    hard, text = arms[HARD]["all requests"], arms.get(TEXT, {}).get("all requests")
    key = "valid answers that the generic image does not show"
    if hard[key] < 4:
        path = "not testable: the encoder mostly chose what the generic image shows already"
    elif text and text["requests"] and text["of these recognizable"] * 2 < text[key]:
        path = "the control fails, no statement"
    elif not text or not text["requests"]:
        path = "the choice arrives" if hard["of these recognizable"] * 2 >= hard[key] else "the choice mostly does not arrive"
    else:
        path = "the choice arrives as well as the text" if hard["of these recognizable"] >= text["of these recognizable"] - 1 else "the rows lose the choice against the text"
    n = hard["categories with a new kind"]
    pairs = {(r["category"], r["semantic seed"]): r for r in rows if r["arm"] == HARD}
    both = [(r, pairs[k]) for r in rows if r["arm"] == MIXED and (k := (r["category"], r["semantic seed"])) in pairs]
    gain = sum(bool(a["new kind"]) - bool(b["new kind"]) for a, b in both)
    return {"transmission": path, "coverage": "wider" if n >= 3 else "partly wider" if n else "not wider", "mixed rows": "better" if gain >= 2 and sum(bool(a["valid kind"]) - bool(b["valid kind"]) for a, b in both) >= 0 else "worse" if gain <= -2 else "no difference shown"}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "pack", "score"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    for name in ("weights", "text-encoder", "tokenizer", "vae", "zip", "labels"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--rater", default="a")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--minutes", type=float, default=4.75, help="limit for the whole process, loading included")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda path: json.loads(path.read_text("utf-8"))  # noqa: E731
    plan = load(args.plan)
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    needed = {"run": ("weights", "text_encoder", "tokenizer", "vae"), "pack": ("zip",), "score": ("labels",)}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "run":
        return run(args, plan)
    if args.command == "pack":
        print(pack(args.out / RUN_ID, args.zip, plan))
        return 0
    rows = [[json.loads(x) for x in (args.labels / f"rater-{args.rater}-pass-{k}.jsonl").read_text("utf-8").splitlines() if x] for k in (1, 2, 3)]
    print(json.dumps(score(*rows, *(load(args.labels / f"{n}.json") for n in ("key", "paths", "choices")), plan), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
