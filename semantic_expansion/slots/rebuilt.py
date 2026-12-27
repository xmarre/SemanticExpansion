"""Does Krea 2 Turbo draw an unseen plant from a rebuilt state?

The rows of a name are placed directly behind the projector of the text fusion, after one generic prompt. They are the
exact states, states that a closed-form rule wrote from a code, states of a trained constructor, or exact states with a
random error. Prompt rows, closing rows and noise are equal in all arms of one plant and seed.

Order: ``prepare`` (states and hashes, no GPU), ``run`` (images, with its own time limit), ``pack`` (shuffled copies for
blind labels), ``score``, ``explain`` (geometry of the placed rows, no GPU). Protocol: ``docs/experiments/krea2-rebuilt-states.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import torch

from semantic_expansion import contract, generate, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import alignment, learned_feedback, loop, selection, train, transfer, widths

RUN_ID = "krea2-rebuilt-states.turbo"
PLAN = contract.ROOT / "experiments" / "rebuilt-states.json"
ARMS = ("exact", "rule-all", "rule-512", "rows-512", "random")
LEVELS = {"confirmed": "C", "probable": "P", "ambiguous": "A"}


# States


def stored(base: Path, widths: Path, plan: Mapping) -> tuple[learned_feedback.States, dict[str, dict[str, torch.Tensor]], dict[str, int]]:
    """States of the first training, the exact and closed-form rows of every plant, and the row number of each name."""
    s, saved = learned_feedback.load_states(base / "states.pt"), torch.load(widths / "closed-form-states.pt", weights_only=True, map_location="cpu")
    known, rows, places = {k for k, u in zip(s.keys, s.used.tolist()) if u}, {}, {}
    for plant, name in plan["plants"].items():
        at = [i for i, (k, p) in enumerate(zip(saved["names"], saved["prompts"])) if k == name and p == plan["prompt"]]
        own = [i for i, (k, c) in enumerate(zip(s.keys, s.category.tolist())) if k == name and s.entries[c].prompt == plan["prompt"]]
        if len(at) != 1 or len(own) != 1 or name in known:
            raise ValueError(f"{name!r} is not exactly one unseen name of the prompt")
        found = {arm: saved["states"][key][at[0]] for arm, key in (("exact", "exact"), ("rule-all", "all"), ("rule-512", "512"))}
        if any(x is None for x in found.values()) or len({len(x) for x in found.values()}) != 1 or int(s.counts[own[0]]) < 3:
            raise ValueError(f"{name!r} has too few tokens or no closed-form states")
        rows[plant], places[plant] = {arm: x.float() for arm, x in found.items()}, own[0]
    return s, rows, places


def disturbed(exact: torch.Tensor, other: torch.Tensor, std: torch.Tensor, seed: int) -> torch.Tensor:
    """``exact`` with a random error. Each row gets an error as long as that of ``other``, with the usual spread of each value."""
    noise = torch.randn(exact.shape, generator=torch.Generator().manual_seed(seed)) * std
    return exact + noise / noise.norm(dim=-1, keepdim=True) * (other - exact).norm(dim=-1, keepdim=True)


def constructor(second: loop.SecondPass, s: learned_feedback.States, widths: Path) -> loop.Constructor:
    """The stored constructor with 512 input values."""
    saved = torch.load(widths / "constructor-512.pt", weights_only=True, map_location=second.device)
    module = learned_feedback.start_constructor(learned_feedback.Settings(**saved["settings"]), second, SimpleNamespace(basis=torch.empty(1, 128)), s, 512)
    module.load_state_dict(saved["module"])
    return module.eval()


@torch.no_grad()
def constructed(encoder: train.Encoder, s: learned_feedback.States, widths: Path, places: Mapping[str, int], prompt: str) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Rows that the constructor with 512 values writes, after the second encoder pass. Also the exact rows, read again."""
    second = loop.SecondPass(encoder, s.mean, s.std)
    module = constructor(second, s, widths)
    given = torch.load(widths / "inputs.pt", weights_only=True, map_location="cpu")["512"][list(places.values())].float()
    texts = [f"{prompt},"] * len(places)
    made = second(texts, module(selection.unit(given).to(second.device), second=second, prompts=second.read(texts)))[0]
    read, counts, _ = second.names(texts, [s.names[i] for i in places.values()])
    natural = lambda x: (x * second.std + second.mean).float().cpu()  # noqa: E731
    return {p: natural(x) for p, x in zip(places, made)}, {p: natural(x[:n]) for p, x, n in zip(places, read, counts.tolist())}


# Images


def conditions(text, prompt: str, states: Sequence[torch.Tensor]) -> tuple[krea2.TextConditioning, list[slice]]:
    """The prompt with a comma and free rows behind it. The closing rows come from the prompt alone in every arm."""
    before, tail = len(text.tokenizer(text.PREFIX).input_ids), text.prompt_template_encode_num_suffix_tokens
    first = len(text.tokenizer(text.PREFIX + f"{prompt},").input_ids) - before
    bare, comma = text.encode([prompt]), text.encode([f"{prompt},"])
    embeds, mask = comma.embeds.repeat(len(states), 1, 1, 1), comma.mask.repeat(len(states), 1)
    embeds[:, -tail:] = bare.embeds[:, -tail:]
    rows = [slice(first, first + len(x)) for x in states]
    for i, r in enumerate(rows):
        if r.stop > mask.shape[1] - tail or mask[i, r].any():
            raise ValueError("there is no free place behind the prompt")
        mask[i, r] = True
    return krea2.TextConditioning(embeds, mask), rows


def span(text, prompt: str, before: str, words: str) -> slice:
    """The rows of ``words`` behind ``before`` in ``prompt``, found in the tokens of the whole prompt."""
    start = len(text.tokenizer(text.PREFIX).input_ids)
    ids = lambda t: list(text.tokenizer(text.PREFIX + t).input_ids)[start:]  # noqa: E731
    whole, first, last = ids(prompt), ids(before), ids(before + words)
    if not prompt.startswith(before + words) or not len(first) < len(last) <= len(whole) or whole[: len(first)] != first or whole[: len(last)] != last:
        raise ValueError(f"{words!r} has no tokens of its own in {prompt!r}")
    return slice(len(first), len(last))


def without(cond: krea2.TextConditioning, rows: slice) -> krea2.TextConditioning:
    """``cond`` with ``rows`` closed in the mask. All numbers of the rows stay."""
    if not cond.mask[:, rows].all():
        raise ValueError("only open rows can be closed")
    mask = cond.mask.clone()
    mask[:, rows] = False
    return krea2.TextConditioning(cond.embeds, mask)


def hidden(text, cond: krea2.TextConditioning, leading: str) -> tuple[krea2.TextConditioning, int]:
    """``cond`` with the rows of ``leading`` closed in the mask. All numbers of the rows stay. Also gives their count."""
    count = len(text.tokenizer(text.PREFIX + leading).input_ids) - len(text.tokenizer(text.PREFIX).input_ids)
    if count < 1 or not cond.mask[:, : count + 1].all():
        raise ValueError(f"{leading!r} is not the open start of the conditioning")
    mask = cond.mask.clone()
    mask[:, :count] = False
    return krea2.TextConditioning(cond.embeds, mask), count


@contextlib.contextmanager
def placed(transformer, states: Sequence[torch.Tensor], rows: Sequence[slice]):
    """Replace the output of the projector at ``rows``, in every step."""

    def hook(_module, _args, out):
        if len(out) != len(states):
            raise ValueError(f"expected a batch of {len(states)}, got {len(out)}")
        out = out.clone()
        for i, (r, x) in enumerate(zip(rows, states)):
            out[i, r, :, 0] = x.to(out)
        return out

    handle = transformer.text_fusion.projector.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def draw(sampler, plan: Mapping, states: Mapping[str, Mapping[str, torch.Tensor]], run_dir: Path, budget, log: Callable[[str], None]) -> int:
    """One batch holds all arms of one plant and seed, so a stop leaves only complete comparisons."""
    (run_dir / "images").mkdir(parents=True, exist_ok=True)
    jobs = [(plant, seed) for seed in plan["evaluation"]["image_seeds"] for plant in ("generic", *plan["plants"])]
    total = len(plan["evaluation"]["image_seeds"]) * (1 + len(ARMS) * len(plan["plants"]))
    done, sets = 0, {p: conditions(sampler.text, plan["prompt"], [states[p][a] for a in ARMS]) for p in plan["plants"]}
    for plant, seed in jobs:
        if not budget.allows_batch():
            log(f"stopped after {done} of {total} images: the time limit is near")
            break
        began, names = time.monotonic(), ("generic",) if plant == "generic" else ARMS
        noise = krea2.initial_noise([seed], sampler.config, sampler.dtype, sampler.device).repeat(len(names), 1, 1)
        if plant == "generic":
            cond, change = sampler.text.encode([plan["prompt"]]), contextlib.nullcontext()
        else:
            cond, rows = sets[plant]
            change = placed(sampler.transformer, [states[plant][a] for a in ARMS], rows)
        with change:
            latents = krea2.denoise(sampler.transformer, noise, sampler.config.sigmas(), sampler.config, cond)
        finite, images = latents.isfinite().flatten(1).all(1).tolist(), sampler.decoder.decode(latents.nan_to_num(), sampler.config)
        found = []
        for i, (arm, image, ok) in enumerate(zip(names, images, finite)):
            key = "generic" if plant == "generic" else f"{plant}.{arm}"
            row = {"schema_version": "1.0", "image_id": f"{RUN_ID}.{key}.s{seed}", "run_id": RUN_ID, "prompt_id": key, "seed": seed, "status": "ok" if ok else "failed", "failure": None if ok else "non-finite output",
                   "path": None, "sha256": None, "batch_id": f"batch.{plant}.s{seed}", "batch_size": len(names), "batch_index": i, "wall_time_s": round(time.monotonic() - began, 4)}  # fmt: skip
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
    s, states, places = stored(args.base, args.widths, plan)
    sampler = Krea2Sampler(MODELS["turbo-native"], {"turbo": str(args.weights)}, str(args.text_encoder), str(args.tokenizer), str(args.vae), device=args.device)
    log("loaded")
    write("manifest.json", records.validate("run_manifest", {**sampler.manifest(RUN_ID, plan["evaluation"]["image_seeds"], contract.ROOT), "experiment_id": "krea2-rebuilt-states"}))
    made, again = constructed(train.Encoder(sampler.text, sampler.transformer.text_fusion), s, args.widths, places, plan["prompt"])
    checks = {}
    for k, plant in enumerate(plan["plants"]):
        x = states[plant]
        x |= {"rows-512": made[plant], "random": disturbed(x["exact"], x["rule-512"], s.std, k)}
        error = lambda a, x=x: float((x[a] - x["exact"]).norm() / x["exact"].norm())  # noqa: E731
        checks[plant] = {"tokens": len(x["exact"]), "relative error": {a: round(error(a), 4) for a in ("rule-all", "rule-512", "random")},
                         "exact states read again": round(float((again[plant] - x["exact"]).norm() / x["exact"].norm()), 5)}  # fmt: skip
    write("states.json", checks)
    torch.save(states, run_dir / "states.pt")
    if max(c["exact states read again"] for c in checks.values()) > 0.05:
        log("stopped: the encoder does not give the stored states again")
        return 1
    log("states ready")
    done = draw(sampler, plan, states, run_dir, budget, log)
    if args.device == "cuda":
        write("memory.json", {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    log(f"done: {done} images")
    return 0


# Result


def verdict(counts: Mapping[str, int], pairs: int) -> dict[str, str]:
    """``counts`` holds the images with the right plant among ``pairs`` images of the plants that can be judged."""
    if pairs < 6 or counts["exact"] < 0.75 * pairs:
        return dict.fromkeys(ARMS, "not read")
    word = lambda n: "draws the plant" if n >= 0.75 * pairs else "does not draw it" if n <= 1 else "undecided"  # noqa: E731
    return {arm: word(counts[arm]) for arm in ARMS}


def score(labels: Sequence[Mapping], key: Mapping, plan: Mapping) -> dict:
    """Join blind labels and key. A label row holds ``image_id`` and lists of plants for each level."""
    levels: dict[str, dict[str, dict[str, str]]] = {}
    for row in labels:
        where = key["images"][row["image_id"]]
        level = {p: next((letter for field, letter in LEVELS.items() if p in row[field]), "-") for p in plan["plants"]}
        levels.setdefault(where["prompt_id"], {})[str(where["seed"])] = level
    out: dict = {"levels": levels}
    for name, counted in (("confirmed", "C"), ("with probable", "CP")):
        hit = lambda prompt, plant: sum(x[plant] in counted for x in levels.get(prompt, {}).values())  # noqa: B023, E731
        # A plant that the exact states never draw, or that appears without a name, tells nothing about the other arms.
        judged = [p for p in plan["plants"] if hit(f"{p}.exact", p) and not hit("generic", p)]
        counts = {arm: sum(hit(f"{p}.{arm}", p) for p in judged) for arm in ARMS}
        wrong = {arm: sum(hit(f"{p}.{arm}", q) for p in judged for q in plan["plants"] if q != p) for arm in ARMS}
        pairs = sum(len(levels[f"{p}.exact"]) for p in judged)
        out[name] = {"plants that can be judged": judged, "images for each arm": pairs, "right plant": counts, "another plant of the four": wrong, "verdict": verdict(counts, pairs),
                     "each plant": {p: {arm: hit(f"{p}.{arm}", p) for arm in ARMS} for p in plan["plants"]}, "generic": {p: hit("generic", p) for p in plan["plants"]}}  # fmt: skip
    return out


@torch.no_grad()
def explain(s: learned_feedback.States, bank: learned_feedback.Bank, states: Mapping[str, Mapping[str, torch.Tensor]], plan: Mapping, sizes: Sequence[int] = (32, 128, 512)) -> dict:
    """What the placed rows of every arm look like. Written after the images, so it is a description and no test.

    ``share inside``: part of the error that lies in the main directions of all single states of names. A random error
    is spread over all directions, an error of a rule may lie where names differ.
    """
    real = torch.arange(s.states.shape[1]) < s.counts[:, None]
    tokens = s.states[real].float()
    values, main_directions = torch.linalg.eigh(torch.cov(tokens.T))
    main_directions = main_directions.flip(1)
    centre, total = tokens.mean(0), values.flip(0)
    out: dict = {"share of all variance inside": {str(k): round(float(total[:k].sum() / total.sum()), 4) for k in sizes if k <= len(total)}, "plants": {}}
    for plant, name in plan["plants"].items():
        exact = (states[plant]["exact"].float() - s.mean) / s.std
        out["plants"][plant] = {}
        for arm in ARMS:
            x = (states[plant][arm].float() - s.mean) / s.std
            found = bank.read(x[None])
            cost = alignment.token_cost(x[None], exact[None])
            way = alignment.path(cost, torch.tensor([len(exact)]))[0]
            error = (x[:, None] - exact[None]).square().sum(-1)
            row = {
                "nearest": s.keys[int(found["kind"])], "ratio": round(float(found["distance"] / found["other"]), 4),
                "distance": round(float((cost[0] * way).sum()), 4),
                "tokens of each row": [w.nonzero().flatten().tolist() for w in way],
                "length against its token": [round(float(r.norm() / exact[int(w.argmax())].norm()), 3) for r, w in zip(x, way)],
                "error along the path": round(float((error * way).sum().sqrt() / (exact.square().sum(-1)[None] * way).sum().sqrt()), 4),
            }  # fmt: skip
            if arm != "exact":
                off = torch.stack([r - exact[int(w.argmax())] for r, w in zip(x, way)])
                inside = (off @ main_directions).square().cumsum(1)
                row["share inside"] = {str(k): round(float(inside[:, k - 1].sum() / inside[:, -1].sum()), 4) for k in sizes if k <= len(total)}
            row["share of the row inside"] = {str(k): round(float(((x - centre) @ main_directions[:, :k]).square().sum() / (x - centre).square().sum()), 4) for k in sizes if k <= len(total)}
            out["plants"][plant][arm] = {"right": row["nearest"] == name, **row}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "run", "pack", "score", "explain"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    for name in ("weights", "text-encoder", "tokenizer", "vae", "base", "widths", "zip", "labels", "key"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--minutes", type=float, default=11, help="limit for the whole process, loading included")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text("utf-8"))
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    models = ("weights", "text_encoder", "tokenizer", "vae", "base", "widths")
    needed = {"prepare": models, "run": models, "pack": ("zip",), "score": ("labels", "key"), "explain": ("base", "widths")}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "prepare":
        s, states, _ = stored(args.base, args.widths, plan)
        shown = {p: {"tokens": len(x["exact"]), "error": {a: round(float((x[a] - x["exact"]).norm() / x["exact"].norm()), 4) for a in ("rule-all", "rule-512")}} for p, x in states.items()}
        hashes = {n: krea2.sha256_file(f) for n in ("weights", "text_encoder", "vae") for f in krea2.resolve_weight_files(getattr(args, n))}
        print(json.dumps({"code": generate.code_state(contract.ROOT), "states": shown, "sha256": hashes}, indent=1))
    elif args.command == "run":
        return run(args, plan)
    elif args.command == "pack":
        print(transfer.pack(args.out / RUN_ID, args.zip))
    elif args.command == "explain":
        s, _, _ = stored(args.base, args.widths, plan)
        placed_states = torch.load(args.out / RUN_ID / "states.pt", weights_only=True, map_location="cpu")
        print(json.dumps(explain(s, widths.bank_of(s, torch.device("cpu"), args.base / "bank.pt"), placed_states, plan), indent=1))
    else:
        labels = [json.loads(line) for line in args.labels.read_text("utf-8").splitlines() if line]
        print(json.dumps(score(labels, json.loads(args.key.read_text()), plan), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
