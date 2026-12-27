"""Test which encoder taps of a name carry a plant into the image.

Each arm appends the same number of rows to one generic prompt. The rows take their early taps and their late taps either
from a name or from a neutral phrase with as many tokens. All arms share prompt, noise, token count, positions and mask.

Order: ``prepare`` (tokens and file hashes, no GPU), ``run`` (states, then images, with its own time limit), ``pack``
(shuffled copies for blind labels), ``score``. Protocol: ``docs/experiments/krea2-tap-transfer.md``.
"""

from __future__ import annotations

import time

STARTED = time.monotonic()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import secrets  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
import zipfile  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from semantic_expansion import contract, generate, records  # noqa: E402
from semantic_expansion.backends import krea2  # noqa: E402

EXPERIMENT_ID = "krea2-tap-transfer"
RUN_ID = f"{EXPERIMENT_ID}.turbo"
# Do the early taps and the late taps come from the name?
ARMS = {"name": (True, True), "late": (False, True), "early": (True, False), "neutral": (False, False)}


def mix(name: torch.Tensor, neutral: torch.Tensor, arm: str, late: Sequence[int]) -> torch.Tensor:
    """Combine two states ``(..., taps, dim)``. ``late`` holds positions on the tap axis."""
    from_name = torch.tensor([ARMS[arm][i in late] for i in range(name.shape[-2])], device=name.device)
    return torch.where(from_name[:, None], name, neutral)


def positions(layers: Sequence[int]) -> list[int]:
    return [krea2.TAP_LAYERS.index(layer) for layer in layers]


def added_tokens(tokenizer, prefix: str, prompt: str, words: str) -> list[int]:
    """Token ids of ``words`` in ``<prompt>, <words>``."""
    head, full = (list(tokenizer(prefix + t).input_ids) for t in (f"{prompt},", f"{prompt}, {words}"))
    if full[: len(head)] != head:
        raise ValueError(f"{words!r} changes the tokens before it")
    return full[len(head) :]


def aligned(tokenizer, prefix: str, plan: Mapping) -> dict[str, dict]:
    """Return token ids and the neutral phrase of every name. Both must have the same number of tokens."""
    out = {}
    for name in dict.fromkeys([*plan["images"].values(), *plan["states"]]):
        ids = added_tokens(tokenizer, prefix, plan["prompt"], name)
        neutral = plan["neutral"].get(str(len(ids)))
        if neutral is None:
            raise ValueError(f"{name!r} has {len(ids)} tokens and no neutral phrase of that length")
        other = added_tokens(tokenizer, prefix, plan["prompt"], neutral)
        if len(other) != len(ids):
            raise ValueError(f"{neutral!r} has {len(other)} tokens and {name!r} has {len(ids)}")
        out[name] = {"tokens": ids, "neutral": neutral, "neutral_tokens": other}
    return out


def conditions(text, prompt: str, name: str, neutral: str, late: Sequence[int]) -> tuple[krea2.TextConditioning, slice]:
    """Text conditioning of the four arms, and the added rows.

    The closing template rows come from the prompt alone, because they would otherwise have read the added words.
    """
    before = len(text.tokenizer(text.PREFIX).input_ids)
    first = len(text.tokenizer(text.PREFIX + f"{prompt},").input_ids) - before
    count = len(added_tokens(text.tokenizer, text.PREFIX, prompt, name))
    suffix = text.prompt_template_encode_num_suffix_tokens
    # One call for each text: rows that two texts share are then computed in the same way.
    named, plain, bare = (text.encode([t]) for t in (f"{prompt}, {name}", f"{prompt}, {neutral}", prompt))
    if not torch.equal(named.mask, plain.mask):
        raise ValueError(f"{name!r} and {neutral!r} give different text masks")
    rows, base = slice(first, first + count), named.embeds.clone()
    base[:, -suffix:] = bare.embeds[:, -suffix:]
    embeds = base.repeat(len(ARMS), 1, 1, 1)
    for i, arm in enumerate(ARMS):
        embeds[i, rows] = mix(named.embeds[0, rows], plain.embeds[0, rows], arm, late)
    return krea2.TextConditioning(embeds, named.mask.repeat(len(ARMS), 1)), rows


# States


def below(values: torch.Tensor, natural: torch.Tensor) -> list[float]:
    """Share of the natural values that lie below each value. 0 and 1 are outside the natural range."""
    return [float((natural < v).float().mean()) for v in values.flatten()]


class Consistency:
    """How well the early taps of one token predict its late taps, by a ridge fit on natural names.

    ``error`` is 1 for a prediction that is as bad as the mean. Names of the fit and of the reference are different.
    """

    def __init__(self, names: Sequence[torch.Tensor], late: Sequence[int], weight: float = 0.1):
        self.late, self.early = list(late), [i for i in range(names[0].shape[1]) if i not in late]
        fit, held = (torch.cat(list(names[k::2])).float() for k in (0, 1))
        self.mean, self.std = fit.mean(0), fit.std(0).clamp_min(1e-6)
        self.x, self.y = self._parts(fit)
        kernel = self.x @ self.x.T
        kernel += weight * kernel.diagonal().mean() * torch.eye(len(kernel), device=kernel.device)
        self.solution = torch.linalg.solve(kernel, self.y)
        self.usual = self.y.square().sum(1).mean()
        self.natural = self.error(held)

    def _parts(self, taps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = (taps.float() - self.mean) / self.std
        return z[:, self.early].flatten(1), z[:, self.late].flatten(1)

    def error(self, taps: torch.Tensor) -> torch.Tensor:
        x, y = self._parts(taps)
        return ((y - x @ self.x.T @ self.solution).square().sum(1) / self.usual).sqrt()


def along(state: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> float:
    """Position of ``state`` on the line from ``start`` (0) to ``end`` (1)."""
    line = (end - start).flatten().float()
    return float((state - start).flatten().float() @ line / line.square().sum().clamp_min(1e-12))


def relative(state: torch.Tensor, end: torch.Tensor, start: torch.Tensor) -> float:
    """Distance of ``state`` to ``end``, relative to the distance between ``start`` and ``end``."""
    return float((state - end).float().norm() / (start - end).float().norm().clamp_min(1e-9))


def group_effects(fuse: Callable, name: torch.Tensor, neutral: torch.Tensor, late: Sequence[int], draws: int = 4) -> dict:
    """Effect of each tap group on the fused state, against random changes of the same length in every token and tap."""
    base, full = fuse(neutral), fuse(name)
    parts = {arm: fuse(mix(name, neutral, arm, late)) - base for arm in ("early", "late")}
    whole, out = (full - base).norm(), {}
    generator = torch.Generator().manual_seed(0)
    for arm, change in parts.items():
        delta = mix(name, neutral, arm, late).float() - neutral.float()
        sizes = []
        for _ in range(draws):
            noise = torch.randn(delta.shape, generator=generator).to(delta.device)
            noise = noise / noise.norm(dim=-1, keepdim=True) * delta.norm(dim=-1, keepdim=True)
            sizes.append(float((fuse((neutral.float() + noise).to(neutral.dtype)) - base).norm() / whole))
        out[arm] = {
            "size": float(change.norm() / whole),
            "along_name": along(base + change, base, full),
            "random_size": sum(sizes) / draws,
            "input_change": float((delta.norm(dim=-1) / neutral.float().norm(dim=-1)).mean()),
        }
    # Zero if the fused effects of both groups simply add up.
    out["interaction"] = float((full - base - parts["early"] - parts["late"]).norm() / whole)
    single = []
    for i in range(name.shape[-2]):
        taps = neutral.clone()
        taps[..., i, :] = name[..., i, :]
        single.append(along(fuse(taps), base, full))
    out["one_tap_along_name"] = single
    return out


class StateTest:
    """Read the four forms of many names with the real encoder and text fusion."""

    def __init__(self, encoder, judge, plan: Mapping, natural: Sequence[tuple[str, str]]):
        from semantic_expansion.slots.train import OTHER_CONTEXT

        self.encoder, self.judge, self.plan, self.late = encoder, judge, plan, positions(plan["late_taps"])
        self.names = [self.added(prompt, name) for prompt, name in natural]
        self.natural = torch.cat(self.names).float()
        self.lengths = self.natural.norm(dim=-1)
        self.consistency = Consistency(self.names, self.late)
        fused = torch.cat([self.fuse(t) for t in self.names])
        self.fused_lengths = fused.norm(dim=-1)
        # The reading asks for a name that was read in another context, so an exact copy cannot decide it.
        self.listed = {n: self.fuse(self.added(OTHER_CONTEXT, n)) for n in plan["states"]}

    def added(self, prompt: str, words: str) -> torch.Tensor:
        count = len(added_tokens(self.encoder.tokenizer, self.encoder.prefix, prompt, words))
        return self.encoder.taps(f"{prompt}, {words}")[-count:]

    def fuse(self, taps: torch.Tensor) -> torch.Tensor:
        return self.judge.standard(self.encoder.fuse(taps))

    def identity(self, state: torch.Tensor, name: str) -> dict:
        from semantic_expansion.slots.objective import cosine_cost

        bank = self.judge.banks[len(state)]
        plants = {n: s for n, s in self.listed.items() if len(s) == len(state)}
        names = [*plants, *bank.names]
        cost = cosine_cost(state[None], torch.cat([torch.stack(list(plants.values())), bank.states]))[0]
        first, second = cost.topk(2, largest=False).indices.tolist()
        margin = float(cost[first] / cost[second].clamp_min(1e-9))
        own = [s for n, s in plants.items() if n != name]
        centres = {self.plan["prompt"]: torch.stack(own).mean(0)}
        for c in dict.fromkeys(bank.categories):
            centres[c] = bank.states[[i for i, k in enumerate(bank.categories) if k == c]].mean(0)
        nearest = int(cosine_cost(state[None], torch.stack(list(centres.values())))[0].argmin())
        return {"nearest_name": names[first], "margin": margin, "reads_as_the_name": names[first] == name and margin <= self.judge.limits.margin,
                "nearest_category": list(centres)[nearest], "in_category": nearest == 0}  # fmt: skip

    def measure(self, name: str, neutral: str) -> dict:
        prompt = self.plan["prompt"]
        a, b = self.added(prompt, name), self.added(prompt, neutral)
        fused = {arm: self.fuse(mix(a, b, arm, self.late)) for arm in ARMS}
        arms = {}
        for arm, state in fused.items():
            taps = mix(a, b, arm, self.late)
            error = self.consistency.error(taps)
            lengths = [below(taps[:, k].float().norm(dim=-1), self.lengths[:, k]) for k in range(taps.shape[1])]
            arms[arm] = {
                **self.identity(state, name),
                "along_name": along(state, fused["neutral"], fused["name"]),
                "distance_to_name": relative(state, fused["name"], fused["neutral"]),
                "distance_to_neutral": relative(state, fused["neutral"], fused["name"]),
                "tap_length_rank": [sum(x) / len(x) for x in lengths],
                "consistency_error": float(error.mean()),
                "consistency_rank": sum(below(error, self.consistency.natural)) / len(error),
                "fused_length_rank": sum(below(state.norm(dim=-1), self.fused_lengths)) / len(state),
            }
        return {"neutral": neutral, "arms": arms, "groups": group_effects(self.fuse, a, b, self.late)}

    def run(self, words: Mapping[str, Mapping]) -> dict:
        found = {name: self.measure(name, w["neutral"]) for name, w in words.items()}
        lengths = {str(layer): self.lengths[:, k].quantile(torch.tensor([0.01, 0.5, 0.99], device=self.lengths.device)).tolist()
                   for k, layer in enumerate(krea2.TAP_LAYERS)}  # fmt: skip
        return {
            "natural": {"names": len(self.names), "rows": len(self.natural), "tap_length_1_50_99_percent": lengths,
                        "consistency_error_median": float(self.consistency.natural.median())},
            "margin_limit": self.judge.limits.margin,
            "names": found,
            "mean": average([{arm: r["arms"][arm] for arm in ARMS} | {"groups": r["groups"]} for r in found.values()]),
        }  # fmt: skip


def average(rows: Sequence):
    """Mean over equal nested records. Text is dropped, and a truth value counts as a share."""
    first = rows[0]
    if isinstance(first, Mapping):
        found = {k: average([r[k] for r in rows]) for k in first}
        return {k: v for k, v in found.items() if v is not None}
    if isinstance(first, list):
        return [average(list(x)) for x in zip(*rows)]
    return None if isinstance(first, str) else sum(map(float, rows)) / len(rows)


# Images


def definitions(plan: Mapping) -> tuple[list[dict], list[dict]]:
    """Prompt records and intervention records, one of each for every plant and arm."""
    prompts, interventions = [], []
    seeds, layers = plan["evaluation"]["image_seeds"], set(plan["late_taps"])
    for concept, name in plan["images"].items():
        plant = concept.split(".")[-1]
        for arm, (early_name, late_name) in ARMS.items():
            key = f"{plant}.{arm}"
            prompts.append({
                "schema_version": "1.0", "prompt_id": key, "text": plan["prompt"], "condition": "generic", "concept_id": None,
                "hierarchy_id": concept.split(".")[0], "context_id": "bare", "constraints": [], "named_concepts": [], "seeds": list(seeds),
            })  # fmt: skip
            controls = [
                {"control_type": "token_count_matched", "intervention_id": f"{plant}.neutral", "note": "All taps from the neutral phrase"},
                {"control_type": "full_state_replacement", "intervention_id": f"{plant}.name", "note": "All taps from the name"},
            ]
            interventions.append({
                "schema_version": "1.0", "intervention_id": key, "kind": "state_swap", "claim": "none" if arm == "neutral" else "sufficiency",
                "role": "control" if arm == "neutral" else "treatment", "donor_prompt_id": None, "recipient_prompt_id": key,
                "randomness": {"type": "deterministic"},
                "controls": [c for c in controls if c["intervention_id"] != key],
                "site": {"name": "taps", "tensor": "(batch, tokens, taps, dim)", "layers": [0], "tokens": "added rows after the comma", "steps": "all"},
                "held_fixed": {k: "matched" for k in ("token_count", "attention_mask", "token_positions", "layer_stack", "context_words", "model_state")},
                "parameters": {
                    "name": name, "neutral_phrases": plan["neutral"], "donor_text": f"{plan['prompt']}, {name}",
                    "name_layers": [t for t in krea2.TAP_LAYERS if (late_name if t in layers else early_name)],
                    "neutral_layers": [t for t in krea2.TAP_LAYERS if not (late_name if t in layers else early_name)],
                },
            })  # fmt: skip
    for kind, rows in (("prompt", prompts), ("intervention", interventions)):
        for row in rows:
            records.validate(kind, row)
    return prompts, interventions


class Budget:
    """Seconds left until the limit. The clock starts with the process, so loading counts."""

    def __init__(self, minutes: float, started: float = STARTED, reserve: float = 40.0, clock: Callable[[], float] = time.monotonic):
        self.end, self.started, self.reserve, self.clock, self.longest = started + 60 * minutes, started, reserve, clock, 0.0

    def elapsed(self) -> float:
        return self.clock() - self.started

    def allows_batch(self) -> bool:
        return self.clock() + 1.3 * self.longest + self.reserve <= self.end

    def note(self, seconds: float) -> None:
        self.longest = max(self.longest, seconds)


def generate_images(sampler, plan: Mapping, words: Mapping[str, Mapping], run_dir: Path, budget: Budget, log=print) -> list[dict]:
    """One batch holds the four arms of one plant and seed. A stop therefore leaves only complete comparisons."""
    late, out = positions(plan["late_taps"]), []
    (run_dir / "images").mkdir(parents=True, exist_ok=True)
    conds = {c: conditions(sampler.text, plan["prompt"], n, words[n]["neutral"], late) for c, n in plan["images"].items()}
    jobs = [(c, s) for s in plan["evaluation"]["image_seeds"] for c in plan["images"]]
    for index, (concept, seed) in enumerate(jobs):
        if not budget.allows_batch():
            log(f"stopped before batch {index + 1} of {len(jobs)}: the time limit is near")
            break
        plant, (cond, rows), began, seen = concept.split(".")[-1], conds[concept], time.monotonic(), []
        hook = sampler.transformer.txt_in.register_forward_hook(lambda _m, _a, o, seen=seen: seen.append(o[:, rows].float().cpu()) if not seen else None)
        try:
            noise = krea2.initial_noise([seed], sampler.config, sampler.dtype, sampler.device).repeat(len(ARMS), 1, 1)
            latents = krea2.denoise(sampler.transformer, noise, sampler.config.sigmas(), sampler.config, cond)
        finally:
            hook.remove()
        finite = latents.isfinite().flatten(1).all(1).tolist()
        images = sampler.decoder.decode(latents.nan_to_num(), sampler.config)
        seconds, found = time.monotonic() - began, []
        for i, (arm, image, ok) in enumerate(zip(ARMS, images, finite)):
            key = f"{plant}.{arm}"
            row = {"schema_version": "1.0", "image_id": f"{RUN_ID}.{key}.s{seed}", "run_id": RUN_ID, "prompt_id": key, "seed": seed,
                   "status": "ok" if ok else "failed", "failure": None if ok else "non-finite output", "path": None, "sha256": None,
                   "batch_id": f"batch.{plant}.s{seed}", "batch_size": len(ARMS), "batch_index": i, "wall_time_s": round(seconds, 4)}  # fmt: skip
            if ok:
                path = Path("images") / f"{key}.s{seed}.png"
                image.save(run_dir / path)
                row |= {"path": path.as_posix(), "sha256": hashlib.sha256((run_dir / path).read_bytes()).hexdigest()}
            found.append(row)
        records.append("image", run_dir / "images.jsonl", found)
        if index < len(plan["images"]):
            full, plain = seen[0][0], seen[0][3]
            out.append({"plant": plant, "after_text_stage": {
                arm: {"along_name": along(s, plain, full), "distance_to_name": relative(s, full, plain)} for arm, s in zip(ARMS, seen[0])}})
        budget.note(time.monotonic() - began)
        log(f"images: {len(ARMS) * (index + 1)} of {len(ARMS) * len(jobs)}, {budget.elapsed() / 60:.1f} min in total")
    return out


# Blind copies


def pack(run_dir: Path, target: Path, size: int = 768) -> str:
    """Write shuffled copies without arm or plant to ``target``. The keys stay in the run folder. Return the key's hash."""
    from PIL import Image

    rows = [r for r in records.load("image", run_dir / "images.jsonl") if r["path"]]
    if (run_dir / "key.json").exists():
        raise FileExistsError("the images already have a key")
    random.SystemRandom().shuffle(rows)
    names = {(r["prompt_id"], r["seed"]): f"img{i:03d}" for i, r in enumerate(rows)}
    key = {"salt": secrets.token_hex(16), "images": {names[r["prompt_id"], r["seed"]]: {"prompt_id": r["prompt_id"], "seed": r["seed"]} for r in rows}}
    text = json.dumps(key, indent=1)
    digest = hashlib.sha256(text.encode()).hexdigest()
    # For the second pass: each image and the neutral image of the same plant and seed. It says nothing about the other arms.
    pairs = {names[r["prompt_id"], r["seed"]]: names.get((r["prompt_id"].split(".")[0] + ".neutral", r["seed"])) for r in rows}
    with zipfile.ZipFile(target, "x", zipfile.ZIP_STORED) as archive:
        for r in rows:
            with Image.open(run_dir / r["path"]) as image:
                buffer = io.BytesIO()
                image.convert("RGB").resize((size, size), Image.LANCZOS).save(buffer, "PNG")
            archive.writestr(f"{names[r['prompt_id'], r['seed']]}.png", buffer.getvalue())
        archive.writestr("key.sha256", digest + "\n")
    (run_dir / "key.json").write_text(text)
    (run_dir / "pairs.json").write_text(json.dumps({k: v for k, v in sorted(pairs.items()) if v and v != k}, indent=1))
    return digest


# Result


def verdict(hits: Mapping[str, Sequence[bool]]) -> dict[str, str]:
    """Read confirmed targets for each arm over the same pairs of plant and seed, by the fixed limits."""
    pairs = len(hits["name"])
    counts = {arm: sum(x) for arm, x in hits.items()}
    if pairs < 8:
        return {"control": "incomplete run", "late": "not read", "early": "not read"}
    if counts["name"] < 6 or counts["neutral"] > 1:
        return {"control": "failed", "late": "inconclusive", "early": "inconclusive"}
    read = lambda n: "carries the plant" if n >= 6 else "partial" if n >= 2 else "no transfer shown"  # noqa: E731
    return {"control": "valid", "late": read(counts["late"]), "early": read(counts["early"])}


def score(labels: Sequence[Mapping], key: Mapping, plan: Mapping) -> dict:
    """Join blind labels and key. ``levels`` holds one letter for each image: C, P, A (ambiguous) or - (absent)."""
    concepts = {c.split(".")[-1]: c for c in plan["images"]}
    levels: dict[str, dict[str, dict[str, str]]] = {}
    for row in labels:
        where = key["images"][row["image_id"]]
        plant, arm = where["prompt_id"].split(".")
        found = next((s for s, field in (("C", "confirmed"), ("P", "probable"), ("A", "ambiguous")) if concepts[plant] in row[field]), "-")
        levels.setdefault(plant, {}).setdefault(arm, {})[str(where["seed"])] = found
    pairs = [(p, s) for p, arms in levels.items() for s in arms["name"]]
    table = {}
    for name, counted in (("confirmed", "C"), ("with_probable", "CP")):
        hits = {arm: [levels[p][arm][s] in counted for p, s in pairs] for arm in ARMS}
        table[name] = {"counts": {a: sum(x) for a, x in hits.items()}, "verdict": verdict(hits)}
    return {"pairs": len(pairs), "levels": levels, **table}


def run(args, plan: Mapping) -> int:
    from semantic_expansion.baseline import ARMS as MODELS
    from semantic_expansion.baseline import Krea2Sampler
    from semantic_expansion.slots import inventory, train

    budget, run_dir = Budget(args.minutes), args.out / RUN_ID
    if run_dir.exists():
        raise FileExistsError(f"{run_dir.name} exists; use another folder for another run")
    run_dir.mkdir(parents=True)
    timing: dict[str, float] = {}

    def log(text: str) -> None:
        print(text, flush=True)
        (run_dir / "progress.txt").write_text(text + "\n")

    def mark(name: str) -> None:
        timing[name] = round(budget.elapsed(), 1)
        write("timing.json", timing)

    write = lambda name, data: (run_dir / name).write_text(json.dumps(data, indent=1) + "\n")  # noqa: E731
    prompts, interventions = definitions(plan)
    log("loading models")
    sampler = Krea2Sampler(MODELS["turbo-native"], {"turbo": str(args.weights)}, str(args.text_encoder), str(args.tokenizer), str(args.vae), device=args.device)
    mark("loaded")
    words = aligned(sampler.text.tokenizer, sampler.text.PREFIX, plan)
    write("tokens.json", words)
    write("intervention.json", interventions)
    records.append("prompt", run_dir / "prompts.jsonl", prompts)
    seeds = plan["evaluation"]["image_seeds"]
    write("manifest.json", records.validate("run_manifest", {**sampler.manifest(RUN_ID, seeds, contract.ROOT), "experiment_id": EXPERIMENT_ID}))
    failed = False
    try:
        encoder = train.Encoder(sampler.text, sampler.transformer.text_fusion)
        judge = train.Judge(torch.load(args.slots / "states.pt", weights_only=True, map_location="cpu"), train.Settings.slots)
        natural = [(c.prompt, n) for c in inventory.load()[0]["train"] for n in c.names if n not in inventory.withheld_names(c)]
        lengths = {len(w["tokens"]) for w in words.values()}
        natural = [(p, n) for p, n in natural if len(added_tokens(encoder.tokenizer, encoder.prefix, p, n)) in lengths]
        natural = natural[:: max(len(natural) // plan["natural_names"], 1)][: plan["natural_names"]]
        write("states.json", StateTest(encoder, judge, plan, natural).run(words))
        log("states measured")
    except Exception:
        # The images do not depend on this measurement and must not be lost with it.
        (run_dir / "states.error.txt").write_text(traceback.format_exc())
        log("the state measurement failed, the images follow")
        failed = True
    mark("states")
    write("text-stage.json", generate_images(sampler, plan, words, run_dir, budget, log))
    mark("images")
    if args.device == "cuda":
        timing["peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    mark("end")
    done = len(records.load("image", run_dir / "images.jsonl"))
    log(f"done: {done} images, {budget.elapsed() / 60:.1f} min in total" + (", without states" if failed else ""))
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "run", "pack", "score"))
    parser.add_argument("--plan", type=Path, default=contract.ROOT / "experiments" / "tap-transfer.json")
    for name in ("weights", "text-encoder", "tokenizer", "vae", "slots", "zip", "labels", "key"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--minutes", type=float, default=13.5, help="limit for the whole process, loading included")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text("utf-8"))
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    needed = {"prepare": ("weights", "text_encoder", "tokenizer", "vae"), "run": ("weights", "text_encoder", "tokenizer", "vae", "slots"),
              "pack": ("zip",), "score": ("labels", "key")}[args.command]  # fmt: skip
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "prepare":
        from transformers import AutoTokenizer

        definitions(plan)
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        words = aligned(tokenizer, krea2.TextEncoder.PREFIX, plan)
        shown = {n: [[tokenizer.decode([i]) for i in w[k]] for k in ("tokens", "neutral_tokens")] for n, w in words.items()}
        hashes = {n: krea2.sha256_file(f) for n in ("weights", "text_encoder", "vae") for f in krea2.resolve_weight_files(getattr(args, n))}
        print(json.dumps({"code": generate.code_state(contract.ROOT), "tokens": shown, "sha256": hashes}, indent=1))
    elif args.command == "run":
        return run(args, plan)
    elif args.command == "pack":
        print(pack(args.out / RUN_ID, args.zip))
    else:
        print(json.dumps(score(records.load("visual_label", args.labels), json.loads(args.key.read_text()), plan), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
