"""Run conditioning interventions on Krea 2.

``check`` tests the tools on the loaded model without a judge. ``plan`` writes and counts the intervention records.
``added`` appends name states from other prompts to the generic prompt. ``name-space`` appends states that are
reconstructed or sampled from other names. ``amplify`` enlarges the noise-dependent part of the text states inside
the image transformer. ``place`` puts states of named runs into generic runs at chosen places. ``compose`` replaces only
the text of the first steps by another text for each seed. ``components`` repeats known generic
images and measures their image rows along the directions that names cause. ``run`` repeats the check, stops if the
tools fail at the sites of the plan, and generates every arm. It can be repeated to continue. ``capture`` generates unchanged images and keeps
their internal states. ``probe`` predicts the judged concepts from those states. ``score`` compares judged
arms with their controls.
All models are local files. No command downloads anything. See ``docs/experiments/krea2-swaps.md``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

from semantic_expansion import contract, generate, records
from semantic_expansion.baseline import ARMS, Krea2Sampler, load_hierarchies, named_concepts
from semantic_expansion.interventions import amplify, components, design, namespace, probe, score
from semantic_expansion.interventions.attention import AttentionPlan
from semantic_expansion.interventions.checks import blocking
from semantic_expansion.interventions.rows import PromptRows

EXPERIMENT_ID = "krea2-swaps"
# Each screen has its own run ids, because its reference run holds other prompts than that of a full plan.
SCREENS = {"name-and-suffix": "krea2-swaps-screen", "category": "krea2-category-screen"}
ADDED_ID = "krea2-added-tokens"
NAME_SPACE_ID = "krea2-name-space"
AMPLIFY_ID = "krea2-amplify"
PLACE_ID = "krea2-place"
COMPOSITION_ID = "krea2-early-composition"
CAPTURE_ID = "krea2-natural-flow"
COMPONENTS_ID = "krea2-latent-kinds"
# These plans ran before plans had an evaluation block. A repeat keeps the plan as it was.
FINISHED_PLANS = frozenset({
    "added-tokens", "amplify", "category-screen", "early-composition", "latent-components", "name-space", "place",
    "place-context", "place-late", "place-strength", "place-tokens", "swaps-screen",
})  # fmt: skip


def load_plan(path: Path, hierarchies: Sequence[dict]) -> tuple[dict, list[tuple[design.Pair, dict]]]:
    """Read a plan and check its names against the concept lists.

    A plan has ``pairs``, ``sites``, ``seeds`` and ``evidence``. ``evidence`` lists the baseline run ids that show each
    concept to be accessible by name. An arm without that evidence cannot separate a failed swap from a concept that
    the model does not render. ``cuts`` adds the attention arms. ``mixture`` has ``site`` and ``concept_ids``.
    ``screen`` selects a small set of arms: ``name-and-suffix`` keeps the sufficiency arms, ``category`` rewrites existing
    tokens only. ``first_seed`` moves the seed range, so that a confirmation can use new seeds.
    """
    plan = json.loads(path.read_text("utf-8"))
    if unknown := plan.keys() - {"pairs", "sites", "seeds", "evidence", "mixture", "cuts", "screen", "first_seed"}:
        raise records.RecordError(f"unknown plan fields {sorted(unknown)}")
    if plan.get("screen") not in (None, *SCREENS):
        raise records.RecordError(f"screen must be one of {sorted(SCREENS)}")
    if plan.get("screen") and (plan.get("cuts") or plan.get("mixture")):
        raise records.RecordError("a screen has no cuts and no mixture")
    by_id = {h["hierarchy_id"]: h for h in hierarchies}
    pairs = []
    for row in plan["pairs"]:
        h = by_id.get(row["hierarchy_id"])
        concept = next((c for c in (h or {"concepts": []})["concepts"] if c["concept_id"] == row["concept_id"]), None)
        if concept is None:
            raise records.RecordError(f"{row['concept_id']} is not in the selected splits")
        if concept.get("withheld"):
            raise records.RecordError(f"{row['concept_id']} is withheld and cannot shape an intervention")
        pair = design.Pair(
            row["concept_id"], h["generic_prompt"], concept["prompt_name"], row["unrelated"], row["filler"]
        )
        for role in ("unrelated", "filler"):
            if named := named_concepts(pair.text(role), h):
                raise records.RecordError(f"{pair.pair_id}: the {role} text names {named}")
        pairs.append((pair, h))
    if mixture := plan.get("mixture"):
        concepts = {c["concept_id"]: c for h in hierarchies for c in h["concepts"]}
        for concept_id in mixture["concept_ids"]:
            if concept_id not in concepts or concepts[concept_id].get("withheld"):
                raise records.RecordError(f"{concept_id} is unknown or withheld and cannot be a mixture donor")
        mixture["names"] = [concepts[c]["prompt_name"] for c in mixture["concept_ids"]]
    return plan, pairs


def prompt_records(pair: design.Pair, hierarchy: dict) -> dict[str, dict]:
    conditions = {"generic": "generic", "name": "explicit", "unrelated": "unrelated", "filler": "generic_paraphrase", "name_first": "explicit"}
    result = {}
    for role, condition in conditions.items():
        text = pair.text(role)
        record = {
            "schema_version": "1.0",
            "prompt_id": pair.prompt_ids[role],
            "text": text,
            "condition": condition,
            "hierarchy_id": hierarchy["hierarchy_id"],
            "concept_id": pair.pair_id if role in ("name", "name_first") else None,
            "context_id": {"generic": "bare", "name_first": "name-first"}.get(role, "in-category"),
            "constraints": [],
            "named_concepts": named_concepts(text, hierarchy),
            "seeds": None,
        }
        result[role] = records.validate("prompt", record)
    return result


def arms(plan: dict, pair: design.Pair, rows: dict[str, PromptRows], blocks: int = 28) -> list[dict]:
    if plan.get("screen") == "category":
        return [r for site in plan["sites"] for r in design.category_screen(pair, rows, site)]
    result = [r for site in plan["sites"] for r in design.factorial(pair, rows, site)]
    if plan.get("screen"):
        result = [r for r in result if r["claim"] == "sufficiency"]
    if plan.get("mixture"):
        site, names = plan["mixture"]["site"], plan["mixture"]["names"]
        result += design.mixture(pair, rows, site, names, plan["mixture"].get("semantic_seed", 0))
    if plan.get("cuts"):
        result += design.cuts(pair, blocks)
    ids = [r["intervention_id"] for r in result]
    if len(set(ids)) != len(ids):
        raise records.RecordError("two arms have the same id")
    return result


def reference_roles(plan: dict) -> tuple[str, ...]:
    screens = {"name-and-suffix": ("generic", "name"), "category": ("generic", "name_first")}
    return screens.get(plan.get("screen"), ("generic", "name", "unrelated", "filler"))


def run_prefix(plan: dict, variant: str) -> str:
    return f"{SCREENS.get(plan.get('screen'), EXPERIMENT_ID)}.{variant}"


def write_total_progress(path: Path, runs: Path, finished: Sequence[str], total: int) -> None:
    """Write the progress over all arms. Each run folder also has a ``progress.txt`` for its own images."""
    images = [i for run_id in finished for i in records.load("image", runs / run_id / "images.jsonl")]
    lines = [f"images: {len(images)} of {total}"]
    if images:
        speed = sum(i["wall_time_s"] / i["batch_size"] for i in images) / len(images)
        lines += [f"speed: {speed:.2f} s per image", f"time left: {timedelta(seconds=round(speed * (total - len(images))))}"]
    lines.append(f"updated: {datetime.now():%Y-%m-%d %H:%M:%S}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", "utf-8")
    print("all arms | " + " | ".join(lines), flush=True)


def token_reader(tokenizer):
    from semantic_expansion.backends.krea2 import TextEncoder

    @lru_cache(maxsize=None)
    def rows_of(generic: str, text: str) -> PromptRows:
        return PromptRows.of(tokenizer, TextEncoder.PREFIX, generic, text)

    return rows_of


class InterventionSampler(Krea2Sampler):
    """The baseline sampler with an optional intervention or state capture. The models stay loaded between arms."""

    record: dict | None = None
    capture: tuple[Path, list[int], list[int]] | None = None
    name_space: namespace.NameSpace | None = None
    references: amplify.References | None = None
    application_file: Path | None = None
    attention: AttentionPlan | None = None
    # With a step, the distance of the latents at its start from those of the unchanged run is part of the application record.
    compare_latents_at: int | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rows_of = token_reader(self.text.tokenizer)

    def __call__(self, texts: Sequence[str], seeds: Sequence[int]):
        if self.record is None and self.capture is None:
            return super().__call__(texts, seeds)
        if self.record is not None:
            from semantic_expansion.interventions.compile import denoise_with

            applied = [] if self.application_file else None
            latents_at = {} if self.compare_latents_at is not None else None
            recorder = self.attention.for_record(self, self.record) if self.attention else None
            latents = denoise_with(
                self.record, self.transformer, self.text.encode, self.rows_of, texts, seeds, self.config, self.uncond,
                self.dtype, self.device, self.name_space.added if self.name_space else None,
                self.references, applied, recorder, latents_at,
            )  # fmt: skip
            if recorder:
                self.attention.keep(self.record["intervention_id"], recorder, seeds, applied)
            if latents_at is not None:
                for row, distance in zip(applied, self._latent_distance(texts, seeds, latents_at[self.compare_latents_at])):
                    row["latent_distance"] = distance
            if applied:
                with self.application_file.open("a", encoding="utf-8") as file:
                    file.writelines(json.dumps(row) + "\n" for row in applied)
        else:
            latents = self._captured(texts, seeds)
        finite = latents.isfinite().flatten(1).all(1).tolist()
        images = self.decoder.decode(latents.nan_to_num(), self.config)
        return [image if ok else None for image, ok in zip(images, finite)]

    def _latent_distance(self, texts, seeds, changed) -> list[float]:
        """Return ``|changed - unchanged| / |unchanged|`` at the start of ``compare_latents_at`` for each image."""
        cond, sigmas = self.text.encode(texts), self.config.sigmas()[: self.compare_latents_at + 1]
        uncond = self.uncond if self.config.guidance else None
        noise = self.k2.initial_noise(seeds, self.config, self.dtype, self.device)
        same = self.k2.denoise(self.transformer, noise, sigmas, self.config, cond, uncond).cpu().float().flatten(1)
        return ((changed.float().flatten(1) - same).norm(dim=1) / same.norm(dim=1)).tolist()

    def _captured(self, texts, seeds):
        from semantic_expansion.interventions.session import Session

        if len(set(texts)) != 1:
            raise ValueError("a capture batch needs one prompt")
        folder, blocks, steps = self.capture
        valid = self.rows_of(texts[0], texts[0]).mask().nonzero().flatten().tolist()
        cond = self.text.encode(texts)
        uncond = self.uncond if self.config.guidance else None
        noise = self.k2.initial_noise(seeds, self.config, self.dtype, self.device)
        with Session(self.transformer, cond, uncond, captures=probe.captures(blocks, steps, valid)) as session:
            latents = self.k2.denoise(session, noise, self.config.sigmas(), self.config, cond, uncond)
        for index, seed in enumerate(seeds):
            probe.save(session.states, folder / f"{self.prompt_of[texts[0]]}.s{seed}.npz", index)
        return latents

    def manifest_for(self, experiment_id: str, run_id: str, seeds: Sequence[int], root: Path) -> dict:
        record_id = self.record["intervention_id"] if self.record else None
        return {**self.manifest(run_id, seeds, root), "experiment_id": experiment_id, "intervention_id": record_id}


def check_pair(sampler, pair: design.Pair, args) -> list[str]:
    """Run the tool checks for one pair, write the report and return the failed checks."""
    from semantic_expansion.interventions.checks import failures, run_checks

    result = run_checks(
        sampler.transformer, sampler.text.encode, sampler.rows_of, pair, sampler.config, sampler.dtype, sampler.device
    )
    failed = failures(result)
    report = {"variant": args.variant, "pair": pair.pair_id, "failed": failed, "values": result}
    path = args.results / EXPERIMENT_ID / "checks" / f"{args.variant}.{pair.pair_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return failed


def execute(sampler, experiment: str, run_id: str, prompts: list[dict], seeds, args, root: Path) -> None:
    run_dir = args.runs / run_id
    if sampler.record is not None:
        path = run_dir / "intervention.json"
        text = json.dumps(sampler.record, indent=2, sort_keys=True) + "\n"
        if path.exists() and path.read_text("utf-8") != text:
            raise records.RecordError(f"{path} describes a different intervention")
        run_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8")
    generate.run(run_dir, sampler.manifest_for(experiment, run_id, seeds, root), prompts, sampler, args.batch_size)
    generate.collect(run_dir, args.results)
    if sampler.record is not None:
        (args.results / experiment / run_id / "intervention.json").write_text(text, "utf-8")


def comparison_sheet(
    runs: Path, prefix: str, pair_id: str, intervention_ids: Sequence[str], columns: int = 8, thumb: int = 192
) -> Path:
    """Write one image with a labelled row per unchanged prompt and per arm. Columns are equal seeds."""
    from PIL import Image, ImageDraw

    rows: dict[str, list[tuple[int, Path]]] = {}
    for run_id in (f"{prefix}.{pair_id}.reference", *(f"{prefix}.{i}" for i in intervention_ids)):
        for image in records.load("image", runs / run_id / "images.jsonl"):
            label = f"unchanged: {image['prompt_id']}" if run_id.endswith(".reference") else run_id
            if image["path"]:
                rows.setdefault(label, []).append((image["seed"], runs / run_id / image["path"]))
    seeds = sorted({seed for row in rows.values() for seed, _ in row})[:columns]
    label_height = 20
    sheet = Image.new("RGB", (columns * thumb, len(rows) * (thumb + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (label, images) in enumerate(rows.items()):
        top = r * (thumb + label_height)
        draw.text((4, top + 4), label, fill="black")
        for seed, path in images:
            if seed in seeds:
                with Image.open(path) as picture:
                    sheet.paste(picture.convert("RGB").resize((thumb, thumb)), (seeds.index(seed) * thumb, top + label_height))
    target = runs / f"{prefix}.{pair_id}.sheet.jpg"
    sheet.save(target, quality=88)
    return target


def generic_prompt(h: dict, group_id: str) -> dict:
    record = {
        "schema_version": "1.0", "prompt_id": f"{group_id}.generic", "text": h["generic_prompt"], "condition": "generic",
        "hierarchy_id": h["hierarchy_id"], "concept_id": None, "context_id": "bare", "constraints": [],
        "named_concepts": [], "seeds": None,
    }  # fmt: skip
    return records.validate("prompt", record)


def planned_hierarchy(plan: dict, hierarchies: Sequence[dict]) -> dict:
    """Return the hierarchy of an added-state plan. Targets must be open for development and absent from the context."""
    h = next(h for h in hierarchies if h["hierarchy_id"] == plan["hierarchy_id"])
    allowed = {c["concept_id"] for c in h["concepts"] if not c["withheld"]}
    if unknown := [c for c in plan["concept_ids"] if c not in allowed]:
        raise records.RecordError(f"{unknown} are withheld or not in {plan['hierarchy_id']}")
    if named := named_concepts(plan["context"], h):
        raise records.RecordError(f"the context names {named}")
    return h


def name_space_jobs(plan: dict, hierarchies: Sequence[dict]) -> list[tuple[str, dict | None, dict, list[int]]]:
    """Return name, intervention, prompt and seeds for each run of a name-space plan."""
    h = planned_hierarchy(plan, hierarchies)
    listed = {word for c in h["concepts"] for word in c["concept_id"].split(".")[-1].split("-")} - {"plant", "tree"}
    listed |= {word for name in plan["names"].values() for word in name.split()}
    if named := [n for names in plan["fit"].values() for n in names if listed & set(n.lower().split())]:
        raise records.RecordError(f"the fit names listed concepts: {named}")
    first, pool = plan["first_seed"], f"{h['hierarchy_id']}.pool"
    counts = {**plan["seeds_per_concept"], "mean-plants": plan["seeds_mean"]}
    arms = [(form, c) for form in ("name", "span") for c in plan["concept_ids"]]
    arms += [(form, None) for form in namespace.UNNAMED]
    notes = {
        "name": ("span", "The same name, rebuilt from other plants"), "span": ("name", "The same name, unchanged"),
        "sampled-plants": ("sampled-random", "The same mean and lengths with random directions"),
        "sampled-other": ("sampled-plants", "The same sampling from plant names"),
        "sampled-random": ("sampled-plants", "The same mean and lengths with the directions of plant names"),
        "mean-plants": ("sampled-plants", "The same mean with a different deviation for each image"),
    }  # fmt: skip
    jobs = []
    for form, concept in arms:
        group, (other, note) = concept or pool, notes[form]
        seeds = list(range(first, first + counts.get(form, plan["seeds_sampled"])))
        controls = {design.added_id(group, "taps", other): note}
        record = design.space_record(group, h["generic_prompt"], plan, form, concept, controls)
        jobs.append((record["intervention_id"], record, generic_prompt(h, group), seeds))
    return jobs


def added_jobs(plan: dict, hierarchies: Sequence[dict]) -> list[tuple[str, dict | None, dict, list[int]]]:
    """Return name, intervention, prompt and seeds for each run of an added-token plan."""
    h = planned_hierarchy(plan, hierarchies)
    concepts = {c["concept_id"]: c for c in h["concepts"]}
    names = {c: concepts[c]["prompt_name"] for c in plan["concept_ids"]}
    first, generic = plan["first_seed"], h["generic_prompt"]
    few, many = (list(range(first, first + plan[key])) for key in ("seeds_per_concept", "seeds_pooled"))

    pool = f"{h['hierarchy_id']}.pool"
    jobs = [(f"{pool}.reference", None, generic_prompt(h, pool), many)]
    for form in ("tokens", "compact"):
        for concept, name in names.items():
            controls = {design.added_id(c, plan["site"], form): "Same edit with another name" for c in names if c != concept}
            record = design.added_record(concept, generic, plan["context"], {concept: name}, form, plan["site"], controls)
            jobs.append((record["intervention_id"], record, generic_prompt(h, concept), few))
    for form, other in (("compact", "mean"), ("mean", "compact")):
        controls = {design.added_id(pool, plan["site"], other): "The same states, averaged or kept as separate tokens"}
        record = design.added_record(pool, generic, plan["context"], names, form, plan["site"], controls)
        jobs.append((record["intervention_id"], record, generic_prompt(h, pool), many))
    return jobs


def run_added(args, root: Path, parser: argparse.ArgumentParser) -> int:
    """Run an added-token or name-space plan. ``--tokenizer`` must be a folder, as for the other commands."""
    if args.tokenizer is not None and not args.tokenizer.is_dir():
        parser.error(f"{args.tokenizer} is not a local folder")
    plan = json.loads(args.plan.read_text("utf-8"))
    hierarchies = load_hierarchies(args.concepts, ["development"])
    spaced = args.command == "name-space"
    experiment, jobs = (NAME_SPACE_ID, name_space_jobs(plan, hierarchies)) if spaced else (ADDED_ID, added_jobs(plan, hierarchies))
    prefix = f"{experiment}.{args.variant}"
    total = sum(len(seeds) for *_, seeds in jobs)
    print(json.dumps({"images": total, "runs": [[name, len(seeds)] for name, _, _, seeds in jobs]}, indent=2), flush=True)
    sampler = InterventionSampler(ARMS[f"{args.variant}-native"], {args.variant: args.weights}, args.text_encoder, args.tokenizer, args.vae)
    generic = jobs[0][2]["text"]
    first = next(r for _, r, *_ in jobs if r)
    name = first["parameters"]["donor_texts"][0].removeprefix(plan["context"] + ", ")
    # The check needs a named prompt, but no control texts.
    pair = design.Pair(plan["concept_ids"][0], generic, name, name, name)
    if stop := blocking(check_pair(sampler, pair, args), [plan["site"]]):
        print(f"stopped before the first image: {pair.pair_id} failed {stop}", flush=True)
        return 1
    if spaced:
        targets = [plan["names"][c] for c in plan["concept_ids"]]
        h = planned_hierarchy(plan, hierarchies)
        listed = [c["concept_id"].split(".")[-1].replace("-", " ") for c in h["concepts"] if not c["withheld"]]
        space = namespace.NameSpace(sampler.text.encode, sampler.rows_of, plan["context"], plan["fit"], [*targets, *listed])
        sampler.name_space, found = space, namespace.report(space, targets)
        found["similarity_to_listed"] = {
            name.removeprefix(f"{h['hierarchy_id']}.pool.taps.added-"): {
                str(seed): namespace.similarity(space, block, listed)
                for seed, block in zip(seeds, space.added(record["parameters"], seeds))
            }
            for name, record, _, seeds in jobs
            if record["parameters"]["donor_form"] in namespace.UNNAMED
        }
        path = args.results / experiment / f"encoder.{args.variant}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(found, indent=2) + "\n", "utf-8")
        print(json.dumps(found["left_out_plants"], indent=2), flush=True)
    progress, finished = args.runs / f"{prefix}.progress.txt", []
    write_total_progress(progress, args.runs, finished, total)
    for name, sampler.record, prompt, seeds in jobs:
        execute(sampler, experiment, f"{prefix}.{name}", [prompt], seeds, args, root)
        finished.append(f"{prefix}.{name}")
        write_total_progress(progress, args.runs, finished, total)
    return 0


def amplify_jobs(plan: dict, h: dict) -> list[tuple[str, dict, dict, list[int]]]:
    """Return name, intervention, prompt and seeds for each run of an amplification plan."""
    group, seeds = f"{h['hierarchy_id']}.pool", list(range(plan["first_seed"], plan["first_seed"] + plan["seeds"]))
    return [
        (record["intervention_id"], record, generic_prompt(h, group), seeds)
        for site in plan["sites"]
        for gain in plan["gains"]
        for form in amplify.FORMS
        for record in [design.amplify_record(group, h["generic_prompt"], plan, site, form, gain)]
    ]


def run_amplify(args, root: Path, parser: argparse.ArgumentParser) -> int:
    """Measure the spread of the text states between seeds, then generate every arm of an amplification plan."""
    if args.tokenizer is not None and not args.tokenizer.is_dir():
        parser.error(f"{args.tokenizer} is not a local folder")
    plan = json.loads(args.plan.read_text("utf-8"))
    h = next(h for h in load_hierarchies(args.concepts, ["development"]) if h["hierarchy_id"] == plan["hierarchy_id"])
    jobs, prefix = amplify_jobs(plan, h), f"{AMPLIFY_ID}.{args.variant}"
    total = sum(len(seeds) for *_, seeds in jobs)
    print(json.dumps({"images": total, "runs": [[name, len(seeds)] for name, _, _, seeds in jobs]}, indent=2), flush=True)
    sampler = InterventionSampler(ARMS[f"{args.variant}-native"], {args.variant: args.weights}, args.text_encoder, args.tokenizer, args.vae)
    name = next(c["prompt_name"] for c in h["concepts"] if c["concept_id"] == plan["check_concept_id"])
    # The check needs a named prompt, but no control texts. A full replacement is not exact after block 0.
    pair = design.Pair(plan["check_concept_id"], h["generic_prompt"], name, name, name)
    if stop := [k for k in blocking(check_pair(sampler, pair, args), plan["sites"]) if not k.startswith("full_replacement.")]:
        print(f"stopped before the first image: {pair.pair_id} failed {stop}", flush=True)
        return 1
    first = plan["first_reference_seed"]
    sampler.references = amplify.References(
        sampler.transformer, sampler.text.encode([h["generic_prompt"]]), range(first, first + plan["reference_seeds"]),
        plan["sites"], range(plan["first_step"], plan["last_step"] + 1), sampler.config, sampler.uncond, sampler.dtype, sampler.device,
    )  # fmt: skip
    path = args.results / AMPLIFY_ID / f"spread.{args.variant}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(amplify.report(sampler.references), indent=2) + "\n", "utf-8")
    progress, finished = args.runs / f"{prefix}.progress.txt", []
    write_total_progress(progress, args.runs, finished, total)
    for name, sampler.record, prompt, seeds in jobs:
        execute(sampler, AMPLIFY_ID, f"{prefix}.{name}", [prompt], seeds, args, root)
        finished.append(f"{prefix}.{name}")
        write_total_progress(progress, args.runs, finished, total)
    return 0


def run_place(args, root: Path, parser: argparse.ArgumentParser) -> int:
    """Put states of named runs into generic runs at each place of a plan."""
    if args.tokenizer is not None and not args.tokenizer.is_dir():
        parser.error(f"{args.tokenizer} is not a local folder")
    plan = json.loads(args.plan.read_text("utf-8"))
    contexts = " / ".join(place.get("donor_context", "") for place in plan["places"])
    h = planned_hierarchy({"context": contexts, **plan}, load_hierarchies(args.concepts, ["development"]))
    names = {c["concept_id"]: c["prompt_name"] for c in h["concepts"]}
    seeds, prefix = list(range(plan["first_seed"], plan["first_seed"] + plan["seeds"])), f"{PLACE_ID}.{args.variant}"
    sampler = InterventionSampler(ARMS[f"{args.variant}-native"], {args.variant: args.weights}, args.text_encoder, args.tokenizer, args.vae)
    # No arm uses a control text, so the name stands in for them.
    pairs = [design.Pair(c, h["generic_prompt"], names[c], names[c], names[c]) for c in plan["concept_ids"]]
    jobs = []
    for pair in pairs:
        rows = {role: sampler.rows_of(pair.generic, pair.text(role)) for role in ("generic", "name")}
        jobs += [(record, generic_prompt(h, pair.pair_id)) for record in design.place_records(pair, rows, plan["places"])]
    total = len(jobs) * len(seeds)
    print(json.dumps({"images": total, "runs": [[r["intervention_id"], len(seeds)] for r, _ in jobs]}, indent=2), flush=True)
    failed = blocking(check_pair(sampler, pairs[0], args), [place["site"] for place in plan["places"]])
    # A full replacement of text rows is not exact after block 0.
    if stop := [k for k in failed if not k.startswith("full_replacement.block.")]:
        print(f"stopped before the first image: {pairs[0].pair_id} failed {stop}", flush=True)
        return 1
    if plan.get("geometry"):
        from semantic_expansion.interventions import geometry

        names = [*(p.name for p in pairs), plan["geometry"]["unrelated"]]
        found = geometry.measure(sampler, h["generic_prompt"], names, plan["geometry"], args.runs / f"{prefix}.states.pt")
        path = args.results / PLACE_ID / f"geometry.{args.variant}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(found, indent=2) + "\n", "utf-8")
        print("geometry written", flush=True)
    attention_path = args.results / PLACE_ID / f"attention.{args.plan.stem}.{args.variant}.json"

    measured = None

    def save_attention() -> None:
        attention_path.parent.mkdir(parents=True, exist_ok=True)
        attention_path.write_text(json.dumps(measured.records) + "\n", "utf-8")

    if plan.get("attention"):
        measured = AttentionPlan(plan["attention"])
        same = measured.measure_unchanged(sampler, h["generic_prompt"], seeds)
        verified = all(row["verified"] for row in measured.records)
        print(json.dumps({"recorded_run_equals_plain_run": same, "attention_output_verified": verified}), flush=True)
        if not same:
            print("stopped before the first image: the recorder changes the run", flush=True)
            return 1
        for pair in pairs:
            rows = {role: sampler.rows_of(pair.generic, pair.text(role)) for role in ("generic", "name")}
            for record in design.place_records(pair, rows, plan["attention"]["measured_only"]):
                measured.measure_arm(sampler, record, seeds)
        sampler.attention = measured
        save_attention()
        print("attention of the measured arms written", flush=True)
    progress, finished = args.runs / f"{prefix}.progress.txt", []
    write_total_progress(progress, args.runs, finished, total)
    for record, prompt in jobs:
        sampler.record, run_id = record, f"{prefix}.{record['intervention_id']}"
        sampler.application_file = args.runs / run_id / "application.jsonl"
        execute(sampler, PLACE_ID, run_id, [prompt], seeds, args, root)
        (args.results / PLACE_ID / run_id / "application.jsonl").write_text(sampler.application_file.read_text("utf-8"), "utf-8")
        if measured:
            save_attention()
        finished.append(run_id)
        write_total_progress(progress, args.runs, finished, total)
    return 0


def run_composition(args, root: Path, parser: argparse.ArgumentParser) -> int:
    """Replace the text of the first steps by another text for each seed."""
    from transformers import AutoTokenizer

    if args.tokenizer is None or not args.tokenizer.is_dir():
        parser.error("compose needs --tokenizer as a local folder, because it counts the tokens before it loads a model")
    plan = json.loads(args.plan.read_text("utf-8"))
    texts = plan["early_texts"]
    h = planned_hierarchy({"context": " / ".join([*texts["scenes"], *texts["plants"]]), "concept_ids": [], **plan}, load_hierarchies(args.concepts, ["development"]))
    group, seeds = f"{h['hierarchy_id']}.pool", list(range(plan["first_seed"], plan["first_seed"] + len(texts["scenes"])))
    arms = design.composition_records(group, h["generic_prompt"], plan, token_reader(AutoTokenizer.from_pretrained(args.tokenizer)))
    prefix, total = f"{COMPOSITION_ID}.{args.variant}", len(arms) * len(seeds)
    print(json.dumps({"images": total, "runs": [[r["intervention_id"], len(seeds)] for r in arms.values()]}, indent=2), flush=True)
    sampler = InterventionSampler(ARMS[f"{args.variant}-native"], {args.variant: args.weights}, args.text_encoder, args.tokenizer, args.vae)
    # The check needs a named prompt. An early text with a plant already has that form.
    name = texts["plants"][0].removeprefix(h["generic_prompt"] + ", ")
    if stop := blocking(check_pair(sampler, design.Pair(group, h["generic_prompt"], name, name, name), args), [plan["site"]]):
        print(f"stopped before the first image: failed {stop}", flush=True)
        return 1
    sampler.compare_latents_at = plan["last_step"] + 1
    progress, finished = args.runs / f"{prefix}.progress.txt", []
    write_total_progress(progress, args.runs, finished, total)
    for record in arms.values():
        sampler.record, run_id = record, f"{prefix}.{record['intervention_id']}"
        sampler.application_file = args.runs / run_id / "application.jsonl"
        execute(sampler, COMPOSITION_ID, run_id, [generic_prompt(h, group)], seeds, args, root)
        (args.results / COMPOSITION_ID / run_id / "application.jsonl").write_text(sampler.application_file.read_text("utf-8"), "utf-8")
        finished.append(run_id)
        write_total_progress(progress, args.runs, finished, total)
    return 0


class WorkProgress:
    """Write a progress file for a run without images. The unit of work is one full model call for one image."""

    def __init__(self, path: Path, total: float):
        self.path, self.total, self.done, self.began, self.phase = path, total, 0.0, time.perf_counter(), "starting"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.write()

    def tick(self, work: float) -> None:
        self.done += work
        self.write()

    def start(self, phase: str) -> None:
        self.phase = phase
        self.write()
        print(phase, flush=True)

    def write(self) -> None:
        elapsed = time.perf_counter() - self.began
        lines = [f"phase: {self.phase}", f"done: {100 * min(self.done / self.total, 1):.0f}%"]
        if self.done:
            lines.append(f"time left: about {timedelta(seconds=round(max(self.total - self.done, 0) * elapsed / self.done))}")
        lines.append(f"updated: {datetime.now():%Y-%m-%d %H:%M:%S}")
        self.path.write_text("\n".join(lines) + "\n", "utf-8")


def check_contract(path: Path) -> None:
    """Refuse a plan that does not follow the current evaluation contract. Finished plans can be repeated as they ran."""
    contract.check_files()
    plan = json.loads(path.read_text("utf-8"))
    if "evaluation" in plan:
        contract.check_plan(plan["evaluation"])
    elif path.stem not in FINISHED_PLANS:
        raise contract.ContractError(f"{path.name} needs an evaluation block, see docs/research-contracts.md")


def known_batches(folder: Path, prompt_id: str, text: str) -> list[list[dict]]:
    """Return the image records of one prompt in their original batches."""
    prompt = next(p for p in records.load("prompt", folder / "prompts.jsonl") if p["prompt_id"] == prompt_id)
    if prompt["text"] != text:
        raise records.RecordError(f"the known images use {prompt['text']!r} and not {text!r}")
    found: dict[str, list[dict]] = {}
    for image in records.load("image", folder / "images.jsonl"):
        if image["prompt_id"] == prompt_id:
            found.setdefault(image["batch_id"], []).append(image)
    batches = [sorted(batch, key=lambda i: i["batch_index"]) for batch in found.values()]
    if not batches or any(len(b) != b[0]["batch_size"] or any(i["status"] != "ok" for i in b) for b in batches):
        raise records.RecordError(f"the known images of {prompt_id} are missing, failed or shared their batch with other prompts")
    return batches


def run_components(args, root: Path, parser: argparse.ArgumentParser) -> int:
    """Repeat known generic images, build one direction for each name and measure the known runs along them."""
    import numpy as np
    import torch

    from semantic_expansion.backends.krea2 import PIXELS_PER_TOKEN

    if args.tokenizer is not None and not args.tokenizer.is_dir():
        parser.error(f"{args.tokenizer} is not a local folder")
    plan = json.loads(args.plan.read_text("utf-8"))
    kinds, names = list(plan["kinds"]), list(plan["kinds"].values())
    h = next(h for h in load_hierarchies(args.concepts, ["development"]) if h["hierarchy_id"] == plan["hierarchy_id"])
    generic, group = h["generic_prompt"], h["hierarchy_id"]
    batches = known_batches(args.known, f"{group}.generic", generic)
    measured, fit = [i["seed"] for b in batches for i in b], list(plan["direction_seeds"])
    if set(measured) & set(fit) or len(set(fit)) != len(fit):
        parser.error("the seeds of the directions must be different and not among the measured seeds")
    folder, stem = args.results / COMPONENTS_ID, f"components.{args.variant}"
    if (folder / f"{stem}.json").exists():
        parser.error(f"{folder / stem}.json exists. A second measurement needs another results folder")
    sampler = InterventionSampler(ARMS[f"{args.variant}-native"], {args.variant: args.weights}, args.text_encoder, args.tokenizer, args.vae)
    pair = design.Pair(f"{group}.{kinds[0]}", generic, names[0], names[0], names[0])
    if stop := blocking(check_pair(sampler, pair, args), [plan["site"]]):
        print(f"stopped before the replay: failed {stop}", flush=True)
        return 1

    batch, depth = plan["batch_size"], len(sampler.transformer.transformer_blocks)
    prefix = int(plan["site"].split(".")[1]) + 1
    paired = len(names) * len(plan["steps"]) * (prefix + max(plan["blocks"]) + 1) / depth
    until = max(plan["steps"]) + 1
    progress = WorkProgress(
        args.runs / f"{COMPONENTS_ID}.{args.variant}.progress.txt",
        len(measured) * (sampler.config.steps + until) + len(fit) * (until + paired),
    )
    print(f"progress file: {progress.path.resolve()}", flush=True)
    reader = components.Reader(sampler, generic, plan["blocks"], plan["steps"], progress.tick)
    cells = [(b, t) for b in reader.blocks for t in reader.steps]

    progress.start("repeating the known images")
    replay = []
    for known in batches:
        hashes = reader.replay([i["seed"] for i in known])
        replay += [{"seed": i["seed"], "known": i["sha256"], "repeated": h, "equal": h == i["sha256"]} for i, h in zip(known, hashes)]
    known_manifest = json.loads((args.known / "manifest.json").read_text("utf-8"))
    manifest = sampler.manifest_for(COMPONENTS_ID, f"{COMPONENTS_ID}.{args.variant}", [*measured, *fit], root)
    report = {
        "manifest": manifest, "plan": plan, "generic": generic, "measured_seeds": measured, "replay": replay,
        "known_runtime": {"model": known_manifest["model"], "runtime": known_manifest["runtime"]},
        "measured": all(row["equal"] for row in replay),
    }  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        (folder / f"{stem}.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", "utf-8")

    if not report["measured"]:
        save()
        progress.start("stopped: a repeated image differs from the known one, so nothing was measured")
        return 1

    progress.start("building the directions")
    parts = [reader.changes(fit[i : i + batch], names, plan["site"]) for i in range(0, len(fit), batch)]
    built = {cell: components.directions(torch.cat([p[cell] for p in parts], 1)) for cell in cells}
    progress.start("measuring the known runs")
    read = [reader.projections([i["seed"] for i in known], {cell: units for cell, (units, _) in built.items()}) for known in batches]
    values = {cell: torch.cat([r[cell] for r in read]) for cell in cells}
    if not all(v.isfinite().all() for v in values.values()):
        raise RuntimeError("a projection is not finite")
    report["axes"] = {
        "kinds": kinds, "direction_seeds": fit, "measured_seeds": measured,
        "change_along": "changed kind, direction seed, direction", "components": "measured seed, kind", "highest": "measured seed, kind",
        "highest_centered": "measured seed, kind", "border_share": "kind",
    }  # fmt: skip
    report["cells"] = []
    rows, columns = (n // PIXELS_PER_TOKEN for n in (sampler.config.height, sampler.config.width))
    for block, step in cells:
        mean, highest = components.summary(values[block, step], plan["highest_share"])
        report["cells"].append(
            {
                "block": block, "step": step, "directions": built[block, step][1], "components": mean.tolist(), "highest": highest.tolist(),
                **components.positions(values[block, step], plan["highest_share"], (rows, columns)),
            }
        )  # fmt: skip
    # Positions go from left to right, and then from the top row to the bottom row.
    maps = torch.stack([torch.stack([values[b, t].transpose(0, 1) for t in reader.steps]) for b in reader.blocks])
    np.savez_compressed(
        folder / f"positions.{args.variant}.npz", projection=maps.numpy(), axes=np.array(["block", "step", "kind", "seed", "position"]),
        block=np.array(reader.blocks), step=np.array(reader.steps), kind=np.array(kinds), seed=np.array(measured),
        grid=np.array([rows, columns]),
    )  # fmt: skip
    save()
    progress.start("finished")
    return 0


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "plan", "run", "capture", "added", "name-space", "amplify", "place", "compose", "components"):
        p = sub.add_parser(name)
        p.add_argument("--tokenizer", type=Path, required=name in ("plan", "compose"), help="local Qwen tokenizer folder")
        p.add_argument("--concepts", type=Path, default=root / "concepts")
        if name in ("check", "plan", "run"):
            p.add_argument("--plan", type=Path, default=root / "experiments" / "swaps-example.json")
        if name != "plan":
            p.add_argument("--variant", choices=("raw", "turbo"), required=True)
            p.add_argument("--weights", required=True, help="transformer: safetensors file or folder")
            p.add_argument("--text-encoder", required=True, help="Qwen3-VL-4B-Instruct: local file or folder")
            p.add_argument("--vae", required=True, help="Qwen-Image VAE: local file or folder")
            p.add_argument("--batch-size", type=int, default=4)
            p.add_argument("--runs", type=Path, default=root / "runs")
            p.add_argument("--results", type=Path, default=root / "results")
        if name in ("added", "name-space", "amplify", "place"):
            default = "added-tokens.json" if name == "added" else f"{name}.json"
            p.add_argument("--plan", type=Path, default=root / "experiments" / default)
        if name == "compose":
            p.add_argument("--plan", type=Path, default=root / "experiments" / "early-composition.json")
        if name == "components":
            p.add_argument("--plan", type=Path, default=root / "experiments" / "latent-components.json")
            p.add_argument("--known", type=Path, default=root / "results" / "krea2-gap-check", help="records of the images to repeat")
        if name == "capture":
            p.add_argument("--hierarchies", nargs="+", required=True)
            p.add_argument("--seeds", type=int, default=64)
            p.add_argument("--blocks", type=int, nargs="+", default=[0, 4, 9, 14, 20, 27])
            p.add_argument("--steps", type=int, nargs="+", help="default: four steps over the first half")
    p = sub.add_parser("probe")
    p.add_argument("run_dir", type=Path)
    p.add_argument("judgments", type=Path, help="judgment JSON Lines file")
    p.add_argument("--concepts", type=Path, default=root / "concepts")
    p.add_argument("--level", choices=("concept_id", "group"), default="concept_id")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("score-added", help="count blind labels for the runs of an added-token, name-space, amplification or place plan")
    p.add_argument("--experiment", choices=(ADDED_ID, NAME_SPACE_ID, AMPLIFY_ID, PLACE_ID), default=ADDED_ID)
    p.add_argument("--usual", nargs="*", default=[], help="concept ids that the unchanged prompt already shows")
    p.add_argument("--seen", nargs="*", default=[], help="concept ids that earlier interventions already brought out")
    p.add_argument("--variant", choices=("raw", "turbo"), required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=root / "runs")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("score-compose", help="judge the arms of an early-composition plan by blind labels")
    p.add_argument("--plan", type=Path, required=True, help="the plan, for its lists of usual and seen plants")
    p.add_argument("--variant", choices=("raw", "turbo"), required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--unchanged", type=Path, required=True, help="JSON object: seed to the listed plants of the unchanged image")
    p.add_argument("--runs", type=Path, default=root / "runs")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("score")
    p.add_argument("--variant", choices=("raw", "turbo"), required=True)
    p.add_argument("--concept-ids", nargs="+", required=True)
    p.add_argument("--concepts", type=Path, default=root / "concepts")
    p.add_argument("--screen", choices=sorted(SCREENS), help="score the runs of a plan with this screen option")
    p.add_argument("--labels", type=Path, help="blind labels as JSON Lines with image_id and clear. They decide a screen")
    p.add_argument("--judge-id", help="default: siglip2-so400m14-384; none compares only the layout", default="siglip2-so400m14-384")
    p.add_argument("--runs", type=Path, default=root / "runs")
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command in ("probe", "score"):
        if args.command == "probe":
            shown = {j["image_id"]: score.shown_concepts(j) for j in records.load("judgment", args.judgments)}
            hierarchies = load_hierarchies(args.concepts, ["development"])
            units = {c["concept_id"]: c[args.level] for h in hierarchies for c in h["concepts"]}
            images = records.load("image", args.run_dir / "images.jsonl")
            result = probe.report(args.run_dir / "features", shown, images, units)
        else:
            prefix = run_prefix({"screen": args.screen}, args.variant)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            if args.screen and args.labels:
                verdicts = score.label_report(args.runs, prefix, args.concept_ids, args.labels)
                args.output.with_suffix(".labels.json").write_text(json.dumps(verdicts, indent=2) + "\n", "utf-8")
            if args.screen and args.judge_id != "none":
                orders = [[c["concept_id"] for c in h["concepts"]] for h in load_hierarchies(args.concepts, ["development"])]
                order = next((o for o in orders if set(args.concept_ids) <= set(o)), None)
                if order is None:
                    parser.error("the concepts of a screen need to be in one development hierarchy")
                screen = score.screen_report(args.runs, prefix, args.concept_ids, args.judge_id, order)
                args.output.with_suffix(".scores.json").write_text(json.dumps(screen, indent=2) + "\n", "utf-8")
            result = []
            for concept in args.concept_ids:
                judged = {} if args.judge_id == "none" else score.score_pair(args.runs, prefix, concept, args.judge_id)
                result.append({"target": concept, **judged, "layout": score.layout_pair(args.runs, prefix, concept)})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
        return 0

    if args.command == "score-added":
        result = score.added_report(args.runs, f"{args.experiment}.{args.variant}", args.labels, args.usual, args.seen)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
        return 0
    if args.command == "score-compose":
        plan = json.loads(args.plan.read_text("utf-8"))
        prefix = f"{COMPOSITION_ID}.{args.variant}"
        result = score.composition_report(args.runs, prefix, args.labels, args.unchanged, plan["usual"], plan["seen"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
        return 0
    if args.command in ("run", "added", "name-space", "amplify", "place", "compose", "components"):
        try:
            check_contract(args.plan)
        except (contract.ContractError, OSError) as error:
            parser.error(str(error))
    if args.command == "amplify":
        return run_amplify(args, root, parser)
    if args.command == "place":
        return run_place(args, root, parser)
    if args.command == "compose":
        return run_composition(args, root, parser)
    if args.command == "components":
        return run_components(args, root, parser)
    if args.command in ("added", "name-space"):
        return run_added(args, root, parser)
    if args.tokenizer is not None and not args.tokenizer.is_dir():
        parser.error(f"{args.tokenizer} is not a local folder")
    hierarchies = load_hierarchies(args.concepts, ["development"])
    if args.command == "plan":
        from transformers import AutoTokenizer

        plan, pairs = load_plan(args.plan, hierarchies)
        rows_of = token_reader(AutoTokenizer.from_pretrained(args.tokenizer))
        for pair, _ in pairs:
            rows = {role: rows_of(pair.generic, pair.text(role)) for role in pair.prompt_ids}
            found = arms(plan, pair, rows)
            print(json.dumps({"pair": pair.pair_id, "arms": len(found), "images": (len(found) + len(reference_roles(plan))) * plan["seeds"]}))
            print("\n".join(f"  {r['role']:9} {r['claim']:11} {r['intervention_id']}" for r in found))
        return 0

    if args.command != "capture":
        plan, pairs = load_plan(args.plan, hierarchies)
    # A screen contains the named prompt as its own positive control.
    if args.command == "run" and not plan.get("evidence") and not plan.get("screen"):
        parser.error("the plan has no evidence: list the baseline runs that show each concept to be accessible by name")
    sampler = InterventionSampler(ARMS[f"{args.variant}-native"], {args.variant: args.weights}, args.text_encoder, args.tokenizer, args.vae)
    if args.command == "capture":
        steps = args.steps or sorted({round(i * sampler.config.steps / 8) for i in range(4)})
        for h in (h for h in hierarchies if h["hierarchy_id"] in args.hierarchies):
            seeds, run_id = list(range(args.seeds)), f"{CAPTURE_ID}.{args.variant}.{h['hierarchy_id']}"
            prompt = {
                "schema_version": "1.0", "prompt_id": f"{h['hierarchy_id']}.generic", "text": h["generic_prompt"],
                "condition": "generic", "hierarchy_id": h["hierarchy_id"], "concept_id": None, "context_id": "bare",
                "constraints": [], "named_concepts": [], "seeds": None,
            }  # fmt: skip
            sampler.prompt_of = {prompt["text"]: prompt["prompt_id"]}
            sampler.capture = (args.runs / run_id / "features", args.blocks, steps)
            execute(sampler, CAPTURE_ID, run_id, [prompt], seeds, args, root)
        return 0

    if args.command == "check":
        failed = [check_pair(sampler, pair, args) for pair, _ in pairs]
        return int(any(failed))

    first = plan.get("first_seed", 0)
    seeds, prefix = list(range(first, first + plan["seeds"])), run_prefix(plan, args.variant)
    work = []
    # Build and validate every arm before the first image.
    for pair, h in pairs:
        prompts = prompt_records(pair, h)
        rows = {role: sampler.rows_of(pair.generic, pair.text(role)) for role in pair.prompt_ids}
        work.append((pair, prompts, arms(plan, pair, rows, len(sampler.transformer.transformer_blocks))))
    for pair, *_ in work:
        if stop := blocking(check_pair(sampler, pair, args), plan["sites"]):
            print(f"stopped before the first image: {pair.pair_id} failed {stop}", flush=True)
            return 1
    total = sum(len(reference_roles(plan)) + len(found) for *_, found in work) * len(seeds)
    progress, finished = args.runs / f"{prefix}.progress.txt", []
    write_total_progress(progress, args.runs, finished, total)
    for pair, prompts, found in work:
        by_id = {p["prompt_id"]: p for p in prompts.values()}
        jobs = [(f"{prefix}.{pair.pair_id}.reference", None, [prompts[role] for role in reference_roles(plan)])]
        jobs += [(f"{prefix}.{r['intervention_id']}", r, [by_id[r["recipient_prompt_id"]]]) for r in found]
        for run_id, sampler.record, chosen in jobs:
            execute(sampler, prefix.split(".")[0], run_id, chosen, seeds, args, root)
            finished.append(run_id)
            write_total_progress(progress, args.runs, finished, total)
        comparison_sheet(args.runs, prefix, pair.pair_id, [r["intervention_id"] for r in found])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
