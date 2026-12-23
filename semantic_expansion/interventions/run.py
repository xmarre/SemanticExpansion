"""Run conditioning interventions on Krea 2.

``check`` tests the tools on the loaded model without a judge. ``plan`` writes and counts the intervention records.
``run`` generates every arm of a plan and can be repeated to continue. ``capture`` generates unchanged images and keeps
their internal states. ``probe`` predicts the judged concepts from those states. ``score`` compares judged
arms with their controls.
All models are local files. No command downloads anything. See ``docs/experiments/krea2-swaps.md``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from semantic_expansion import generate, records
from semantic_expansion.baseline import ARMS, Krea2Sampler, load_hierarchies, named_concepts
from semantic_expansion.interventions import design, probe, score
from semantic_expansion.interventions.rows import PromptRows

EXPERIMENT_ID = "krea2-swaps"
CAPTURE_ID = "krea2-natural-flow"


def load_plan(path: Path, hierarchies: Sequence[dict]) -> tuple[dict, list[tuple[design.Pair, dict]]]:
    """Read a plan and check its names against the concept lists.

    A plan has ``pairs``, ``sites``, ``seeds`` and ``evidence``. ``evidence`` lists the baseline run ids that show each
    concept to be accessible by name. An arm without that evidence cannot separate a failed swap from a concept that
    the model does not render. ``cuts`` adds the attention arms. ``mixture`` has ``site`` and ``concept_ids``.
    """
    plan = json.loads(path.read_text("utf-8"))
    if unknown := plan.keys() - {"pairs", "sites", "seeds", "evidence", "mixture", "cuts"}:
        raise records.RecordError(f"unknown plan fields {sorted(unknown)}")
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
    conditions = {"generic": "generic", "name": "explicit", "unrelated": "unrelated", "filler": "generic_paraphrase"}
    result = {}
    for role, condition in conditions.items():
        text = pair.text(role)
        record = {
            "schema_version": "1.0",
            "prompt_id": pair.prompt_ids[role],
            "text": text,
            "condition": condition,
            "hierarchy_id": hierarchy["hierarchy_id"],
            "concept_id": pair.pair_id if role == "name" else None,
            "context_id": "bare" if role == "generic" else "in-category",
            "constraints": [],
            "named_concepts": named_concepts(text, hierarchy),
            "seeds": None,
        }
        result[role] = records.validate("prompt", record)
    return result


def arms(plan: dict, pair: design.Pair, rows: dict[str, PromptRows], blocks: int = 28) -> list[dict]:
    result = [r for site in plan["sites"] for r in design.factorial(pair, rows, site)]
    if plan.get("mixture"):
        site, names = plan["mixture"]["site"], plan["mixture"]["names"]
        result += design.mixture(pair, rows, site, names, plan["mixture"].get("semantic_seed", 0))
    if plan.get("cuts"):
        result += design.cuts(pair, blocks)
    ids = [r["intervention_id"] for r in result]
    if len(set(ids)) != len(ids):
        raise records.RecordError("two arms have the same id")
    return result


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

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rows_of = token_reader(self.text.tokenizer)

    def __call__(self, texts: Sequence[str], seeds: Sequence[int]):
        if self.record is None and self.capture is None:
            return super().__call__(texts, seeds)
        if self.record is not None:
            from semantic_expansion.interventions.compile import denoise_with

            latents = denoise_with(
                self.record, self.transformer, self.text.encode, self.rows_of, texts, seeds, self.config, self.uncond,
                self.dtype, self.device,
            )  # fmt: skip
        else:
            latents = self._captured(texts, seeds)
        finite = latents.isfinite().flatten(1).all(1).tolist()
        images = self.decoder.decode(latents.nan_to_num(), self.config)
        return [image if ok else None for image, ok in zip(images, finite)]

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


def comparison_sheet(runs: Path, stem: str, intervention_ids: Sequence[str], variant: str, columns: int = 8, thumb: int = 192) -> Path:
    """Write one image with a labelled row per unchanged prompt and per arm. Columns are equal seeds."""
    from PIL import Image, ImageDraw

    rows: dict[str, list[tuple[int, Path]]] = {}
    for run_id in (f"{stem}.reference", *(f"{EXPERIMENT_ID}.{variant}.{i}" for i in intervention_ids)):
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
    target = runs / f"{stem}.sheet.jpg"
    sheet.save(target, quality=88)
    return target


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "plan", "run", "capture"):
        p = sub.add_parser(name)
        p.add_argument("--tokenizer", type=Path, required=name == "plan", help="local Qwen tokenizer folder")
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
    p = sub.add_parser("score")
    p.add_argument("--variant", choices=("raw", "turbo"), required=True)
    p.add_argument("--concept-ids", nargs="+", required=True)
    p.add_argument("--judge-id", default="siglip2-so400m14-384")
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
            prefix = f"{EXPERIMENT_ID}.{args.variant}"
            result = [score.score_pair(args.runs, prefix, c, args.judge_id) for c in args.concept_ids]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
        return 0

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
            print(json.dumps({"pair": pair.pair_id, "arms": len(found), "images": (len(found) + 4) * plan["seeds"]}))
            print("\n".join(f"  {r['role']:9} {r['claim']:11} {r['intervention_id']}" for r in found))
        return 0

    if args.command != "capture":
        plan, pairs = load_plan(args.plan, hierarchies)
    if args.command == "run" and not plan.get("evidence"):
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
        from semantic_expansion.interventions.checks import failures, run_checks

        exit_code = 0
        for pair, _ in pairs:
            result = run_checks(
                sampler.transformer, sampler.text.encode, sampler.rows_of, pair, sampler.config, sampler.dtype, sampler.device
            )
            failed = failures(result)
            report = {"variant": args.variant, "pair": pair.pair_id, "failed": failed, "values": result}
            path = args.results / EXPERIMENT_ID / "checks" / f"{args.variant}.{pair.pair_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
            print(json.dumps(report, indent=2))
            exit_code |= bool(failed)
        return exit_code

    seeds = list(range(plan["seeds"]))
    for pair, h in pairs:
        prompts = prompt_records(pair, h)
        rows = {role: sampler.rows_of(pair.generic, pair.text(role)) for role in pair.prompt_ids}
        # Validate every arm before the first image.
        found = arms(plan, pair, rows, len(sampler.transformer.transformer_blocks))
        sampler.record = None
        execute(sampler, EXPERIMENT_ID, f"{EXPERIMENT_ID}.{args.variant}.{pair.pair_id}.reference", list(prompts.values()), seeds, args, root)  # fmt: skip
        for record in found:
            sampler.record = record
            recipient = next(p for p in prompts.values() if p["prompt_id"] == record["recipient_prompt_id"])
            execute(sampler, EXPERIMENT_ID, f"{EXPERIMENT_ID}.{args.variant}.{record['intervention_id']}", [recipient], seeds, args, root)  # fmt: skip
        comparison_sheet(args.runs, f"{EXPERIMENT_ID}.{args.variant}.{pair.pair_id}", [r["intervention_id"] for r in found], args.variant)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
