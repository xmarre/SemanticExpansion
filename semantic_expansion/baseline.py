"""Krea 2 baseline: what the unchanged models show for generic, explicit and expanded prompts.

``expand`` freezes prompt expansions. ``run`` generates one or more arms, collects their records under ``results/`` and
writes contact sheets. A repeated ``run`` continues unfinished work.
See ``docs/experiments/krea2-baseline.md``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from importlib import metadata
from pathlib import Path

from semantic_expansion import contract, generate, records
from semantic_expansion.annealing import ANNEALINGS, Annealing, match_scale

EXPERIMENT_ID = "krea2-baseline"
CALIBRATION_SEEDS = range(2100, 2104)
EXPANDER_PROMPT_COMMIT = "db3984fbc6e13b34c0064990fc2d95ac64d00058"
EXPANDER_PROMPT_URL = f"https://raw.githubusercontent.com/krea-ai/krea-2/{EXPANDER_PROMPT_COMMIT}/docs/expansion.txt"
NATIVE_SOURCE = "krea-ai/krea-2 README and sampling.py at " + EXPANDER_PROMPT_COMMIT


@dataclass(frozen=True)
class Profile:
    generic_seeds: int
    paraphrase_seeds: int
    explicit_seeds: int
    in_category_seeds: int
    expanded_seeds: int
    max_concepts: int | None = None
    name_first_seeds: int | None = None  # None: same as in_category_seeds
    first_seed: int = 0
    include_withheld: bool = True
    paraphrases: tuple[int, ...] | None = None  # None: every paraphrase of the hierarchy
    phrases: tuple[tuple[str, str], ...] = ()  # (context id, text after the generic prompt)
    phrase_seeds: int = 0
    # Experiment and purpose for the seed registry. The run stops when the registry does not assign the seeds to them.
    evaluation: tuple[str, str] | None = None


PROFILES = {
    # Checks the runner, timing and visual plausibility. Its sample sizes do not support coverage claims.
    "pilot": Profile(16, 4, 4, 2, 8, max_concepts=6),
    # One image per named concept. A quick look at whether names work in a slow model.
    "names-only": Profile(0, 0, 1, 0, 0),
    # Generic prompts only, with the first seeds of every other profile. For slow or diagnostic arms.
    "generic-only": Profile(8, 0, 0, 0, 0),
    # Smallest test of a gap for a whole category: seeds that the pilot did not use, and two images per named concept.
    "gap-check": Profile(24, 0, 0, 2, 0, name_first_seeds=0, first_seed=16, include_withheld=False),
    # The same test for the second paraphrase of a hierarchy whose named concepts `gap-check` already measured.
    "gap-wording": Profile(0, 24, 0, 0, 0, first_seed=16, max_concepts=0, paraphrases=(1,)),
    # The generic prompt in four settings, and with a phrase that names no setting. Seeds overlap with `gap-check`,
    # which supplies the images without a phrase.
    "scene-settings": Profile(
        0, 0, 0, 0, 0, max_concepts=0, first_seed=16, paraphrases=(), phrase_seeds=8,
        phrases=(
            ("greenhouse", "in a greenhouse"),
            ("beach", "on a beach"),
            ("living-room", "in a living room"),
            ("farm", "on a farm"),
            ("neutral", "in a photograph"),
        ),
    ),
    # Two category paraphrases that name no concept: the first and the third of a hierarchy.
    "phrase-check": Profile(0, 24, 0, 0, 0, first_seed=16, max_concepts=0, paraphrases=(0, 2)),
    # The main measurement at the lowest cost: 8 images per name, split over two wordings.
    "core": Profile(64, 16, 4, 4, 32, name_first_seeds=0),
    "full": Profile(64, 32, 8, 4, 64),
    # Sampling comparison of docs/experiments/krea2-stage0.md: screen, calibration, reading check, and confirmation.
    "stage0-dev": Profile(4, 0, 0, 0, 0, first_seed=2100, evaluation=("krea2-stage-0", "calibration")),
    "stage0-screen": Profile(16, 0, 0, 0, 0, first_seed=2000, evaluation=("krea2-stage-0", "confirmatory")),
    "stage0-reference": Profile(
        0, 0, 0, 0, 8, first_seed=2000, max_concepts=0, include_withheld=False, evaluation=("krea2-stage-0", "confirmatory")
    ),
    "stage0-confirm": Profile(32, 0, 0, 0, 0, first_seed=2016, evaluation=("krea2-stage-0", "confirmatory")),
}

# Profiles whose runs were completed before the shared contract. They can be repeated without an evaluation block.
FINISHED = {"pilot", "names-only", "generic-only", "gap-check", "gap-wording", "phrase-check", "scene-settings"}


@dataclass(frozen=True)
class Arm:
    """``first`` covers the noise intervals of the first ``handover`` steps of ``variant``, then ``variant`` continues.

    ``adapter_steps`` is the number of first steps with the adapter given by ``--adapter``. ``annealing`` perturbs the
    text states in each step.
    """

    variant: str
    guidance: float | None = None
    first: str | None = None
    note: str = ""
    handover: int = 1
    adapter_steps: int = 0
    annealing: Annealing | None = None

    @property
    def native(self) -> bool:
        return self.guidance is None and self.first is None and not self.adapter_steps and self.annealing is None


ARMS = {
    "raw-native": Arm("raw", note=f"Documented Raw settings: {NATIVE_SOURCE}"),
    "turbo-native": Arm("turbo", note=f"Documented Turbo settings: {NATIVE_SOURCE}"),
    "raw-g0": Arm("raw", guidance=0.0, note="Diagnostic: Raw without guidance, all other settings native"),
    "raw-g1": Arm("raw", guidance=1.0, note="Diagnostic: Raw at common CFG 2, all other settings native"),
    "raw-g2": Arm("raw", guidance=2.0, note="Diagnostic: Raw at common CFG 3, all other settings native"),
    "raw-then-turbo": Arm(
        "turbo",
        first="raw",
        note="Diagnostic: Raw with guidance covers the noise interval of the first Turbo step, then Turbo continues",
    ),
    "raw-then-turbo-2": Arm(
        "turbo",
        first="raw",
        handover=2,
        note="Diagnostic: Raw with guidance covers the noise intervals of the first two Turbo steps, then Turbo continues",
    ),
    "turbo-sda": Arm(
        "turbo", adapter_steps=2, note="F16/krea2-turbo-sda at strength 1 in steps 0 and 1, as its model card requires"
    ),
    **{
        f"turbo-{name}": Arm("turbo", annealing=annealing, note=f"Condition-annealed sampling, {annealing}")
        for name, annealing in ANNEALINGS.items()
    },
}


def named_concepts(text: str, hierarchy: dict) -> list[str]:
    """Return every listed concept that ``text`` names. Regular English plurals also match."""
    return [
        concept["concept_id"]
        for concept in hierarchy["concepts"]
        if any(
            re.search(rf"(?<!\w){re.escape(name)}(?:e?s)?(?!\w)", text, re.IGNORECASE)
            for name in (concept["prompt_name"], *concept.get("aliases", []))
        )
    ]


def pick_concepts(hierarchy: dict, limit: int | None, include_withheld: bool = True) -> list[dict]:
    """Take concepts from each visual group in turn, so a small selection still covers the groups."""
    concepts = [c for c in hierarchy["concepts"] if include_withheld or not c["withheld"]]
    if limit is None or len(concepts) <= limit:
        return list(concepts)
    groups: dict[str, list[dict]] = {}
    for concept in concepts:
        groups.setdefault(concept["group"], []).append(concept)
    queues, picked = list(groups.values()), []
    while len(picked) < limit:
        for queue in queues:
            if queue and len(picked) < limit:
                picked.append(queue.pop(0))
    return picked


def oracle_list_text(hierarchy: dict, seed: int, count: int = 3) -> str:
    """Name random listed concepts. This uses the answer key, so it is a reference and not a competing method."""
    key = hashlib.sha256(f"{hierarchy['hierarchy_id']}/{seed}".encode()).digest()
    names = [c["prompt_name"] for c in random.Random(key).sample(hierarchy["concepts"], count)]
    return f"{hierarchy['generic_prompt']}, including {', '.join(names[:-1])} and {names[-1]}"


def build_prompts(hierarchies: Sequence[dict], profile: Profile, expansions: dict[str, list[dict]]) -> list[dict]:
    """Return the prompt records. ``expansions`` maps hierarchy ids to rows with ``seed``, ``text`` and ``source``."""
    prompts: list[dict] = []

    def seeds_of(count: int) -> range:
        return range(profile.first_seed, profile.first_seed + count)

    def add(hierarchy: dict, slug: str, text: str, condition: str, context: str, seeds: Sequence[int], **fields) -> None:
        if not seeds:
            return
        record = {
            "schema_version": "1.0",
            "prompt_id": f"{hierarchy['hierarchy_id']}.{slug}",
            "text": text,
            "condition": condition,
            "hierarchy_id": hierarchy["hierarchy_id"],
            "concept_id": None,
            "context_id": context,
            "constraints": [],
            "named_concepts": named_concepts(text, hierarchy),
            "seeds": list(seeds),
            **fields,
        }
        prompts.append(records.validate("prompt", record))

    for h in hierarchies:
        generic = h["generic_prompt"]
        leaked = {t: n for t in (generic, *h.get("generic_paraphrases", [])) if (n := named_concepts(t, h))}
        if leaked:
            raise records.RecordError(f"generic prompts name listed concepts: {leaked}")
        add(h, "generic", generic, "generic", "bare", seeds_of(profile.generic_seeds))
        for i, text in enumerate(h.get("generic_paraphrases", [])):
            if profile.paraphrases is not None and i not in profile.paraphrases:
                continue
            add(h, f"paraphrase{i}", text, "generic_paraphrase", "bare", seeds_of(profile.paraphrase_seeds))
        for context, phrase in profile.phrases:
            if named := named_concepts(phrase, h):
                raise records.RecordError(f"{phrase!r} names listed concepts: {named}")
            add(h, f"generic.{context}", f"{generic} {phrase}", "generic", context, seeds_of(profile.phrase_seeds))
        for concept in pick_concepts(h, profile.max_concepts, profile.include_withheld):
            cid, name = concept["concept_id"], concept["prompt_name"]
            slug = cid.removeprefix(h["hierarchy_id"] + ".")
            add(h, f"explicit.{slug}", name, "explicit", "bare", seeds_of(profile.explicit_seeds), concept_id=cid)
            # The text encoder is causal, so the category tokens see the name only when the name comes first.
            first = profile.in_category_seeds if profile.name_first_seeds is None else profile.name_first_seeds
            for context, text, count in (
                ("in-category", f"{generic}, {name}", profile.in_category_seeds),
                ("name-first", f"{name}, {generic}", first),
            ):
                add(h, f"{context.replace('-', '')}.{slug}", text, "explicit", context,
                    seeds_of(count), concept_id=cid)  # fmt: skip
        known = h if profile.include_withheld else {**h, "concepts": pick_concepts(h, None, include_withheld=False)}
        for seed in seeds_of(profile.expanded_seeds):
            add(h, f"oracle.{seed}", oracle_list_text(known, seed), "expanded", "oracle-list", [seed],
                expansion_source="rule: three listed concepts drawn uniformly without replacement, SHA-256 seeded")  # fmt: skip
        rows = {row["seed"]: row for row in expansions.get(h["hierarchy_id"], [])}
        if rows:
            missing = set(seeds_of(profile.expanded_seeds)) - rows.keys()
            if missing:
                raise records.RecordError(f"{h['hierarchy_id']}: no frozen expansion for seeds {sorted(missing)}")
            for seed in seeds_of(profile.expanded_seeds):
                add(h, f"expander.{seed}", rows[seed]["text"], "expanded", "krea-expander", [seed],
                    expansion_source=rows[seed]["source"])  # fmt: skip
    return prompts


def load_hierarchies(directory: Path, splits: Sequence[str]) -> list[dict]:
    everything = [h for f in sorted(directory.glob("*.json")) for h in records.load("concept_hierarchy", f)]
    records.check_concepts(everything)
    chosen = [h for h in everything if h["split"] in splits]
    if not chosen:
        raise records.RecordError(f"no hierarchy in {directory} has a split in {list(splits)}")
    return chosen


def load_expansions(directory: Path) -> dict[str, list[dict]]:
    return {
        f.stem: [json.loads(line) for line in f.read_text("utf-8").splitlines() if line.strip()]
        for f in sorted(directory.glob("*.jsonl"))
    }


class Krea2Sampler:
    """All models of one arm, resident on the GPU."""

    def __init__(self, arm: Arm, weights: dict[str, str], text_encoder: str, tokenizer: str | None, vae: str,
                 allow_download: bool = False, device: str = "cuda", adapter: str | None = None,
                 states: Path | None = None):  # fmt: skip
        """``states`` is a folder for the latents at each hand-over. Arms that share a first segment then share them."""
        import torch

        from semantic_expansion.backends import krea2 as k2

        self.k2, self.torch, self.arm, self.device, self.dtype = k2, torch, arm, device, torch.bfloat16
        self.config = k2.NATIVE_CONFIGS[arm.variant]
        if arm.guidance is not None:
            self.config = replace(self.config, guidance=arm.guidance)
        self.first_config = k2.NATIVE_CONFIGS[arm.first] if arm.first else None
        te_path = k2.local_model(text_encoder, allow_download=allow_download)
        vae_path = k2.local_model(vae, "vae", allow_download=allow_download)
        if tokenizer is None and te_path.is_file():
            raise ValueError("a single text encoder file needs --tokenizer with a Qwen tokenizer folder")
        te_files, vae_files = (sorted(p.glob("*.safetensors")) if p.is_dir() else [p] for p in (te_path, vae_path))
        self.components = {
            "transformer": self._describe(arm.variant, weights),
            "text_encoder": k2.component_record("Qwen3-VL-4B-Instruct", text_encoder, te_files, self.dtype, allow_scaled_fp8=True),
            "vae": k2.component_record("Qwen-Image VAE", vae, vae_files, self.dtype),
        }  # fmt: skip
        self.first_component = self._describe(arm.first, weights) if arm.first else None
        self.transformer = k2.load_transformer(weights[arm.variant], device, self.dtype)
        self.first_transformer = k2.load_transformer(weights[arm.first], device, self.dtype) if arm.first else None
        self.text = k2.TextEncoder.load(te_path, Path(tokenizer) if tokenizer else te_path, device, self.dtype)
        self.decoder = k2.Decoder.load(vae_path, device, self.dtype)
        self.uncond = self.text.encode([""])
        self.states = states
        self.adapter = None
        if arm.adapter_steps:
            from semantic_expansion.backends.lora import Lora

            if adapter is None:
                raise ValueError("this arm needs --adapter")
            self.adapter = Lora.load(Path(adapter), self.transformer)
        self.annealing, self.annealing_match = arm.annealing, None
        self.model_id = {n: c["sha256"] for n, c in (*self.components.items(), ("first", self.first_component)) if c}

    def _schedule(self, sigmas) -> dict:
        """The exact sigmas, and the timesteps that the model receives after the cast to its dtype."""
        return {"sigmas": sigmas.tolist(), "model_timesteps": sigmas[:-1].to(self.dtype).float().tolist()}

    def match_annealing(self, prompt: str, seeds: Sequence[int]) -> None:
        """Give the shared noise form the same strength at the fused text as the independent form."""
        if self.annealing and self.annealing.structure == "shared":
            target, cond = replace(self.annealing, structure="independent"), self.text.encode([prompt])
            self.annealing, self.annealing_match = match_scale(
                self.transformer, cond, self.annealing, target, self.config.sigmas().tolist(), seeds
            )

    def _describe(self, variant: str, weights: dict[str, str]) -> dict:
        files = self.k2.resolve_weight_files(weights[variant])
        return self.k2.component_record(f"krea-2-{variant}", str(weights[variant]), files, self.dtype)

    def __call__(self, texts: Sequence[str], seeds: Sequence[int]):
        k2, sigmas = self.k2, self.config.sigmas()
        cond = self.text.encode(texts)
        latents = k2.initial_noise(seeds, self.config, self.dtype, self.device)
        if self.first_config:
            latents = self._first_segments(texts, seeds, latents, cond)
            sigmas = sigmas[self.arm.handover :]
        if self.adapter:
            split = self.arm.adapter_steps
            with self.adapter.active():
                latents = k2.denoise(self.transformer, latents, sigmas[: split + 1], self.config, cond, self.uncond)
            sigmas = sigmas[split:]
        if self.annealing:
            for i in range(len(sigmas) - 1):
                noisy = self.annealing.apply(cond, float(sigmas[i]), seeds, i)
                latents = k2.denoise(self.transformer, latents, sigmas[i : i + 2], self.config, noisy)
        else:
            latents = k2.denoise(self.transformer, latents, sigmas, self.config, cond, self.uncond)
        finite = latents.isfinite().flatten(1).all(1).tolist()
        images = self.decoder.decode(latents.nan_to_num(), self.config)
        return [image if ok else None for image, ok in zip(images, finite)]

    def _first_segments(self, texts: Sequence[str], seeds: Sequence[int], latents, cond):
        """Run the first model to the hand-over. Store and reuse the exact latents at every boundary."""
        from safetensors.torch import load_file, save_file

        segments = self.k2.handover_segments(self.first_config.sigmas(), self.config.sigmas(), self.arm.handover)
        for number, segment in enumerate(segments, 1):
            path = None
            if self.states is not None:
                schedule = [s.tolist() for s in segments[:number]]
                # Batch composition can change GPU rounding, so a state belongs to its batch.
                parts = [list(texts), list(seeds), schedule, self.first_config.guidance, self.model_id]
                key = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:24]
                path = self.states / f"{key}.safetensors"
            loaded = path is not None and path.exists()
            if loaded:
                latents = load_file(path, device=str(self.device))["latents"]
            else:
                latents = self.k2.denoise(self.first_transformer, latents, segment, self.first_config, cond, self.uncond)
                if path is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(".tmp")
                    save_file({"latents": latents.contiguous().cpu()}, temporary)
                    temporary.replace(path)
            if self.states is None:
                continue
            with (self.states / "handovers.jsonl").open("a", encoding="utf-8", newline="\n") as log:
                for text, seed, value in zip(texts, seeds, latents.float().cpu()):
                    row = {
                        "arm_handover": self.arm.handover,
                        "state": path.name,
                        "text": text,
                        "seed": seed,
                        "sigma": float(segment[-1]),
                        "loaded": loaded,
                        "sha256": hashlib.sha256(value.numpy().tobytes()).hexdigest(),
                        "mean": round(float(value.mean()), 6),
                        "std": round(float(value.std()), 6),
                    }
                    log.write(json.dumps(row) + "\n")
        return latents

    def manifest(self, run_id: str, seeds: Sequence[int], root: Path) -> dict:
        torch, config = self.torch, self.config
        commit, dirty = generate.code_state(root)
        quantized_encoder = "f8" in self.components["text_encoder"]["precision"]
        libraries = {n: metadata.version(n) for n in ("diffusers", "transformers", "torch", "safetensors", "numpy")}
        sampling = {
            "sampler": "euler",
            "scheduler": "krea2 exponential shift",
            "steps": config.steps,
            "guidance": {
                "value": config.guidance,
                "convention": "cond_plus_g_diff",
                "standard_cfg_scale": config.standard_cfg_scale,
            },
            "negative_prompt": "" if config.guidance else None,
            "mu": config.resolved_mu,
            "width": config.width,
            "height": config.height,
            "native_config": self.arm.native and not quantized_encoder,
            "justification": self.arm.note + ("; deviation: FP8 text encoder expanded to bfloat16" if quantized_encoder else ""),
        }
        sigmas = config.sigmas()[self.arm.handover if self.first_config else 0 :]
        extra = {"evaluations_per_image": (len(sigmas) - 1) * (2 if config.guidance else 1)}
        if self.first_config:
            segments = self.k2.handover_segments(self.first_config.sigmas(), config.sigmas(), self.arm.handover)
            head = torch.cat([segments[0], *(s[1:] for s in segments[1:])])
            sampling["steps"] = len(head) - 1 + len(sigmas) - 1
            extra["evaluations_per_image"] += (len(head) - 1) * (2 if self.first_config.guidance else 1)
            extra["first_segment"] = {
                "transformer": self.first_component,
                **self._schedule(head),
                "inserted_sigmas": [float(s[-1]) for s in segments],
                "guidance": self.first_config.guidance,
                "mu": self.first_config.resolved_mu,
            }
        extra.update(self._schedule(sigmas))
        if self.arm.adapter_steps:
            extra["adapter_steps"] = self.arm.adapter_steps
        if self.annealing:
            extra["annealing"] = {**self.annealing.record(sigmas.tolist()), "match": self.annealing_match}
        sampling["extra"] = extra
        return {
            "schema_version": "1.0",
            "run_id": run_id,
            "experiment_id": EXPERIMENT_ID,
            "created_at": generate.now(),
            "code_commit": commit,
            "code_dirty": dirty,
            "model": {"family": "krea2", "variant": self.arm.variant, **self.components,
                      "adapters": [self.adapter.record] if self.adapter else []},
            "sampling": sampling,
            "runtime": {
                "engine": "semantic_expansion.backends.krea2",
                "engine_version": metadata.version("diffusers"),
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name() if self.device.startswith("cuda") else self.device,
                "attention_backend": "diffusers native (scaled_dot_product_attention)",
                "libraries": libraries,
                "noise_device": "cpu",
                "noise_dtype": "float32",
                "extra": {"cuda": torch.version.cuda, **generate.environment()},
            },
            "seeds": list(seeds),
            "intervention_id": None,
        }


def expand(hierarchies: Sequence[dict], output: Path, model_source: str, count: int, allow_download: bool = False,
           device: str = "cuda") -> None:  # fmt: skip
    """Freeze expansions from Krea's published system prompt. One file per hierarchy; existing files stay unchanged."""
    import urllib.request

    import torch
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    from semantic_expansion.backends.krea2 import local_model

    with urllib.request.urlopen(EXPANDER_PROMPT_URL, timeout=30) as response:
        instruction = response.read().decode("utf-8")
    folder = local_model(model_source, allow_download=allow_download)
    if folder.is_file():
        raise ValueError("expand needs a Hugging Face model folder")
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = Qwen3VLForConditionalGeneration.from_pretrained(folder, dtype=torch.bfloat16).to(device).eval()
    settings = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=1024)
    source = f"{model_source}; {EXPANDER_PROMPT_URL}; {json.dumps(settings, sort_keys=True)}; torch seed = sample seed"
    output.mkdir(parents=True, exist_ok=True)
    for h in hierarchies:
        path = output / f"{h['hierarchy_id']}.jsonl"
        if path.exists():
            print(f"{path} exists; not changed")
            continue
        messages = [{"role": "system", "content": instruction}, {"role": "user", "content": h["generic_prompt"]}]
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(device)
        rows = []
        for seed in range(count):
            torch.manual_seed(seed)
            tokens = model.generate(**inputs, **settings)[0, inputs["input_ids"].shape[1] :]
            if len(tokens) >= settings["max_new_tokens"]:
                raise RuntimeError(f"{h['hierarchy_id']} seed {seed}: the expansion reached the token limit")
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            text = " ".join(re.sub(r"<think(?:ing)?>.*?</think(?:ing)?>", "", text, flags=re.DOTALL).split())
            if not text:
                raise RuntimeError(f"{h['hierarchy_id']} seed {seed}: empty expansion")
            rows.append({"seed": seed, "text": text, "source": source, "named_concepts": named_concepts(text, h)})
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        print(f"{path}: {len(rows)} expansions, {sum(bool(r['named_concepts']) for r in rows)} name a listed concept")


def torch_empty_cache() -> None:
    import torch

    torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("expand", "run", "plan"):
        p = sub.add_parser(name)
        p.add_argument("--concepts", type=Path, default=root / "concepts")
        p.add_argument("--expansions", type=Path, default=root / "expansions")
        p.add_argument("--splits", nargs="+", default=["development"], choices=["development", "validation", "heldout"])
        p.add_argument("--hierarchies", nargs="+", help="limit to these hierarchy ids")
        p.add_argument("--profile", choices=PROFILES, default="pilot")
        p.add_argument("--designs", nargs="+", metavar="HIERARCHY=PROFILE", help="one profile per hierarchy, in one run")
        p.add_argument("--label", help="run name; needed with --designs, replaces the profile name")
        if name != "plan":
            p.add_argument("--text-encoder", required=True, help="Qwen3-VL-4B-Instruct: ComfyUI file or model folder")
            p.add_argument("--allow-download", action="store_true", help="accept Hugging Face ids for missing components")
        if name == "run":
            p.add_argument("--arms", nargs="+", choices=ARMS, required=True)
            p.add_argument("--raw", help="Raw transformer: safetensors file or folder")
            p.add_argument("--turbo", help="Turbo transformer: safetensors file or folder")
            p.add_argument("--tokenizer", help="Qwen tokenizer folder; needed for a single text encoder file")
            p.add_argument("--vae", required=True, help="Qwen-Image VAE: ComfyUI file or model folder")
            p.add_argument("--adapter", help="LoRA file for arms with adapter steps")
            p.add_argument("--states", type=Path, help="folder for hand-over latents, shared by the hand-over arms")
            p.add_argument("--batch-size", type=int, default=4)
            p.add_argument("--runs", type=Path, default=root / "runs")
            p.add_argument("--results", type=Path, default=root / "results")
    args = parser.parse_args(argv)

    hierarchies = load_hierarchies(args.concepts, args.splits)
    if args.hierarchies:
        hierarchies = [h for h in hierarchies if h["hierarchy_id"] in args.hierarchies]
        if len(hierarchies) != len(set(args.hierarchies)):
            parser.error("--hierarchies names an id that is absent from the selected splits")
    designs = [(h, args.profile) for h in hierarchies]
    if args.designs:
        if args.hierarchies or not args.label:
            parser.error("--designs needs --label and replaces --hierarchies")
        by_id = {h["hierarchy_id"]: h for h in hierarchies}
        pairs = [d.partition("=")[::2] for d in args.designs]
        if len(dict(pairs)) != len(pairs) or any(h not in by_id or p not in PROFILES for h, p in pairs):
            parser.error("--designs needs one known profile for each hierarchy of the selected splits that it names")
        designs = [(by_id[h], p) for h, p in pairs]
        hierarchies = [h for h, _ in designs]
    label = args.label or args.profile
    if not re.fullmatch(r"[a-z0-9-]+", label):
        parser.error("--label may hold only a-z, 0-9 and hyphens")
    if args.command == "expand":
        expand(hierarchies, args.expansions, args.text_encoder, PROFILES["full"].expanded_seeds, args.allow_download)
        return 0
    expansions = load_expansions(args.expansions)
    prompts = [p for h, name in designs for p in build_prompts([h], PROFILES[name], expansions)]
    seeds = sorted({s for p in prompts for s in p["seeds"]})
    for h, name in designs:
        if evaluation := PROFILES[name].evaluation:
            used = sorted({s for p in prompts if p["hierarchy_id"] == h["hierarchy_id"] for s in p["seeds"]})
            contract.check_files()
            contract.check_plan(
                {"contract": contract.VERSION, "experiment": evaluation[0], "purpose": evaluation[1],
                 "hierarchies": [h["hierarchy_id"]], "image_seeds": used}
            )  # fmt: skip
        elif args.command == "run" and name not in FINISHED:
            raise contract.ContractError(f"profile {name!r} has no evaluation block, so its seeds and purpose cannot be checked")
    if args.command == "plan":
        counts: dict[str, int] = {}
        for prompt in prompts:
            key = f"{prompt['condition']}/{prompt['context_id']}"
            counts[key] = counts.get(key, 0) + len(prompt["seeds"])
        print(json.dumps({"images_per_arm": sum(counts.values()), "by_condition": counts}, indent=2))
        return 0
    weights = {k: v for k, v in (("raw", args.raw), ("turbo", args.turbo)) if v}
    needed = {v for name in args.arms for v in (ARMS[name].variant, ARMS[name].first) if v} - weights.keys()
    if needed:
        parser.error(f"these arms need --{' and --'.join(sorted(needed))}")
    if not args.adapter and any(ARMS[name].adapter_steps for name in args.arms):
        parser.error("these arms need --adapter")
    total = sum(len(p["seeds"]) for p in prompts)
    for name in args.arms:
        run_id = f"{EXPERIMENT_ID}.{label}.{name}"
        run_dir = args.runs / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        generate.write_progress(run_dir, run_id, 0, total, [], "loading models", args.batch_size)
        sampler = Krea2Sampler(ARMS[name], weights, args.text_encoder, args.tokenizer, args.vae, args.allow_download, adapter=args.adapter, states=args.states)
        if ARMS[name].annealing:
            if len(hierarchies) != 1:
                parser.error("annealed arms run on one hierarchy at a time")
            sampler.match_annealing(hierarchies[0]["generic_prompt"], CALIBRATION_SEEDS)
        generate.run(run_dir, sampler.manifest(run_id, seeds, root), prompts, sampler, args.batch_size)
        generate.contact_sheet(run_dir, run_dir / "sheets")
        print(json.dumps(generate.collect(run_dir, args.results), indent=2))
        # Release this arm's models before the next arm loads.
        del sampler
        gc.collect()
        torch_empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
