"""Measure the slot training on real batches, and compare every faster form with the unmodified reference.

It reads the model files, the encoded states and optionally a trained module. It writes only to ``--out`` and trains no
module that anyone keeps. Commands:

* ``environment``: versions, precision flags and attention backends. No model is loaded.
* ``campaign``: all variants below in order, within ``--limit-minutes``. Finished variants are skipped on a second call.

For each variant the campaign checks correctness first (``Gate``) and then the time. Protocol:
``docs/experiments/slot-training-performance.md``.
"""

from __future__ import annotations

import argparse
import copy
import gc
import gzip
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from semantic_expansion import contract, generate
from semantic_expansion.backends import krea2
from semantic_expansion.slots import gradients, train
from semantic_expansion.slots.fast import FastTrainer, Options, remove_adapters
from semantic_expansion.slots.objective import assign, cosine_cost

# None is the unmodified reference. Each later variant adds one change to an earlier one.
VARIANTS: dict[str, Options | None] = {
    "reference": None,
    "together-1": Options(together=1),
    "together-2": Options(together=2),
    "together-4": Options(together=4),
    "together-8": Options(together=8),
    "together-8-recompute": Options(together=8, checkpoint=True),
    "together-8-python-solver": Options(together=8, solver="python"),
    "together-8-fused-optimizer": Options(together=8, fused_optimizer=True),
    "together-8-half-adapter": Options(together=8, adapter_dtype="bfloat16"),
    "static-8": Options(together=8, static=True),
    # cuDNN builds a plan for each new shape, so attention backends are compared with one shape only.
    "static-8-cudnn": Options(together=8, static=True, attention="CUDNN_ATTENTION"),
    "static-8-efficient": Options(together=8, static=True, attention="EFFICIENT_ATTENTION"),
    "compiled-8": Options(together=8, static=True, compile="default"),
    "compiled-8-graphs": Options(together=8, static=True, compile="reduce-overhead"),
    "compiled-8-whole": Options(together=8, static=True, compile="default", whole=True),
    "compiled-8-autotune": Options(together=8, static=True, compile="max-autotune"),
}
# Their rounding differs by design, so the report lists them apart.
PRECISION_CHANGES = {"together-8-half-adapter"}


class Reordered(train.Trainer):
    """The reference with the seeds of every category in reverse order. Only rounding can differ."""

    def slots(self, wording, prompt, seeds, count):
        return super().slots(wording, prompt, seeds.flip(0), count).flip(0)


# Environment

def environment() -> dict:
    """Versions and settings that decide which kernels run. It holds no local path."""
    found = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "threads": {"intra": torch.get_num_threads(), "inter": torch.get_num_interop_threads(), "cpus": os.cpu_count()},
        "variables": {k: v for k, v in os.environ.items() if k in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "OMP_NUM_THREADS",
                      "CUDA_LAUNCH_BLOCKING", "CUDA_DEVICE_ORDER", "TRANSFORMERS_SDPA_FORCE_GQA")},
        "build": torch.__config__.show(),
    }  # fmt: skip
    from importlib.metadata import PackageNotFoundError, version

    for name in ("transformers", "diffusers", "triton", "numpy", "scipy", "transformer-engine", "flash-attn", "nvidia-cudnn-cu13", "nvidia-cublas"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    cuda = torch.backends.cuda
    found["precision"] = {"float32_matmul": torch.get_float32_matmul_precision(), "tf32_matmul": cuda.matmul.allow_tf32,
                          "tf32_cudnn": torch.backends.cudnn.allow_tf32, "deterministic": torch.are_deterministic_algorithms_enabled()}  # fmt: skip
    found["attention"] = {"flash": cuda.flash_sdp_enabled(), "efficient": cuda.mem_efficient_sdp_enabled(),
                          "math": cuda.math_sdp_enabled(), "cudnn": cuda.cudnn_sdp_enabled()}  # fmt: skip
    if torch.cuda.is_available():
        device = torch.cuda.get_device_properties(0)
        found["cudnn"] = torch.backends.cudnn.version()
        found["gpu"] = {"name": device.name, "capability": torch.cuda.get_device_capability(0), "memory_gb": device.total_memory / 1e9,
                        "bf16": torch.cuda.is_bf16_supported(), "allocator": torch.cuda.get_allocator_backend()}  # fmt: skip
        found["driver"] = smi("driver_version,power.limit,clocks.max.graphics,clocks.max.memory")
    found["tools"] = {name: shutil.which(name) is not None for name in ("nsys", "ncu", "gcc")}
    return found


def smi(fields: str) -> list[str] | None:
    try:
        run = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=10, check=True)  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    return [x.strip() for x in run.stdout.strip().split(",")]


class Power:
    """Sample board power and load in the background."""

    FIELDS = ("power.draw", "utilization.gpu", "utilization.memory", "clocks.gr", "temperature.gpu")

    def __enter__(self) -> Power:
        self.rows: list[list[float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            row = smi(",".join(self.FIELDS))
            if row is None:
                return
            try:
                self.rows.append([float(x) for x in row])
            except ValueError:
                pass
            self._stop.wait(0.5)

    def __exit__(self, *_) -> None:
        self._stop.set()
        self._thread.join()

    def means(self) -> dict[str, float]:
        return {f: statistics.fmean(c) for f, c in zip(self.FIELDS, zip(*self.rows))} if self.rows else {}


# Trainers

class Prompts:
    """Prompt caches of all training wordings, shared by the variants.

    The prompt is read without the adapter, so every variant has the same caches. A training computes each of them once.
    Without sharing, this start cost would hide the speed of a step in a short measurement.
    """

    def __init__(self, settings: train.Settings, encoder: train.Encoder, rows: dict):
        self.caches: dict[str, list] = {}
        self.stacked: dict[str, torch.Tensor] = {}
        with trainer_for(Options(), settings, encoder, rows, None, prompts=self) as trainer:
            for wording in [w for c in trainer.categories for w in rows[c]["prompts"]]:
                ids = torch.tensor([encoder.ids(f"{wording},")], device=encoder.device)
                self.caches[wording] = trainer.module.prompt_cache(ids)
                trainer.prompt(wording)


@contextmanager
def trainer_for(options: Options | None, settings: train.Settings, encoder: train.Encoder, rows: dict, start: dict | None,
                kind: type[train.Trainer] = train.Trainer, prompts: Prompts | None = None) -> Iterator[train.Trainer]:  # fmt: skip
    """A trainer in the common start state. The encoder is free of adapters again afterwards."""
    made = kind(settings, encoder, rows) if options is None else FastTrainer(settings, encoder, rows, options)
    if start:
        made.load(start)
    if prompts:
        made.caches = prompts.caches
        if isinstance(made, FastTrainer):
            made.prompts = prompts.stacked
    try:
        yield made
    finally:
        remove_adapters(encoder.model)
        # The caller still holds the trainer. Its memory must not count for the next variant.
        vars(made).clear()
        torch.compiler.reset()
        gc.collect()
        if encoder.device.type == "cuda":
            torch.cuda.empty_cache()


class Stages:
    """Time of the parts of a step. The device is synchronized at every border, so the sum is longer than a normal step."""

    def __init__(self, device: torch.device):
        self.cuda, self.seconds = device.type == "cuda", Counter()

    def _now(self) -> float:
        if self.cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    @contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        started = self._now()
        yield
        self.seconds[name] += self._now() - started


@contextmanager
def watched(trainer: train.Trainer, fixed: list[torch.Tensor] | None = None, stages: Stages | None = None) -> Iterator[list[dict]]:
    """Collect cost and assignment of every draw of one ``accumulate``. ``fixed`` replaces the assignments.

    The reference has no place to observe it, so its loss function and its ``slots`` are wrapped for this block only.
    """
    stage, seen = stages or (lambda _: nullcontext()), []
    if isinstance(trainer, FastTrainer):
        trainer.stage, trainer.fixed = stage, fixed
        try:
            yield seen
            seen += trainer.last
        finally:
            trainer.stage, trainer.fixed = (lambda _: nullcontext()), None
        return
    original, slots = train.assignment_loss, trainer.slots

    def loss(out, targets):
        with stage("forward"):
            cost = cosine_cost(out, targets)
        with stage("assignment"):
            chosen = assign(cost) if fixed is None else fixed[len(seen)].to(cost.device)
        # A copy of the cost would add a transfer to the timing.
        seen.append({} if stages else {"cost": cost.detach().cpu(), "chosen": chosen.cpu()})
        return cost.gather(1, chosen[:, None]).mean()

    def forward(*args):
        with stage("forward"):
            return slots(*args)

    train.assignment_loss, trainer.slots = loss, forward
    try:
        yield seen
    finally:
        train.assignment_loss = original
        del trainer.slots


# Correctness

BATCHES = (11, 12, 13)
# Limits of the gate, fixed before any GPU measurement. See the protocol for the reasons.
NOISE_FACTOR, ERROR_FACTOR, LEAST_COSINE = 3.0, 1.25, 0.99


def flat(trainer: train.Trainer) -> dict[str, torch.Tensor]:
    """Gradient of each parameter group as one float64 vector on the CPU."""
    return {k: torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).flatten().double().cpu() for p in v])
            for k, v in gradients.groups(trainer.module).items()}  # fmt: skip


def one_batch(trainer: train.Trainer, batch: int, fixed: list[torch.Tensor] | None = None) -> dict:
    trainer.module.zero_grad(set_to_none=True)
    with watched(trainer, fixed) as seen:
        loss = trainer.accumulate(torch.Generator().manual_seed(batch))
    result = {"loss": loss, "gradient": flat(trainer), "draws": seen}
    trainer.module.zero_grad(set_to_none=True)
    return result


def exact_batches(settings: train.Settings, encoder: train.Encoder, rows: dict, start: dict | None) -> dict[int, dict]:
    """The reference on a float32 copy of the encoder. Every bfloat16 form is judged by its distance to these values."""
    precise = copy.copy(encoder)
    precise.model, precise.fusion = copy.deepcopy(encoder.model).float(), copy.deepcopy(encoder.fusion).float()
    with trainer_for(None, settings, precise, rows, start) as trainer:
        return {b: one_batch(trainer, b) for b in BATCHES}


def distances(found: dict, other: dict) -> dict:
    """How far two results of one batch are apart."""
    out = {"loss": abs(found["loss"] - other["loss"])}
    pairs = list(zip(found["draws"], other["draws"], strict=True))
    out["cost"] = max(float((a["cost"] - b["cost"]).abs().max()) for a, b in pairs)
    same = [(a["chosen"] == b["chosen"]).float() for a, b in pairs]
    out["equal_assignments"] = float(torch.cat(same).mean())
    for k, g in other["gradient"].items():
        h, length = found["gradient"][k], float(g.norm())
        if length:
            out[f"gradient_{k}"] = float((h - g).norm()) / length
            out[f"cosine_{k}"] = float(h @ g) / max(length * float(h.norm()), 1e-30)
            out[f"length_{k}"] = float(h.norm()) / length
    return out


def worst(rows: list[dict]) -> dict:
    low = lambda k: k.startswith(("cosine", "equal"))  # noqa: E731
    return {k: (min if low(k) else max)(r[k] for r in rows if k in r) for k in rows[0]}


def compare(trainer: train.Trainer, exact: dict[int, dict]) -> dict:
    """Distance to the float32 reference, with free assignments and with those of the float32 reference."""
    free, fixed = [], []
    for b, truth in exact.items():
        free.append(distances(one_batch(trainer, b), truth))
        fixed.append(distances(one_batch(trainer, b, [d["chosen"] for d in truth["draws"]]), truth))
    return {"free": worst(free), "fixed": worst(fixed)}


def losses(trainer: train.Trainer, steps: int, seed: int = 21) -> list[float]:
    """Loss of real updates from the start state."""
    optimizer, choose, found = trainer.optimizer(), torch.Generator().manual_seed(seed), []
    parameters = [p for p in trainer.module.parameters() if p.requires_grad]
    for _ in range(steps):
        found.append(trainer.accumulate(choose))
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return found


def gate(found: dict, reference: dict, noise: dict) -> list[str]:
    """Reasons to reject a variant. ``reference`` and ``noise`` are ``compare`` of the reference and of ``Reordered``."""
    failures = []
    for k, value in found["fixed"].items():
        usual = max(reference["fixed"][k], noise["fixed"][k])
        if k.startswith("gradient") and value > ERROR_FACTOR * usual + 1e-6:
            failures.append(f"{k}: error {value:.3g} against float32, the reference has {usual:.3g}")
        if k.startswith("cosine") and value < min(LEAST_COSINE, reference["fixed"][k], noise["fixed"][k]):
            failures.append(f"{k}: {value:.4f}")
        if k in ("loss", "cost") and value > NOISE_FACTOR * usual + 1e-6:
            failures.append(f"{k}: error {value:.3g} against float32, the reference has {usual:.3g}")
    least = min(reference["free"]["equal_assignments"], noise["free"]["equal_assignments"])
    if found["free"]["equal_assignments"] < least - 0.05:
        failures.append(f"equal assignments {found['free']['equal_assignments']:.1%}, the reference has {least:.1%}")
    return failures


# Time

def measure(trainer: train.Trainer, steps: int, warmup: int) -> dict:
    """Seconds of whole optimizer steps, as ``fit`` runs them, without a profiler."""
    device = trainer.encoder.device
    clock = gradients.Clock(device)
    losses(trainer, warmup)
    first = clock.read()["seconds"]
    clock = gradients.Clock(device)
    with Power() as power:
        # The same batches for every variant.
        losses(trainer, steps, seed=22)
        part = clock.read()
    s, seconds = trainer.settings, part.pop("seconds") / steps
    row = {"seconds_per_step": seconds, "categories_per_second": s.categories / seconds, "steps": steps, "warmup_seconds": first, **part}
    row["board"] = power.means()
    if "power.draw" in row["board"]:
        row["joules_per_step"] = row["board"]["power.draw"] * seconds
    stages, begun = Stages(device), time.perf_counter()
    for b in BATCHES:
        with watched(trainer, stages=stages):
            trainer.accumulate(torch.Generator().manual_seed(b))
        trainer.module.zero_grad(set_to_none=True)
    whole = (stages._now() - begun) / len(BATCHES)
    row["stages"] = {k: v / len(BATCHES) for k, v in stages.seconds.items()}
    # The backward pass of the reference has no border of its own.
    row["stages"]["backward"] = whole - row["stages"]["forward"] - row["stages"]["assignment"]
    return row


def read_trace(events: list[dict]) -> dict:
    """Kernels, idle gaps, copies and waits from a Chrome trace of ``torch.profiler``. Times are in seconds."""
    parts = {k: [e for e in events if e.get("cat") == k and "dur" in e] for k in ("kernel", "gpu_memcpy", "cuda_runtime", "cpu_op")}
    spans = sorted((e["ts"], e["ts"] + e["dur"]) for e in parts["kernel"] + parts["gpu_memcpy"])
    busy, end = 0.0, float("-inf")
    for a, b in spans:
        busy += max(b - max(a, end), 0)
        end = max(end, b)
    window = end - spans[0][0] if spans else 0.0
    waits = [e for e in parts["cuda_runtime"] if "Synchronize" in e["name"]]
    copies: Counter = Counter()
    for e in parts["gpu_memcpy"]:
        copies[e["name"]] += int(e.get("args", {}).get("bytes", 0))
    names: Counter = Counter()
    for e in parts["kernel"]:
        names[e["name"][:90]] += e["dur"] / 1e6
    attention = Counter(e["name"] for e in parts["cpu_op"] if "attention" in e["name"])
    return {
        "kernels": len(parts["kernel"]), "kernel_seconds": sum(e["dur"] for e in parts["kernel"]) / 1e6,
        "median_kernel_seconds": statistics.median(e["dur"] for e in parts["kernel"]) / 1e6 if parts["kernel"] else None,
        "window_seconds": window / 1e6, "busy_seconds": busy / 1e6, "idle_share": 1 - busy / window if window else None,
        "waits": len(waits), "wait_seconds": sum(e["dur"] for e in waits) / 1e6, "copied_bytes": dict(copies),
        "attention": dict(attention.most_common(12)), "longest": dict(names.most_common(12)),
    }  # fmt: skip


def profile(trainer: train.Trainer, folder: Path, name: str) -> dict:
    """One profiled optimizer step. The profiler slows it down, so its duration is no benchmark."""
    kinds = [torch.profiler.ProfilerActivity.CPU]
    if trainer.encoder.device.type == "cuda":
        kinds.append(torch.profiler.ProfilerActivity.CUDA)
    losses(trainer, 1)
    with torch.profiler.profile(activities=kinds) as run:
        losses(trainer, 1)
        if len(kinds) > 1:
            torch.cuda.synchronize()
    file = folder / f"{name}.trace.json.gz"
    run.export_chrome_trace(str(file))
    with gzip.open(file, "rt") as handle:
        return read_trace(json.load(handle)["traceEvents"])


def campaign(settings: train.Settings, encoder: train.Encoder, rows: dict, start: dict | None, out: Path, names: list[str],
             steps: int, warmup: int, trajectory: int, limit_minutes: float, log: Callable[[str], None] = print) -> dict:  # fmt: skip
    """Check and time every variant. The file is written after each one, so that a stop loses at most one variant."""
    file, began = out / "campaign.json", time.monotonic()
    result = json.loads(file.read_text()) if file.exists() else {"variants": {}}
    frozen = lambda: gradients.digest(encoder.model) + gradients.digest(encoder.fusion)  # noqa: E731
    result.setdefault("frozen_before", frozen())

    log("float32 values")
    exact = exact_batches(settings, encoder, rows, start)
    if encoder.device.type == "cuda":
        torch.cuda.empty_cache()
    begun = time.monotonic()
    prompts = Prompts(settings, encoder, rows)
    result["prompt_seconds"] = time.monotonic() - begun
    with trainer_for(None, settings, encoder, rows, start, Reordered, prompts) as trainer:
        result["noise"] = {**compare(trainer, exact), "losses": losses(trainer, trajectory)}
    for name in names:
        done = result["variants"].get(name, {})
        if "seconds_per_step" in done or "error" in done:
            continue
        if name != "reference" and time.monotonic() - began > 60 * limit_minutes:
            log(f"stop: {limit_minutes:.0f} min are over, open: {name} and later")
            break
        log(name)
        row: dict = {"options": VARIANTS[name] and asdict(VARIANTS[name]), "changes_precision": name in PRECISION_CHANGES}
        try:
            with trainer_for(VARIANTS[name], settings, encoder, rows, start, prompts=prompts) as trainer:
                begun = time.monotonic()
                one_batch(trainer, BATCHES[0])
                row["first_batch_seconds"] = time.monotonic() - begun  # includes compilation
                row["compare"] = compare(trainer, exact)
                row["losses"] = losses(trainer, trajectory)
                basis = row if name == "reference" else result["variants"]["reference"]
                row["failures"] = gate(row["compare"], basis["compare"], result["noise"])
                # All variants are timed from the same weights.
                trainer.load(start or trainer.initial)
                row.update(measure(trainer, steps, warmup))
                if name in ("reference", "together-8", "compiled-8"):
                    row["trace"] = profile(trainer, out, name)
        except (RuntimeError, ValueError, FloatingPointError) as error:
            # For example an attention backend that does not accept these inputs. The other variants still run.
            if name == "reference":
                raise
            row["error"] = f"{type(error).__name__}: {str(error)[:500]}"
        result["variants"][name] = row
        file.write_text(json.dumps(result, indent=1))
        log(f"{name}: {row.get('error') or '%.3f s per step' % row['seconds_per_step']}, {row.get('failures') or 'gate passed'}")
    result["frozen_after"] = frozen()
    result["frozen_unchanged"] = result["frozen_before"] == result["frozen_after"]
    file.write_text(json.dumps(result, indent=1))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("environment", "campaign"))
    parser.add_argument("--out", type=Path, required=True, help="a new folder for the results")
    parser.add_argument("--plan", type=Path, default=Path("experiments/semantic-slots.json"))
    parser.add_argument("--arm", default="encoder-adapter")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--text-encoder", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--states", type=Path, help="states.pt of the experiment, only read")
    parser.add_argument("--start", type=Path, help="a trained module, only read; without it the adapter starts at zero")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--trajectory", type=int, default=20, help="updates whose losses are compared")
    parser.add_argument("--limit-minutes", type=float, default=30, help="start no further variant after this time")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "environment.json").write_text(json.dumps({"commit": generate.code_state(contract.ROOT)[0], **environment()}, indent=1))
    if args.command == "environment":
        return 0
    if None in (args.weights, args.text_encoder, args.tokenizer, args.states):
        parser.error("campaign needs --weights, --text-encoder, --tokenizer and --states")
    if args.variants[0] != "reference":
        parser.error("the first variant must be the reference")

    def log(text: str) -> None:
        print(text, flush=True)
        (args.out / "progress.txt").write_text(f"{text}\n")

    settings = train.Settings(**json.loads(args.plan.read_text("utf-8"))["arms"][args.arm])
    text = krea2.TextEncoder.load(args.text_encoder, args.tokenizer, args.device)
    encoder = train.Encoder(text, train.load_fusion(args.weights, args.device))
    rows = torch.load(args.states, weights_only=True)
    start = torch.load(args.start, weights_only=True) if args.start else None
    result = campaign(settings, encoder, rows, start, args.out, args.variants, args.steps, args.warmup, args.trajectory, args.limit_minutes, log)
    log("done" if result["frozen_unchanged"] else "stop: the frozen weights changed")
    return 0 if result["frozen_unchanged"] else 1


if __name__ == "__main__":
    sys.exit(main())
