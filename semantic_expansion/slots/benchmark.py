"""Measure the slot training on real batches, and compare every faster form with the unmodified reference.

It reads the model files, the encoded states and optionally a trained module. It writes only to ``--out`` and trains no
module that anyone keeps. Commands:

* ``environment``: versions, precision flags and attention backends. No model is loaded.
* ``campaign``: all variants below in order, within ``--limit-minutes``. Finished variants are skipped on a second call.

For each variant the campaign checks correctness first (``gate``) and then the time. At the end it combines the changes
that passed and helped. Protocol: ``docs/experiments/slot-training-performance.md``.

Compilers store files between runs. Set ``TORCHINDUCTOR_CACHE_DIR``, ``TRITON_CACHE_DIR`` and ``TMPDIR`` to choose where.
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
import traceback
import warnings
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import torch

from semantic_expansion import contract, generate
from semantic_expansion.backends import krea2
from semantic_expansion.slots import gradients, train
from semantic_expansion.slots.fast import FastTrainer, Options, remove_adapters
from semantic_expansion.slots.objective import assign, cosine_cost

# None is the unmodified reference. Each later variant adds one change to an earlier one. The order puts the answers that
# matter most first, because the time limit cuts the end.
VARIANTS: dict[str, Options | None] = {
    "reference": None,
    "together-8": Options(together=8),
    "static-8": Options(together=8, static=True),
    "compiled-8": Options(together=8, static=True, compile="default"),
    "compiled-8-graphs": Options(together=8, static=True, compile="reduce-overhead"),
    # cuDNN builds a plan for each new shape, so attention backends are compared with one shape only.
    "static-8-cudnn": Options(together=8, static=True, attention="CUDNN_ATTENTION"),
    "static-8-efficient": Options(together=8, static=True, attention="EFFICIENT_ATTENTION"),
    "static-8-flash": Options(together=8, static=True, attention="FLASH_ATTENTION"),
    "static-8-math": Options(together=8, static=True, attention="MATH"),
    "together-8-fused-optimizer": Options(together=8, fused_optimizer=True),
    "together-8-python-solver": Options(together=8, solver="python"),
    "together-8-half-adapter": Options(together=8, adapter_dtype="bfloat16"),
    "together-8-recompute": Options(together=8, checkpoint=True),
    "together-4": Options(together=4),
    "together-2": Options(together=2),
    "together-1": Options(together=1),
    "compiled-8-whole": Options(together=8, static=True, compile="default", whole=True),
    "compiled-8-autotune": Options(together=8, static=True, compile="max-autotune"),
}
COMBINED = ("combined", "combined-half-adapter")
# Their rounding differs by design, so the report lists them apart.
PRECISION_CHANGES = {"together-8-half-adapter", "combined-half-adapter"}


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
        "compiler_folders_set": {k: k in os.environ for k in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TMPDIR")},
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

    def summary(self) -> dict:
        """Without the first second, in which the sensor still shows the time before."""
        rows = self.rows[2:]
        if not rows:
            return {}
        columns = dict(zip(self.FIELDS, zip(*rows)))
        return {"samples": len(rows), "power_peak": max(columns["power.draw"]), **{f: statistics.fmean(c) for f, c in columns.items()}}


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
        made.load(start["module"])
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


def optimizer_for(trainer: train.Trainer, start: dict | None) -> torch.optim.Optimizer:
    """The optimizer of the trainer, with the saved averages if the start has them."""
    made = trainer.optimizer()
    if start and start.get("optimizer"):
        # The saved groups also hold the kind of implementation, which must stay that of the variant.
        kinds = ("fused", "foreach")
        saved = [{**old, **{k: new[k] for k in kinds}} for old, new in zip(start["optimizer"]["param_groups"], made.param_groups, strict=True)]
        # Loading may share tensors with its argument, and a step changes them in place.
        made.load_state_dict({"state": copy.deepcopy(start["optimizer"]["state"]), "param_groups": saved})
    return made


def parameters(trainer: train.Trainer) -> torch.Tensor:
    return torch.cat([p.detach().flatten().double().cpu() for p in trainer.module.parameters() if p.requires_grad])


def take_step(trainer: train.Trainer, optimizer: torch.optim.Optimizer) -> None:
    """What ``Trainer.fit`` does after ``accumulate``."""
    float(torch.nn.utils.clip_grad_norm_([p for p in trainer.module.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def one_batch(trainer: train.Trainer, batch: int, start: dict | None = None, fixed: list[torch.Tensor] | None = None) -> dict:
    """Costs, assignments, loss, gradient and the update of one batch. The parameters are restored."""
    trainer.module.zero_grad(set_to_none=True)
    kept, optimizer = trainer.learned(), optimizer_for(trainer, start)
    with watched(trainer, fixed) as seen:
        loss = trainer.accumulate(torch.Generator().manual_seed(batch))
    result, before = {"loss": loss, "gradient": flat(trainer), "draws": seen}, parameters(trainer)
    take_step(trainer, optimizer)
    result["update"] = parameters(trainer) - before
    trainer.load(kept)
    return result


def exact_batches(settings: train.Settings, encoder: train.Encoder, rows: dict, start: dict | None) -> dict[int, dict]:
    """The reference on a float32 copy of the encoder. Every bfloat16 form is judged by its distance to these values."""
    precise = copy.copy(encoder)
    precise.model, precise.fusion = copy.deepcopy(encoder.model).float(), copy.deepcopy(encoder.fusion).float()
    with trainer_for(None, settings, precise, rows, start) as trainer:
        return {b: one_batch(trainer, b, start) for b in BATCHES}


def distances(found: dict, other: dict) -> dict:
    """How far two results of one batch are apart."""
    out = {"loss": abs(found["loss"] - other["loss"])}
    pairs = list(zip(found["draws"], other["draws"], strict=True))
    out["cost"] = max(float((a["cost"] - b["cost"]).abs().max()) for a, b in pairs)
    same = [(a["chosen"] == b["chosen"]).float() for a, b in pairs]
    out["equal_assignments"] = float(torch.cat(same).mean())
    # What the found assignment costs more than the best one, both read in the exact costs.
    read = lambda d, chosen: float(d["cost"].double().gather(1, chosen[:, None]).mean())  # noqa: E731
    out["assignment_regret"] = max(read(b, a["chosen"]) - read(b, b["chosen"]) for a, b in pairs)
    for k, g in {**other["gradient"], "update": other["update"]}.items():
        h, length = found["update"] if k == "update" else found["gradient"][k], float(g.norm())
        if length:
            out[f"gradient_{k}"] = float((h - g).norm()) / length
            out[f"cosine_{k}"] = float(h @ g) / max(length * float(h.norm()), 1e-30)
            out[f"length_{k}"] = float(h.norm()) / length
    return out


def worst(rows: list[dict]) -> dict:
    low = lambda k: k.startswith(("cosine", "equal"))  # noqa: E731
    return {k: (min if low(k) else max)(r[k] for r in rows if k in r) for k in rows[0]}


def compare(trainer: train.Trainer, exact: dict[int, dict], start: dict | None) -> dict:
    """Distance to the float32 reference, with free assignments and with those of the float32 reference."""
    free, fixed = [], []
    for b, truth in exact.items():
        free.append(distances(one_batch(trainer, b, start), truth))
        fixed.append(distances(one_batch(trainer, b, start, [d["chosen"] for d in truth["draws"]]), truth))
    return {"free": worst(free), "fixed": worst(fixed)}


def advance(trainer: train.Trainer, optimizer: torch.optim.Optimizer, steps: int, seed: int) -> list[float]:
    """Real updates on the batches of one seed."""
    choose, found = torch.Generator().manual_seed(seed), []
    for _ in range(steps):
        found.append(trainer.accumulate(choose))
        take_step(trainer, optimizer)
    return found


def trajectory(trainer: train.Trainer, start: dict | None, steps: int) -> tuple[list[float], torch.Tensor]:
    """Losses and total movement of the parameters over some updates from the start state."""
    before = parameters(trainer)
    return advance(trainer, optimizer_for(trainer, start), steps, seed=21), parameters(trainer) - before


def movement(found: torch.Tensor, usual: torch.Tensor) -> dict:
    return {"relative_distance": float((found - usual).norm() / usual.norm()),
            "cosine": float(found @ usual / (found.norm() * usual.norm()).clamp_min(1e-30))}  # fmt: skip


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

def measure(trainer: train.Trainer, start: dict | None, steps: int, warmup: int, window: float) -> dict:
    """Seconds of whole optimizer steps, as ``fit`` runs them, without a profiler."""
    device, optimizer = trainer.encoder.device, optimizer_for(trainer, start)
    advance(trainer, optimizer, warmup, seed=20)
    parts = []
    for _ in range(2):
        # The same batches for every variant. Two passes show the variation.
        clock = gradients.Clock(device)
        advance(trainer, optimizer, steps, seed=22)
        parts.append(clock.read())
    seconds = [p.pop("seconds") / steps for p in parts]
    row = {"seconds_per_step": statistics.fmean(seconds), "passes": seconds, "steps": steps, **parts[-1]}
    row["categories_per_second"] = trainer.settings.categories / row["seconds_per_step"]
    # The power sensor is slow, so it gets a window of fixed length.
    clock, done = gradients.Clock(device), 0
    with Power() as power:
        while time.monotonic() - clock.started < window:
            advance(trainer, optimizer, 1, seed=100 + done)
            done += 1
        spent = clock.read()["seconds"]
    row["board"] = {**power.summary(), "seconds": spent, "steps": done}
    if "power.draw" in row["board"]:
        row["joules_per_step"] = row["board"]["power.draw"] * spent / done
    row["stages"] = stage_seconds(trainer)
    return row


def stage_seconds(trainer: train.Trainer) -> dict[str, float]:
    """Forward, assignment and backward of one batch, with waits at every border."""
    stages = Stages(trainer.encoder.device)
    begun = stages._now()
    for b in BATCHES:
        with watched(trainer, stages=stages):
            trainer.accumulate(torch.Generator().manual_seed(b))
        trainer.module.zero_grad(set_to_none=True)
    whole = (stages._now() - begun) / len(BATCHES)
    row = {k: v / len(BATCHES) for k, v in stages.seconds.items()}
    # The backward pass of the reference has no border of its own.
    return {**row, "backward": whole - row["forward"] - row["assignment"]}


def scaling(options: Options | None, settings: train.Settings, encoder: train.Encoder, rows: dict, start: dict | None, prompts: Prompts) -> dict:
    """Time of forward and backward when the seeds, and so the size of every kernel, grow. The number of kernels stays equal.

    If the time hardly grows, starting kernels limits the speed. If it grows in proportion, the kernels themselves do.
    No profiler takes part, so its overhead cannot change the answer.
    """
    found = {}
    for seeds in (settings.seeds, 2 * settings.seeds, 4 * settings.seeds):
        with trainer_for(options, replace(settings, seeds=seeds), encoder, rows, start, prompts=prompts) as trainer:
            stage_seconds(trainer)
            found[str(seeds)] = stage_seconds(trainer)
    return found


def limits(device: torch.device) -> dict:
    """What this machine reaches without the model: cost of a tiny kernel, bfloat16 products and memory copies."""
    def timed(work: Callable[[], object], count: int) -> tuple[float, float]:
        work()
        torch.cuda.synchronize()
        begun = time.perf_counter()
        for _ in range(count):
            work()
        issued = time.perf_counter() - begun
        torch.cuda.synchronize()
        return issued / count, (time.perf_counter() - begun) / count

    if device.type != "cuda":
        return {}
    tiny, out = torch.ones(1, device=device), {}
    out["tiny_kernel"] = dict(zip(("cpu_seconds", "total_seconds"), timed(lambda: tiny.add_(1), 20000)))
    a = torch.randn(8192, 8192, device=device, dtype=torch.bfloat16)
    out["bfloat16_product_flops_per_second"] = 2 * 8192**3 / timed(lambda: a @ a, 30)[1]
    x, y = (torch.empty(2**30, dtype=torch.uint8, device=device) for _ in range(2))
    out["memory_bytes_per_second"] = 2 * 2**30 / timed(lambda: y.copy_(x), 30)[1]
    return out


def flops(trainer: train.Trainer) -> int:
    """Floating point operations of matrix products and attention in one batch, forward and backward."""
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as counter:
        trainer.accumulate(torch.Generator().manual_seed(BATCHES[0]))
    trainer.module.zero_grad(set_to_none=True)
    return counter.get_total_flops()


def preparation(trainer: train.Trainer, start: dict | None) -> dict:
    """Seconds of the first batches. They hold compilation, and the recording of CUDA Graphs."""
    from torch._dynamo.utils import counters

    counters.clear()
    device, optimizer, found = trainer.encoder.device, optimizer_for(trainer, start), []
    for _ in range(5):
        clock = gradients.Clock(device)
        # The same batch, so that only preparation differs.
        advance(trainer, optimizer, 1, seed=19)
        found.append(clock.read()["seconds"])
    return {"batches": found, "seconds": max(sum(found[:-1]) - (len(found) - 1) * found[-1], 0.0),
            "graphs": counters["stats"].get("unique_graphs", 0), "breaks": sum(counters["graph_break"].values())}  # fmt: skip


def union(spans: list[tuple[float, float]]) -> float:
    busy, end = 0.0, float("-inf")
    for a, b in sorted(spans):
        busy += max(b - max(a, end), 0)
        end = max(end, b)
    return busy


def read_trace(events: list[dict]) -> dict:
    """Operations, launches, kernels, idle gaps, copies and waits from a Chrome trace of ``torch.profiler``, in seconds.

    ``operations`` counts calls that PyTorch dispatches, nested ones included. ``launches`` counts calls to the driver that
    start a kernel. One recorded CUDA Graph starts many kernels with one call.
    """
    parts = {k: [e for e in events if e.get("cat") == k and "dur" in e] for k in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_runtime", "cuda_driver", "cpu_op")}
    span = lambda found: [(e["ts"], e["ts"] + e["dur"]) for e in found]  # noqa: E731
    total = lambda found: sum(e["dur"] for e in found) / 1e6  # noqa: E731
    calls = parts["cuda_runtime"] + parts["cuda_driver"]
    device, launches = span(parts["kernel"] + parts["gpu_memcpy"] + parts["gpu_memset"]), [e for e in calls if "LaunchKernel" in e["name"]]
    graphs, waits = [e for e in calls if "GraphLaunch" in e["name"]], [e for e in calls if "Synchronize" in e["name"]]
    busy, everything = union(device), span([e for k in parts for e in parts[k]])
    window = max(b for _, b in everything) - min(a for a, _ in everything) if everything else 0.0
    copies: Counter = Counter()
    for e in parts["gpu_memcpy"]:
        copies[e["name"]] += int(e.get("args", {}).get("bytes", 0))
    names, numbers = Counter(), Counter()
    for e in parts["kernel"]:
        names[e["name"][:120]] += e["dur"] / 1e6
        numbers[e["name"][:120]] += 1
    durations = sorted(e["dur"] for e in parts["kernel"])
    cpu = union(span(parts["cpu_op"]))
    waiting = union(span(waits))
    return {
        "window_seconds": window / 1e6,
        "operations": len(parts["cpu_op"]), "launches": len(launches), "launch_seconds": total(launches), "graph_launches": len(graphs),
        "kernels": len(parts["kernel"]), "kernel_seconds": total(parts["kernel"]),
        "median_kernel_seconds": statistics.median(durations) / 1e6 if durations else None,
        "kernels_below_10_us": sum(d < 10 for d in durations) / len(durations) if durations else None,
        "gpu_busy_seconds": busy / 1e6, "gpu_idle_share": 1 - busy / window if window else None,
        "cpu_operation_seconds": cpu / 1e6, "waits": len(waits), "wait_seconds": waiting / 1e6,
        "copied_bytes": dict(copies),
        "attention": dict(Counter(e["name"] for e in parts["cpu_op"] if "attention" in e["name"]).most_common(20)),
        "longest": [{"kernel": k, "seconds": v, "count": numbers[k]} for k, v in names.most_common(20)],
    }  # fmt: skip


def profile(trainer: train.Trainer, start: dict | None, folder: Path, name: str) -> dict:
    """One profiled optimizer step. The profiler slows the CPU down, so its duration is no benchmark."""
    kinds = [torch.profiler.ProfilerActivity.CPU]
    if trainer.encoder.device.type == "cuda":
        kinds.append(torch.profiler.ProfilerActivity.CUDA)
    optimizer = optimizer_for(trainer, start)
    advance(trainer, optimizer, 1, seed=19)
    with torch.profiler.profile(activities=kinds) as run:
        advance(trainer, optimizer, 1, seed=19)
        if len(kinds) > 1:
            torch.cuda.synchronize()
    file = folder / f"{name}.trace.json.gz"
    run.export_chrome_trace(str(file))
    with gzip.open(file, "rt") as handle:
        return read_trace(json.load(handle)["traceEvents"])


def describe_error(error: Exception, notes: list[str]) -> dict:
    """Keep the technical reason. PyTorch gives the reasons of a refused attention backend as warnings."""
    text = str(error)
    if isinstance(error, torch.OutOfMemoryError):
        kind = "out of memory"
    elif "No available kernel" in text:
        kind = "unsupported configuration"
    else:
        kind = "failure, cause open"
    frames = [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in traceback.extract_tb(error.__traceback__)[-6:]]
    return {"kind": kind, "type": type(error).__name__, "text": text[:1500], "warnings": notes[:12], "frames": frames}


def combine(variants: dict) -> Options:
    """Join the changes that passed the gate and saved at least 3% against their own basis. Precision stays unchanged."""
    def seconds(name: str) -> float:
        row = variants.get(name, {})
        return row["seconds_per_step"] if "seconds_per_step" in row and not row["failures"] else float("inf")

    def helps(name: str, basis: str) -> bool:
        return seconds(name) < 0.97 * seconds(basis)

    sizes = {n: seconds(f"together-{n}") for n in (1, 2, 4, 8)}
    best = Options(together=min(sizes, key=sizes.get))
    shapes = [n for n in VARIANTS if n.startswith(("static-8", "compiled-8"))]
    attention = min((n for n in shapes if n.startswith("static-8")), key=seconds)
    compiled = min((n for n in shapes if n.startswith("compiled-8")), key=seconds)
    # The fixed shape passes or fails for itself. A failure of the variable shape does not exclude it.
    if min(seconds(attention), seconds(compiled)) < min(sizes.values()):
        best = Options(together=8, static=True)
        if helps(attention, "static-8"):
            best = replace(best, attention=VARIANTS[attention].attention)
        if helps(compiled, "static-8"):
            best = replace(best, compile=VARIANTS[compiled].compile, whole=VARIANTS[compiled].whole)
    # A basis that failed has no valid time, so nothing can be shown to help against it.
    fused = seconds("together-8") < float("inf") and helps("together-8-fused-optimizer", "together-8")
    return replace(best, fused_optimizer=fused)


def campaign(settings: train.Settings, encoder: train.Encoder, rows: dict, start: dict | None, out: Path, names: list[str],
             steps: int = 15, warmup: int = 3, updates: int = 20, window: float = 12.0, limit_minutes: float = 30.0,
             log: Callable[[str], None] = print, began: float | None = None) -> dict:  # fmt: skip
    """Check and time every variant. The file is written after each one, so that a stop loses at most one variant.

    ``start`` holds ``module`` and optionally ``optimizer``, as ``train`` saves them.
    """
    file, began = out / "campaign.json", time.monotonic() if began is None else began
    result = json.loads(file.read_text()) if file.exists() else {"variants": {}}
    result["settings"] = {"settings": asdict(settings), "start_step": start and start.get("step"), "steps": steps, "warmup": warmup,
                          "updates": updates, "window": window, "batches": BATCHES}  # fmt: skip
    frozen = lambda: gradients.digest(encoder.model) + gradients.digest(encoder.fusion)  # noqa: E731
    result.setdefault("frozen_before", frozen())
    keep = lambda: file.write_text(json.dumps(result, indent=1))  # noqa: E731

    log("limits of the machine and float32 values")
    result["machine"] = limits(encoder.device)
    exact = exact_batches(settings, encoder, rows, start)
    if encoder.device.type == "cuda":
        torch.cuda.empty_cache()
    begun = time.monotonic()
    prompts = Prompts(settings, encoder, rows)
    result["prompt_seconds"] = time.monotonic() - begun
    usual_file = out / "reference-movement.pt"

    def run(name: str, options: Options | None) -> None:
        row: dict = {"options": options and asdict(options), "changes_precision": name in PRECISION_CHANGES, "started_minute": (time.monotonic() - began) / 60}
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always")
            try:
                with trainer_for(options, settings, encoder, rows, start, prompts=prompts) as trainer:
                    row["preparation"] = preparation(trainer, start)
                    trainer.load(start["module"] if start else trainer.initial)
                    row["compare"] = compare(trainer, exact, start)
                    row["losses"], moved = trajectory(trainer, start, updates)
                    if name == "reference":
                        torch.save(moved, usual_file)
                    row["movement"] = movement(moved, torch.load(usual_file, weights_only=True))
                    basis = row if name == "reference" else result["variants"]["reference"]
                    row["failures"] = gate(row["compare"], basis["compare"], result["noise"])
                    # All variants are timed from the same weights.
                    trainer.load(start["module"] if start else trainer.initial)
                    row.update(measure(trainer, start, steps, warmup, window))
                    row["trace"] = profile(trainer, start, out, name)
                    if not (options and options.compile):
                        row["flops"] = flops(trainer)
            except Exception as error:  # noqa: BLE001 - one failed variant must not end the campaign
                if name == "reference":
                    raise
                row["error"] = describe_error(error, [str(n.message)[:300] for n in notes])
        if "error" in row:
            # The frames of the error can still hold tensors.
            gc.collect()
            if encoder.device.type == "cuda":
                torch.cuda.empty_cache()
        result["variants"][name] = row
        keep()
        log(f"{name}: {row['error']['kind'] if 'error' in row else '%.3f s per step' % row['seconds_per_step']}, {row.get('failures') or 'gate passed' if 'error' not in row else row['error']['text'][:200]}")

    def over(name: str, minutes: float) -> bool:
        late = time.monotonic() - began > 60 * minutes
        if late:
            log(f"skipped after {minutes:.0f} min: {name}")
            result.setdefault("skipped", []).append(name)
        return late

    if "noise" not in result:
        log("reference with reversed seeds")
        with trainer_for(None, settings, encoder, rows, start, Reordered, prompts) as trainer:
            result["noise"] = compare(trainer, exact, start)
            result["noise"]["losses"], moved = trajectory(trainer, start, updates)
            torch.save(moved, out / "noise-movement.pt")
    for name in names:
        # Three minutes stay free for the combination.
        if name not in result["variants"] and (name == "reference" or not over(name, limit_minutes - 3)):
            log(name)
            run(name, VARIANTS[name])
            if name == "reference":
                noise = torch.load(out / "noise-movement.pt", weights_only=True)
                result["noise"]["movement"] = movement(noise, torch.load(usual_file, weights_only=True))
    best = combine(result["variants"])
    for name, options in zip(COMBINED, (best, replace(best, adapter_dtype="bfloat16"))):
        if name not in result["variants"] and not over(name, limit_minutes):
            log(name)
            run(name, options)
    result["scaling"] = {}
    for name, options in (("reference", None), ("static-8", VARIANTS["static-8"])):
        if not over(f"scaling of {name}", limit_minutes):
            log(f"scaling of {name}")
            try:
                result["scaling"][name] = scaling(options, settings, encoder, rows, start, prompts)
            except torch.OutOfMemoryError as error:
                result["scaling"][name] = {"error": str(error)[:300]}
    good = {k: v["seconds_per_step"] for k, v in result["variants"].items() if "seconds_per_step" in v and not v["failures"] and not v["changes_precision"]}
    result["fastest_validated"] = min(good, key=good.get) if good else None
    result["frozen_after"] = frozen()
    result["frozen_unchanged"] = result["frozen_before"] == result["frozen_after"]
    result["minutes"] = (time.monotonic() - began) / 60
    keep()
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
    parser.add_argument("--start", type=Path, help="a saved module or resume state, only read; without it the adapter starts at zero")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--steps", type=int, default=15, help="timed optimizer steps in each of two passes")
    parser.add_argument("--updates", type=int, default=20, help="updates whose losses and movement are compared")
    parser.add_argument("--limit-minutes", type=float, default=30, help="start no further variant after this time")
    parser.add_argument("--device", default="cuda")
    args, began = parser.parse_args(), time.monotonic()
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
    start = torch.load(args.start, map_location="cpu", weights_only=True) if args.start else None
    if start and "module" not in start:
        start = {"module": start}
    result = campaign(settings, encoder, rows, start, args.out, args.variants, args.steps, updates=args.updates,
                      limit_minutes=args.limit_minutes, log=log, began=began)
    log("done" if result["frozen_unchanged"] else "stop: the frozen weights changed")
    return 0 if result["frozen_unchanged"] else 1


if __name__ == "__main__":
    sys.exit(main())
