"""Generate the images of one run and write the shared run records. Interrupted runs can be resumed."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

from semantic_expansion import records

# sampler(texts, seeds) returns one image per item, or None for an item whose output was not finite.
Sampler = Callable[[Sequence[str], Sequence[int]], list["Image.Image | None"]]


CODE_PATHS = ("semantic_expansion", "pyproject.toml")


def code_state(root: Path) -> tuple[str, bool]:
    """Return the last commit that changed the code, and whether the code has uncommitted changes.

    Commits that only add results or documents do not change this state, so a run can be resumed after them.
    """
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()

    return git("log", "-1", "--format=%H", "--", *CODE_PATHS), bool(git("status", "--porcelain", "--", *CODE_PATHS))


def environment() -> dict:
    """Return the execution environment without user or host names."""
    info = {"python": platform.python_version(), "platform": platform.platform()}
    if shutil.which("nvidia-smi"):
        query = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
        info["gpus"] = subprocess.run(query, capture_output=True, text=True).stdout.strip().splitlines()
    return info


def _drop_partial_line(path: Path) -> None:
    """Remove an incomplete last line, which a killed process can leave."""
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


def requested_samples(manifest: dict, prompts: Sequence[dict]) -> list[tuple[dict, int]]:
    return [
        (prompt, seed)
        for prompt in prompts
        for seed in (manifest["seeds"] if prompt.get("seeds") is None else prompt["seeds"])
    ]


def _start_or_resume(run_dir: Path, manifest: dict, prompts: Sequence[dict]) -> set[tuple[str, int]]:
    """Write the run definition, or check that an existing one is equal. Return the finished samples."""
    manifest_file, prompt_file, image_file = (run_dir / n for n in ("manifest.json", "prompts.jsonl", "images.jsonl"))
    records.validate("run_manifest", manifest)
    if not manifest_file.exists():
        if prompt_file.exists() or image_file.exists():
            raise records.RecordError(f"{run_dir} has records but no manifest")
        run_dir.mkdir(parents=True, exist_ok=True)
        records.append("prompt", prompt_file, prompts)
        # The manifest is written last, so its presence means that the definition is complete.
        manifest_file.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8")
        return set()
    old = records.load("run_manifest", manifest_file)[0]
    changed = [k for k in {*old, *manifest} - {"created_at"} if old.get(k) != manifest.get(k)]
    if changed or records.load("prompt", prompt_file) != list(prompts):
        raise records.RecordError(f"{run_dir} holds a different run (changed: {sorted(changed) or ['prompts']})")
    if not image_file.exists():
        return set()
    _drop_partial_line(image_file)
    return {(i["prompt_id"], i["seed"]) for i in records.load("image", image_file)}


def write_progress(
    run_dir: Path, run_id: str, done: int, total: int, seconds: Sequence[float], state: str, batch_size: int
) -> None:
    """Rewrite ``progress.txt``. ``seconds`` holds the time per image of each batch in this process."""
    # The first batch includes GPU warm-up.
    timed = sorted(seconds[1:] or seconds)
    lines = [f"{run_id}: {state}", f"images: {done} of {total} ({100 * done // max(total, 1)}%), saved {batch_size} at a time"]
    if timed:
        speed = timed[len(timed) // 2]
        lines.append(f"speed: {speed:.2f} s per image")
        if state == "running":
            left = timedelta(seconds=round(speed * (total - done)))
            finish = (datetime.now() + left).strftime("%Y-%m-%d %H:%M")
            lines.append(f"time left: {left}, expected finish {finish} local time")
    lines.append(f"folder: {(run_dir / 'images').resolve()}")
    lines.append(f"updated: {datetime.now():%Y-%m-%d %H:%M:%S}")
    text = "\n".join(lines) + "\n"
    temporary = run_dir / "progress.txt.tmp"
    temporary.write_text(text, "utf-8")
    try:
        temporary.replace(run_dir / "progress.txt")
    except PermissionError:
        # Windows refuses the replacement while another program holds the file. The next update repeats it.
        pass
    print(" | ".join(lines), flush=True)


def run(run_dir: Path, manifest: dict, prompts: Sequence[dict], sampler: Sampler, batch_size: int) -> int:
    """Generate all samples that have no record yet. Return the number of new records.

    An exception stops the run and leaves no record, because an infrastructure error is not a model failure. Only
    non-finite model output is recorded as a failed sample.
    """
    done = _start_or_resume(run_dir, manifest, prompts)
    requested = requested_samples(manifest, prompts)
    todo = [(p, s) for p, s in requested if (p["prompt_id"], s) not in done]
    (run_dir / "images").mkdir(exist_ok=True)
    finished, seconds = len(requested) - len(todo), []

    def progress(state: str) -> None:
        write_progress(run_dir, manifest["run_id"], finished, len(requested), seconds, state, batch_size)

    progress("running, first batch in progress")
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        began = time.perf_counter()
        try:
            images = sampler([p["text"] for p, _ in batch], [s for _, s in batch])
        except BaseException as error:
            progress(f"stopped by {type(error).__name__}")
            raise
        elapsed = time.perf_counter() - began
        if len(images) != len(batch):
            raise RuntimeError(f"the sampler returned {len(images)} images for {len(batch)} samples")
        first = f"{batch[0][0]['prompt_id']}.s{batch[0][1]}"
        rows = []
        for index, ((prompt, seed), image) in enumerate(zip(batch, images)):
            image_id = f"{manifest['run_id']}.{prompt['prompt_id']}.s{seed}"
            row = {
                "schema_version": "1.0",
                "image_id": image_id,
                "run_id": manifest["run_id"],
                "prompt_id": prompt["prompt_id"],
                "seed": seed,
                "status": "failed" if image is None else "ok",
                "failure": "non-finite output" if image is None else None,
                "path": None,
                "sha256": None,
                "batch_id": f"batch.{first}",
                "batch_size": len(batch),
                "batch_index": index,
                "wall_time_s": round(elapsed, 4),
            }
            if image is not None:
                path = Path("images") / f"{prompt['prompt_id']}.s{seed}.png"
                image.save(run_dir / path)
                row["path"] = path.as_posix()
                row["sha256"] = hashlib.sha256((run_dir / path).read_bytes()).hexdigest()
            rows.append(row)
        records.append("image", run_dir / "images.jsonl", rows)
        finished += len(batch)
        seconds.append(elapsed / len(batch))
        progress("running")
    records.check_run(run_dir)
    progress("finished")
    return len(todo)


def collect(run_dir: Path, results: Path) -> dict:
    """Copy the records of a finished run, without images, and write a summary with counts and timing."""
    records.check_run(run_dir)
    manifest = records.load("run_manifest", run_dir / "manifest.json")[0]
    prompts = {p["prompt_id"]: p for p in records.load("prompt", run_dir / "prompts.jsonl")}
    images = records.load("image", run_dir / "images.jsonl")
    by_condition: dict[str, dict[str, int]] = {}
    for image in images:
        prompt = prompts[image["prompt_id"]]
        counts = by_condition.setdefault(f"{prompt['condition']}/{prompt['context_id']}", {"ok": 0, "failed": 0})
        counts[image["status"]] += 1
    batches = {i["batch_id"]: i["wall_time_s"] / i["batch_size"] for i in images}
    # The first batch includes GPU warm-up.
    times = sorted(list(batches.values())[1:] or batches.values())
    summary = {
        "run_id": manifest["run_id"],
        "images": len(images),
        "by_condition": by_condition,
        "median_seconds_per_image": round(times[len(times) // 2], 3),
        "total_generation_seconds": round(sum(i["wall_time_s"] / i["batch_size"] for i in images), 1),
    }
    target = results / manifest["experiment_id"] / manifest["run_id"]
    target.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "prompts.jsonl", "images.jsonl"):
        shutil.copyfile(run_dir / name, target / name)
    (target / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    return summary


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def contact_sheet(run_dir: Path, output: Path, columns: int = 8, thumb: int = 256) -> None:
    """Write one labelled sheet per prompt condition and hierarchy, with one prompt per row block."""
    from PIL import ImageDraw

    prompts = {p["prompt_id"]: p for p in records.load("prompt", run_dir / "prompts.jsonl")}
    groups: dict[str, dict[str, list[dict]]] = {}
    for image in records.load("image", run_dir / "images.jsonl"):
        prompt = prompts[image["prompt_id"]]
        sheet = f"{prompt['hierarchy_id']}.{prompt['condition']}.{prompt['context_id']}"
        groups.setdefault(sheet, {}).setdefault(prompt["text"], []).append(image)
    output.mkdir(parents=True, exist_ok=True)
    label = 22
    for name, by_text in groups.items():
        rows = sum(-(-len(images) // columns) for images in by_text.values())
        sheet = Image.new("RGB", (columns * thumb, rows * thumb + len(by_text) * label), "white")
        draw, y = ImageDraw.Draw(sheet), 0
        for text, images in by_text.items():
            draw.text((4, y + 5), text[:180], fill="black")
            y += label
            for i, image in enumerate(images):
                if image["path"]:
                    with Image.open(run_dir / image["path"]) as picture:
                        sheet.paste(picture.resize((thumb, thumb), Image.LANCZOS), (i % columns * thumb, y + i // columns * thumb))
            y += -(-len(images) // columns) * thumb
        sheet.save(output / f"{name}.jpg", quality=88)
