"""Check the ComfyUI semantic expansion node on the real encoder and Krea 2 Turbo.

    python run.py text     --comfy DIR --node DIR --encoder FILE --out DIR --limit SECONDS
    python run.py restart  ... (same options, a new process that must repeat the stored answers)
    python run.py images   ... --turbo FILE --vae FILE
    python run.py large    ... --turbo FILE --vae FILE    (ordinary prompts for the 2048x2048 images, two step counts)

Every result is appended to ``<out>/<part>.jsonl`` at once. The time limit covers the whole process and is measured
with the clock of the Windows host, because the clock of WSL can run slow. The run stops when that clock is missing.
"""
import argparse
import atexit
import importlib
import json
import os
import random
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
TICK = ("$ErrorActionPreference='Stop'; for($i=0;$i -lt 2400;$i++){[Console]::Out.WriteLine("
        "[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()); [Console]::Out.Flush(); Start-Sleep -Milliseconds 500}")

# Two markers with independent pools. No earlier test used these scenes.
SCENES = [
    "Late afternoon light on a stone terrace. In a clay pot grows [[a flowering shrub]], and on the low wall beside it "
    "sits [[a small bird]]. Exactly one blue watering can stands on the floor, and an old man in a straw hat sleeps in "
    "a chair in the background.",
    "A quiet bakery in the morning. On a white plate on the counter lies [[a pastry]], to the left of "
    "[[a kitchen appliance]]. Exactly two yellow cups stand in front, and a baker in a red apron reads a newspaper in "
    "the background.",
    "A foggy village square at dawn. In the middle stands [[a monument]], and [[a road vehicle]] is parked to its "
    "right. Exactly one green bench is in the foreground, and a woman with an orange umbrella walks past.",
]


class HostClock:
    """Seconds since the start on the Windows host. Ends the process at the limit or when the clock stops."""

    def __init__(self, limit: float, ledger: Path, part: str):
        self.limit, self.ledger, self.part = limit, ledger, part
        self.first = self.last = None
        self.seen = time.monotonic()
        self.images = 0
        pipes = {"stdout": subprocess.PIPE, "stdin": subprocess.DEVNULL, "text": True}
        ticker = ["-NoProfile", "-Command", TICK]
        try:
            self.proc = subprocess.Popen(["powershell.exe", *ticker], **pipes)
        except OSError:  # WSL without its registration for Windows programs: name the loader and the full path
            self.proc = subprocess.Popen(["/init", "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe", *ticker], **pipes)
        atexit.register(self.proc.kill)
        threading.Thread(target=self._read, daemon=True).start()
        start = time.monotonic()
        while self.first is None:
            if time.monotonic() - start > 20:
                sys.exit("no Windows host clock; nothing was loaded")
            time.sleep(0.05)
        threading.Thread(target=self._watch, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            if line.strip().isdigit():
                self.last, self.seen = int(line), time.monotonic()
                if self.first is None:
                    self.first = self.last

    def seconds(self) -> float:
        return (self.last - self.first) / 1000

    def close(self, state: str):
        with self.ledger.open("a") as f:
            f.write(json.dumps({"part": self.part, "state": state, "host_start_ms": self.first,
                                "host_seconds": self.seconds(), "images": self.images}) + "\n")

    def _watch(self):
        while True:
            time.sleep(0.5)
            late = self.seconds() > self.limit
            if late or time.monotonic() - self.seen > 15:
                self.close("stopped at the limit" if late else "stopped, host clock lost")
                self.proc.kill()
                os._exit(3)


def load_node(folder: str):
    pkg = types.ModuleType("slrd_node")
    pkg.__path__ = [folder]
    sys.modules["slrd_node"] = pkg
    return importlib.import_module("slrd_node.krea2_semantic_expand"), importlib.import_module("slrd_node.semantic_nodes")


def saved_prompts():
    """The 12 fresh prompts with their saved pools and the draw seed of each run."""
    for run in ("krea2-phrase-fresh", "krea2-phrase-isolation"):
        seed = json.loads((HERE.parents[1] / "experiments" / (run[6:] + ".json")).read_text())["draw_seed"]
        for key, p in json.loads((RESULTS / run / "choices.json").read_text())["prompts"].items():
            assert p["prompt"].count(p["phrase"]) == 1, (run, key)
            yield {"run": run, "key": key, "draw_seed": seed, "phrase": p["phrase"],
                   "text": p["prompt"].replace(p["phrase"], f"[[{p['phrase']}]]"),
                   "saved": [e["answer"] for e in p["pool"]]}


def random_seeds(i: int, n: int = 8) -> list[int]:
    return [random.Random(f"node-hardening-{i}-{k}").randrange(8, 1 << 50) for k in range(n)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("part", choices=("text", "restart", "images", "large"))
    for name in ("comfy", "node", "encoder", "out"):
        a.add_argument("--" + name, required=True)
    a.add_argument("--limit", type=float, required=True)
    a.add_argument("--turbo")
    a.add_argument("--vae")
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clock = HostClock(a.limit, out / "ledger.jsonl", a.part)
    sys.path.insert(0, a.comfy)
    sink = (out / f"{a.part}.jsonl").open("a")

    def save(kind, **row):
        sink.write(json.dumps({"kind": kind, "host_seconds": round(clock.seconds(), 2), **row}, ensure_ascii=False) + "\n")
        sink.flush()

    import torch
    import comfy.sd
    import comfy.model_management as mm

    exp, nodes = load_node(a.node)
    encoder = nodes.Krea2SemanticTextEncode()

    def timed(fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        return r, time.perf_counter() - t

    def encode(clip, text, seed=0, on=True, mode="fixed_8", reject=False):
        r, s = timed(lambda: encoder.encode(clip, text, "", True, True, "all", "none", "", semantic_expand=on,
                                            semantic_seed=seed, expand_pool_mode=mode, expand_reject_duplicates=reject))
        r = r["result"] if isinstance(r, dict) else r
        return r[0], json.loads(r[2]).get("semantic_expansion", {}), s

    def choose(clip, text, seed, mode, draw_seed=exp.DEFAULT_DRAW_SEED, reject=False):
        cfg = exp.ExpandConfig(enabled=True, semantic_seed=seed, pool_mode=mode, draw_seed=draw_seed, reject_duplicates=reject)
        (_, _, rep), s = timed(lambda: exp.resolve_and_tokenize(clip, text, cfg))
        return [{"slot": e.slot, "answer": e.answer, "raw": e.raw_answer, "hit": e.cache_hit, "seconds": round(e.seconds, 4),
                 "status": e.duplicate_status} for e in rep.entries], round(s, 4), list(rep.warnings)

    with torch.inference_mode():
        clip, s = timed(lambda: comfy.sd.load_clip([a.encoder], clip_type=comfy.sd.CLIPType.KREA2))
        encode(clip, "warm up", on=False)
        save("load", what="encoder", seconds=s, allocated=torch.cuda.memory_allocated(), torch=torch.__version__)
        prompts = list(saved_prompts())

        if a.part == "text":
            same = lambda x, y: len(x) == len(y) and all(
                torch.equal(p[0], q[0]) and p[1].keys() == q[1].keys() for p, q in zip(x, y))
            plain = prompts[0]["text"].replace("[[", "").replace("]]", "")
            native, s0 = timed(lambda: clip.encode_from_tokens_scheduled(clip.tokenize(plain)))
            off, _, s1 = encode(clip, plain, on=False)
            unmarked, _, s2 = encode(clip, plain)
            save("equal", off=same(native, off), unmarked=same(native, unmarked), seconds=[s0, s1, s2])
            for p in prompts:  # the saved pools of the image tests
                got, secs = [], []
                for seed in range(8):
                    e, s, w = choose(clip, p["text"], seed, "fixed_8", p["draw_seed"])
                    got.append(e[0]["answer"])
                    secs.append(s)
                save("pool", run=p["run"], key=p["key"], phrase=p["phrase"], answers=got, saved=p["saved"], seconds=secs)
            p = prompts[6]
            first, rep, s1 = encode(clip, p["text"], 3)
            again, rep2, s2 = encode(clip, p["text"], 3)
            save("warm", same=same(first, again), seconds=[s1, s2], hits=[rep["cache_hits"], rep2["cache_hits"]])

            # A mild patch: a separate pool, a hit on the second use, and an untouched base.
            from comfy.weight_adapter.lora import LoRAAdapter
            key = next(k for k in clip.patcher.model.state_dict() if k.endswith("layers.12.mlp.up_proj.weight"))
            weight = clip.patcher.model.state_dict()[key]
            g = torch.Generator().manual_seed(1)
            up, down = torch.randn(weight.shape[0], 4, generator=g), torch.randn(4, weight.shape[1], generator=g)
            scale = 0.05 * 60 / (up @ down).norm()
            lora = clip.clone()
            added = lora.add_patches({key: LoRAAdapter({"x"}, (up * scale, down, 4.0, None, None, None))}, 1.0)
            row = {}
            for name, c in (("base", clip), ("patched", lora), ("patched again", lora), ("patched clone", lora.clone()),
                            ("base again", clip)):
                e, s, w = choose(c, p["text"], 1, "fixed_8", p["draw_seed"])
                row[name] = {"answer": e[0]["answer"], "hit": e[0]["hit"], "seconds": s, "warnings": w}
            save("patch", key=key, added=len(added), **row)

            for i, p in enumerate(prompts):  # random seeds: one new answer against a new pool for each
                for mode in ("anchored", "independent_blocks"):
                    for seed in random_seeds(i):
                        e, s, w = choose(clip, p["text"], seed, mode, p["draw_seed"])
                        save("random", prompt=i, mode=mode, seed=seed, seconds=s, **{k: e[0][k] for k in ("slot", "answer", "status")})
            for i, text in enumerate(SCENES):
                for seed in (*range(8), 8, 9, 63):
                    e, s, w = choose(clip, text, seed, "fixed_8")
                    save("two markers", scene=i, seed=seed, entries=e, seconds=s, warnings=w)
            for i in (0, 6):
                p = prompts[i]
                e = [choose(clip, p["text"], seed, "fixed_8", p["draw_seed"], reject=True)[0][0] for seed in range(8)]
                save("reject", prompt=i, entries=e)

        if a.part == "restart":
            # A new process and another order: the answers must not depend on what ran before.
            before = [json.loads(x) for x in (out / "text.jsonl").read_text().splitlines()]
            pools = {(r["run"], r["key"]): r["answers"] for r in before if r["kind"] == "pool"}
            drawn = {(r["prompt"], r["mode"], r["seed"]): r["answer"] for r in before if r["kind"] == "random"}
            for i in (9, 2):
                p = prompts[i]
                for seed in random_seeds(i)[::-3]:
                    e, s, _ = choose(clip, p["text"], seed, "anchored", p["draw_seed"])
                    save("repeat", prompt=i, mode="anchored", seed=seed, answer=e[0]["answer"], seconds=s,
                         same=e[0]["answer"] == drawn[i, "anchored", seed])
                for seed in (7, 0, 4):
                    e, s, _ = choose(clip, p["text"], seed, "fixed_8", p["draw_seed"])
                    save("repeat", prompt=i, mode="fixed_8", seed=seed, answer=e[0]["answer"], seconds=s,
                         same=e[0]["answer"] == pools[p["run"], p["key"]][seed])

        if a.part in ("images", "large"):
            import numpy as np
            import comfy.sample
            import comfy.utils
            from PIL import Image

            pictures = out / "images"
            pictures.mkdir(exist_ok=True)
            conds = {}
            for i, text in enumerate(SCENES):
                plain = text.replace("[[", "").replace("]]", "")
                conds[i, None] = encode(clip, plain, on=False)[0], plain, []
                for seed in range(4):
                    c, rep, s = encode(clip, text, seed)
                    conds[i, seed] = c, text, [e["answer"] for e in rep["entries"]]
                    save("encoded", scene=i, seed=seed, answers=conds[i, seed][2], seconds=s)
            if a.part == "images":
                p = prompts[7]  # its pool repeats names
                for seed in range(8):
                    e, s, w = choose(clip, p["text"], seed, "fixed_8", p["draw_seed"], reject=True)
                    save("reject", prompt=7, seed=seed, entries=e, seconds=s, warnings=w)
                for mode in ("fixed_8", "anchored"):  # one phrase marked twice
                    for seed in random_seeds(7):
                        e, s, w = choose(clip, "On the calm sea are [[a cargo ship]] and [[a cargo ship]].", seed, mode)
                        save("same phrase", mode=mode, seed=seed, entries=e, seconds=s, warnings=w)
            (vae, turbo), s = timed(lambda: (
                comfy.sd.VAE(sd=comfy.utils.load_torch_file(a.vae)), comfy.sd.load_diffusion_model(a.turbo)))
            save("load", what="transformer and VAE", seconds=s)

            def write(name, latent, **row):
                pixels = vae.decode(latent)
                pixels = pixels.reshape(-1, *pixels.shape[-3:])[0]
                Image.fromarray((pixels.float().cpu().numpy() * 255).clip(0, 255).round().astype(np.uint8)).save(pictures / name)
                clock.images += 1
                save("image", file=name, size=list(pixels.shape[:2]), grad=bool(latent.requires_grad or pixels.requires_grad),
                     allocated=torch.cuda.memory_allocated(), peak=torch.cuda.max_memory_allocated(), **row)

            def negative(c):
                return [[torch.zeros_like(c[0][0]), {k: v for k, v in c[0][1].items() if k != "pooled_output"}]]

            for d in range(4 if a.part == "images" else 0):  # complete blocks: both arms of every scene share the diffusion seed
                for i in range(len(SCENES)):
                    for seed in (None, d):
                        c, text, answers = conds[i, seed]
                        latent = torch.zeros(1, 16, 128, 128)
                        latent = comfy.sample.fix_empty_latent_channels(turbo, latent)
                        noise = comfy.sample.prepare_noise(latent, 2200 + d)
                        x, s = timed(lambda: comfy.sample.sample(turbo, noise, 8, 1.0, "euler", "simple", c, negative(c),
                                                                 latent, seed=2200 + d, disable_pbar=True))
                        write(f"s{i}-d{d}-{'plain' if seed is None else 'expanded'}.png", x, scene=i, diffusion_seed=2200 + d,
                              semantic_seed=seed, answers=answers, prompt=text, seconds=s)
            # One conditioning through the planner and the high-resolution pass.
            slrd = importlib.import_module("slrd_node.nodes").Krea2TurboFlowAlignedRegenerate()
            jobs = [(0, 1, 8, 0.6), (2, 1, 8, 0.6)]
            if a.part == "large":
                jobs = [(0, None, 8, 0.6), (2, None, 8, 0.6), (0, None, 12, 0.65), (0, 1, 12, 0.65)]
            for i, seed, steps, lock in jobs:
                c, text, answers = conds[i, seed]
                latent = {"samples": torch.zeros(1, 16, 256, 256)}
                r, s = timed(lambda: slrd.sample(turbo, c, negative(c), latent, 2201, 1.0, 0.0, 0.0, steps=steps,
                                                 composition_lock_sigma=lock))
                arm = "plain" if seed is None else "expanded"
                write(f"s{i}-d1-{arm}-2048{'' if steps == 8 else f'-{steps}steps'}.png", r[0]["samples"], scene=i,
                      diffusion_seed=2201, semantic_seed=seed, steps=steps, answers=answers, prompt=text, seconds=s)
    save("done")
    clock.close("complete")
    print("complete", clock.seconds(), "s on the host clock,", clock.images, "images")


if __name__ == "__main__":
    main()
