"""Cycle-4 Stage 3 (Priority 4 — 16 Turbo 2496x1664 images, hard host limit 380 s):
Tests transfer of restart_noise='independent' (4+4, lock=0.60) to non-square 3:2 (2496x1664)
with user-like settings (steps=12, max_stage_upscale=3.0, planner_megapixels=1.3 -> 2 stages
1408x928 -> 1872x1248 -> 2496x1664, vs 1.42 MP -> 1456x976 -> 2496x1664 1 stage).

Two genuinely distinct ghosting-sensitive scenes (NOT s0 terrace or sG brick portrait):
  sB: steel suspension bridge cables + lattice + sign text ("HARBOR") + water
  sP: duo portrait with thin metal eyeglasses + windblown hair + vertical window mullions
"""
from __future__ import annotations

import os
import atexit
import importlib
import json
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

COMFY_ROOT = Path(os.path.expanduser("~/ComfyUI"))
NODE_ROOT = Path(os.path.expanduser("~/semantic-expansion-runs/slrd-stack-test"))
OUT_DIR = Path(os.path.expanduser("~/semantic-expansion-runs/cycle4-eval/stage3_nonsq"))

ENCODER_PATH = os.path.expanduser("~/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")
TURBO_PATH = os.path.expanduser("~/ComfyUI/models/unet/krea2_turbo_bf16.safetensors")
VAE_PATH = os.path.expanduser("~/ComfyUI/models/vae/qwen_image_vae.safetensors")

HOST_LIMIT_S = 380.0
MAX_IMAGES = 16
TICK = (
    "$ErrorActionPreference='Stop'; "
    "for($i=0;$i -lt 1000;$i++){"
    "[Console]::Out.WriteLine([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()); "
    "[Console]::Out.Flush(); Start-Sleep -Milliseconds 500}"
)

SCENES = {
    "sB": (
        "Wide daylight photograph of a steel suspension bridge over a calm river estuary. "
        "Crisp taut diagonal suspension cables, dark riveted lattice towers, a sharp blue-and-white "
        "ferry terminal sign reading HARBOR, rippling reflections on the water, distant hills under "
        "clear sky. Natural photography, high detail."
    ),
    "sP": (
        "Editorial natural-light portrait of two people in dark coats standing on a sunlit wooden "
        "pier beside a glass pavilion: a young man wearing thin metal-rimmed eyeglasses on the left "
        "and a woman with fine windblown hair on the right. Crisp vertical window mullions behind them, "
        "calm sea horizon, realistic skin texture, natural photography."
    ),
}


class HostClock:
    def __init__(self, limit_s: float, ledger: Path):
        self.limit_s = limit_s
        self.ledger = ledger
        self.first = self.last = None
        self.images = 0
        self.proc = subprocess.Popen(
            ["/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe", "-NoProfile", "-Command", TICK],
            stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True,
        )
        atexit.register(lambda: self.proc.kill())
        threading.Thread(target=self._read, daemon=True).start()
        t0 = time.monotonic()
        while self.first is None:
            if time.monotonic() - t0 > 20:
                raise SystemExit("no host clock")
            time.sleep(0.05)

    def _read(self):
        for line in self.proc.stdout:
            s = line.strip()
            if s.isdigit():
                self.last = int(s)
                if self.first is None:
                    self.first = self.last

    def elapsed(self) -> float:
        return 0.0 if self.first is None or self.last is None else (self.last - self.first) / 1000.0

    def check(self, need_s: float = 25.0) -> bool:
        return (self.limit_s - self.elapsed()) > need_s

    def log(self, kind: str, **row):
        with self.ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "host_s": round(self.elapsed(), 3), "images": self.images, **row}) + "\n")


def vram_info() -> dict:
    return {
        "alloc_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
        "res_mb": round(torch.cuda.memory_reserved() / 1e6, 1),
        "peak_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
    }


def decode_to_pil(vae, lat):
    pix = vae.decode(lat)
    has_grad = bool(lat.requires_grad or pix.requires_grad)
    pix = pix.reshape(-1, *pix.shape[-3:])[0]
    return Image.fromarray((pix.float().cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)), has_grad


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger = OUT_DIR / "ledger.jsonl"
    if ledger.exists():
        raise SystemExit("stage3 ledger exists")
    clock = HostClock(HOST_LIMIT_S, ledger)

    sys.path.insert(0, str(COMFY_ROOT))
    pkg = types.ModuleType("slrd_node")
    pkg.__path__ = [str(NODE_ROOT)]
    sys.modules["slrd_node"] = pkg
    slrd_nodes = importlib.import_module("slrd_node.nodes")
    import comfy.sd, comfy.utils

    # Load models OUTSIDE torch.inference_mode()
    t0 = time.perf_counter()
    clip = comfy.sd.load_clip([ENCODER_PATH], clip_type=comfy.sd.CLIPType.KREA2)
    clip.encode_from_tokens_scheduled(clip.tokenize("warm up"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))
    turbo = comfy.sd.load_diffusion_model(TURBO_PATH)
    clock.log("loaded_models", seconds=round(time.perf_counter() - t0, 2), **vram_info())

    neg = lambda c: [[torch.zeros_like(c[0][0]), {k: v for k, v in c[0][1].items() if k != "pooled_output"}]]
    node = slrd_nodes.Krea2TurboFlowAlignedRegenerate()

    jobs = []
    for sk in ("sB", "sP"):
        for seed in (3301, 3302):
            jobs.append((f"{sk}_d{seed}_coup_44", sk, seed, 1.30, 0.60, "coupled", 4))
            jobs.append((f"{sk}_d{seed}_indep_44", sk, seed, 1.30, 0.60, "independent", 4))
            jobs.append((f"{sk}_d{seed}_066_33", sk, seed, 1.30, 0.66, "coupled", 3))
            jobs.append((f"{sk}_d{seed}_142mp_1stg", sk, seed, 1.42, 0.60, "coupled", None))

    saved_planners = set()
    rows = []
    with torch.inference_mode():
        conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(v)) for k, v in SCENES.items()}
        for jid, sk, seed, pmp, lock_s, rn, st_steps in jobs:
            if not clock.check(28.0) or clock.images >= MAX_IMAGES:
                clock.log("stopped_early", job=jid)
                break
            kw = {
                "steps": 12,
                "composition_lock_sigma": lock_s,
                "max_stage_upscale": 3.0,
                "restart_noise": rn,
            }
            if st_steps is not None:
                kw["first_stage_steps"] = st_steps
                kw["restart_stage_steps"] = st_steps
            t1 = time.perf_counter()
            res = node.sample(
                turbo, conds[sk], neg(conds[sk]),
                {"samples": torch.zeros(1, 16, 1664 // 8, 2496 // 8)},
                seed, pmp, 0.0, 0.0, **kw
            )
            dt = time.perf_counter() - t1
            final_img, has_grad = decode_to_pil(vae, res[0]["samples"])
            fp = OUT_DIR / f"{jid}.png"
            final_img.save(fp)
            clock.images += 1
            pkey = (sk, seed, pmp)
            plan_fp = None
            if pkey not in saved_planners:
                p_img, _ = decode_to_pil(vae, res[1]["samples"])
                plan_fp = str(OUT_DIR / f"planner_{sk}_d{seed}_{int(round(pmp*100))}.png")
                p_img.save(plan_fp)
                saved_planners.add(pkey)
            rec = {
                "id": jid, "file": str(fp), "planner_file": plan_fp, "scene": sk, "seed": seed,
                "planner_mp": pmp, "lock": lock_s, "restart_noise": rn, "stage_steps": st_steps,
                "seconds": round(dt, 3), "grad": has_grad, "host_s": round(clock.elapsed(), 2),
                **vram_info(),
            }
            rows.append(rec)
            print(f"[Stage 3] {clock.images:2d}/16 {jid} {dt:.2f}s (host={clock.elapsed():.1f}s)", flush=True)
    (OUT_DIR / "stage3_nonsq.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", "utf-8")
    clock.log("stage3_done", n_images=clock.images, **vram_info())
    print(f"DONE Stage 3: {clock.images} images in {clock.elapsed():.1f}s host")


if __name__ == "__main__":
    main()
