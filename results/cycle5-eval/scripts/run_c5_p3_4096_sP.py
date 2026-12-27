"""Cycle-5 Priority 3 follow-up (up to 4 Turbo 4096x4096 images, hard host cap 470 s):
Highest information value first:
  1) sB4k_d5501_C_sa2048_lock075: 2048^2->4096^2 1-stage with lock=0.75 (tests whether extra steps/higher release removes crystalline edge halos)
  2) sP4k_d5502_C_sa2048:         second scene (duo portrait + glasses + hair + mullions), 2048^2->4096^2 1-stage, lock=0.60
  3) sP4k_d5502_B_indep:          second scene, 1872^2->2768^2->4096^2 2-stage independent, lock=0.60
  4) sP4k_d5502_A_coup:           second scene, 1872^2->2768^2->4096^2 2-stage coupled, lock=0.60 (only if >115 s left)
"""
from __future__ import annotations

import os
import atexit
import importlib
import json
import logging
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
NODE_ROOT = Path(os.path.expanduser("~/semantic-expansion-runs/slrd-planner-worktree"))
OUT_DIR = Path(os.path.expanduser("~/semantic-expansion-runs/cycle5-eval/p3_4096_sP"))

ENCODER_PATH = os.path.expanduser("~/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")
TURBO_PATH = os.path.expanduser("~/ComfyUI/models/unet/krea2_turbo_bf16.safetensors")
VAE_PATH = os.path.expanduser("~/ComfyUI/models/vae/qwen_image_vae.safetensors")

HOST_LIMIT_S = 470.0
TICK = (
    "$ErrorActionPreference='Stop'; "
    "for($i=0;$i -lt 1300;$i++){"
    "[Console]::Out.WriteLine([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()); "
    "[Console]::Out.Flush(); Start-Sleep -Milliseconds 500}"
)

PROMPT_SB = (
    "Wide daylight photograph of a steel suspension bridge over a calm river estuary. "
    "Crisp taut diagonal suspension cables, dark riveted lattice towers, a sharp blue-and-white "
    "ferry terminal sign reading HARBOR, rippling reflections on the water, distant hills under "
    "clear sky. Natural photography, high detail."
)
PROMPT_SP = (
    "Editorial natural-light portrait of two people in dark wool coats standing on a sunlit wooden "
    "pier beside a glass pavilion: a young man wearing thin metal-rimmed eyeglasses on the left "
    "and a woman with fine windblown hair on the right. Crisp vertical window mullions and distant "
    "striped awning behind them, calm sea horizon, realistic skin pores, natural photography."
)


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
        for ln in self.proc.stdout:
            s = ln.strip()
            if s.isdigit():
                self.last = int(s)
                if self.first is None:
                    self.first = self.last

    def elapsed(self) -> float:
        return 0.0 if self.first is None or self.last is None else (self.last - self.first) / 1000.0

    def check(self, need_s: float = 115.0) -> bool:
        return (self.limit_s - self.elapsed()) > need_s

    def log(self, kind: str, **row):
        with self.ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "host_s": round(self.elapsed(), 3), "images": self.images, **row}) + "\n")


class _CaptureHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []
    def emit(self, record):
        msg = self.format(record)
        if any(k in msg for k in ("stage-aware", "resolution stages", "stage timing", "first stage:", "restart stage", "high-resolution pass")):
            self.lines.append(msg)


def decode_save(vae, lat, path: Path) -> bool:
    pix = vae.decode(lat)
    has_grad = bool(lat.requires_grad or pix.requires_grad)
    pix = pix.reshape(-1, *pix.shape[-3:])[0]
    arr = (pix.float().cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
    Image.fromarray(arr).save(path)
    return has_grad


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger = OUT_DIR / "ledger.jsonl"
    if ledger.exists():
        raise SystemExit("sP ledger exists")
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    cap = _CaptureHandler()
    logging.getLogger().addHandler(cap)
    clock = HostClock(HOST_LIMIT_S, ledger)

    sys.path.insert(0, str(COMFY_ROOT))
    pkg = types.ModuleType("slrd_node")
    pkg.__path__ = [str(NODE_ROOT)]
    sys.modules["slrd_node"] = pkg
    slrd_nodes = importlib.import_module("slrd_node.nodes")
    import comfy.sd, comfy.utils

    t0 = time.perf_counter()
    clip = comfy.sd.load_clip([ENCODER_PATH], clip_type=comfy.sd.CLIPType.KREA2)
    clip.encode_from_tokens_scheduled(clip.tokenize("warm up"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))
    turbo = comfy.sd.load_diffusion_model(TURBO_PATH)
    clock.log("loaded_models", seconds=round(time.perf_counter() - t0, 2))

    neg = lambda c: [[torch.zeros_like(c[0][0]), {k: v for k, v in c[0][1].items() if k != "pooled_output"}]]
    node = slrd_nodes.Krea2TurboFlowAlignedRegenerate()
    jobs = [
        ("sB4k_d5501_C_sa2048_lock075", "sB", 5501, 0.75, "min_area_drop_stage", "coupled", 130.0),
        ("sP4k_d5502_C_sa2048",         "sP", 5502, 0.60, "min_area_drop_stage", "coupled", 100.0),
        ("sP4k_d5502_B_indep",          "sP", 5502, 0.60, "off", "independent", 108.0),
        ("sP4k_d5502_A_coup",           "sP", 5502, 0.60, "off", "coupled", 112.0),
    ]
    rows = []
    with torch.inference_mode():
        conds = {
            "sB": clip.encode_from_tokens_scheduled(clip.tokenize(PROMPT_SB)),
            "sP": clip.encode_from_tokens_scheduled(clip.tokenize(PROMPT_SP)),
        }
        for jid, sk, seed, lock_s, sa_mode, rn, need_s in jobs:
            if not clock.check(need_s):
                clock.log("stopped_early", job=jid)
                break
            cap.lines.clear()
            torch.cuda.reset_peak_memory_stats()
            t1 = time.perf_counter()
            res = node.sample(
                turbo, conds[sk], neg(conds[sk]),
                {"samples": torch.zeros(1, 16, 512, 512)},
                seed, 3.5, 0.0, 0.0,
                steps=12, composition_lock_sigma=lock_s, max_stage_upscale=4.0,
                sampler_name="euler", scheduler="simple",
                restart_noise=rn, stage_profiling=True,
                stage_aware_planner=sa_mode, stage_aware_max_area_increase=0.20,
            )
            dt_samp = time.perf_counter() - t1
            peak_alloc = round(torch.cuda.max_memory_allocated() / 1e6, 1)
            peak_res = round(torch.cuda.max_memory_reserved() / 1e6, 1)
            t_dec = time.perf_counter()
            fp = OUT_DIR / f"{jid}.png"
            has_grad = decode_save(vae, res[0]["samples"], fp)
            dt_dec = time.perf_counter() - t_dec
            clock.images += 1
            rec = {
                "id": jid, "scene": sk, "seed": seed, "lock": lock_s, "file": str(fp),
                "stage_aware": sa_mode, "restart_noise": rn,
                "planner_shape": list(res[1]["samples"].shape),
                "sample_s": round(dt_samp, 2), "decode_s": round(dt_dec, 2),
                "host_s": round(clock.elapsed(), 2), "grad": has_grad,
                "peak_alloc_mb": peak_alloc, "peak_res_mb": peak_res,
                "logs": list(cap.lines),
            }
            rows.append(rec)
            print(f"[4K sP+] {jid}: samp={dt_samp:.1f}s dec={dt_dec:.1f}s plan={rec['planner_shape']} peak={peak_alloc:.0f}/{peak_res:.0f}MB host={clock.elapsed():.1f}s", flush=True)
    (OUT_DIR / "sP_plus.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", "utf-8")
    clock.log("sP_done", n_images=clock.images)
    print(f"DONE 4096 sP+: {clock.images} images in {clock.elapsed():.1f}s host")


if __name__ == "__main__":
    main()
