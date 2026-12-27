"""Cycle-4 Stage 2 (30 Turbo 1024x1024 images, hard host limit 360 s):
Unbiased paired evaluation of ALL 15 draws in seeds 0..7 where rej_cm0 differs from raw_anc
across Stage 1's 10 fresh prompts (8 open + 2 restrictive).

Saves full 1024x1024 PNGs under shuffled opaque IDs (img_00..img_29) in blind/ plus
6-panel 3x2 768px-tile blind contact sheets in blind_sheets/ so two isolated raters can
inspect every image blindly before opening blind_key.json.
"""
from __future__ import annotations

import os
import atexit
import importlib
import json
import random
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

COMFY_ROOT = Path(os.path.expanduser("~/ComfyUI"))
NODE_ROOT = Path(os.path.expanduser("~/semantic-expansion-runs/slrd-stack-test"))
S1_DIR = Path(os.path.expanduser("~/semantic-expansion-runs/cycle4-eval/stage1"))
OUT_DIR = Path(os.path.expanduser("~/semantic-expansion-runs/cycle4-eval/stage2"))
WIN_BLIND = Path(os.environ.get("SE_ARTIFACTS", "artifacts") + "/scratch/c4_s2_blind")

ENCODER_PATH = os.path.expanduser("~/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")
TURBO_PATH = os.path.expanduser("~/ComfyUI/models/unet/krea2_turbo_bf16.safetensors")
VAE_PATH = os.path.expanduser("~/ComfyUI/models/vae/qwen_image_vae.safetensors")

HOST_LIMIT_S = 360.0
MAX_IMAGES = 30
TICK = (
    "$ErrorActionPreference='Stop'; "
    "for($i=0;$i -lt 1000;$i++){"
    "[Console]::Out.WriteLine([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()); "
    "[Console]::Out.Flush(); Start-Sleep -Milliseconds 500}"
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_c4_stage1 import PROMPTS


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

    def check(self, need_s: float = 15.0) -> bool:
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


def pick_rej(rec: dict) -> dict:
    best = rec["fam_t2"][0]
    for a in rec["fam_t2"]:
        if a["cm_cached"] > best["cm_cached"]:
            best = a
        if a["cm_cached"] >= 0.0:
            return a
    return best


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blind_dir = OUT_DIR / "blind"
    blind_dir.mkdir(parents=True, exist_ok=True)
    ledger = OUT_DIR / "ledger.jsonl"
    if ledger.exists():
        raise SystemExit("stage2 ledger exists")
    clock = HostClock(HOST_LIMIT_S, ledger)

    # Load all 15 s<8 differing draws deterministically
    p_by_id = {p["id"]: p for p in PROMPTS}
    rows = [json.loads(l) for l in (S1_DIR / "stage1_raw.jsonl").read_text().splitlines() if l.strip()]
    jobs = []
    for r in rows:
        if r["seed"] >= 8:
            continue
        a0 = r["fam_t2"][0]
        ar = pick_rej(r)
        if a0["text"] != ar["text"]:
            p = p_by_id[r["pid"]]
            dseed = 4100 + r["pid"] * 100 + r["seed"]
            jobs.append({"pid": r["pid"], "kind": p["kind"], "phrase": p["phrase"], "prompt": p["prompt"], "seed": r["seed"], "diff_seed": dseed, "arm": "raw_anc", "cand": a0})
            jobs.append({"pid": r["pid"], "kind": p["kind"], "phrase": p["phrase"], "prompt": p["prompt"], "seed": r["seed"], "diff_seed": dseed, "arm": "rej_cm0", "cand": ar})
    assert len(jobs) == 30, f"expected 30 jobs, got {len(jobs)}"

    # Assign shuffled opaque blind IDs (deterministic RNG)
    rng = random.Random(202612264)
    order = list(range(len(jobs)))
    rng.shuffle(order)
    blind_ids = {idx: f"img_{pos:02d}" for pos, idx in enumerate(order)}

    sys.path.insert(0, str(COMFY_ROOT))
    pkg = types.ModuleType("slrd_node")
    pkg.__path__ = [str(NODE_ROOT)]
    sys.modules["slrd_node"] = pkg
    exp = importlib.import_module("slrd_node.krea2_semantic_expand")
    import comfy.sample, comfy.sd, comfy.utils

    # Load models OUTSIDE torch.inference_mode()
    t0 = time.perf_counter()
    clip = comfy.sd.load_clip([ENCODER_PATH], clip_type=comfy.sd.CLIPType.KREA2)
    clip.encode_from_tokens_scheduled(clip.tokenize("warm up"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))
    turbo = comfy.sd.load_diffusion_model(TURBO_PATH)
    clock.log("loaded_models", seconds=round(time.perf_counter() - t0, 2), **vram_info())

    neg = lambda c: [[torch.zeros_like(c[0][0]), {k: v for k, v in c[0][1].items() if k != "pooled_output"}]]
    key_rows = []
    img_by_bid = {}
    with torch.inference_mode():
        hf_tok = exp._qwen_wrapper(clip.tokenizer)
        prefix, suffix = exp.effective_template(clip.tokenizer)
        for idx, j in enumerate(jobs):
            if not clock.check(15.0) or clock.images >= MAX_IMAGES:
                clock.log("stopped_early", idx=idx)
                break
            bid = blind_ids[idx]
            marked_prompt = j["prompt"].replace(j["phrase"], f"[[{j['phrase']}]]", 1)
            assert marked_prompt != j["prompt"], f"phrase missing in p{j['pid']}"
            parsed = exp.parse_markers(marked_prompt)
            cand = j["cand"]
            if cand["text"] == exp.UNFINISHED or not cand["ids"]:
                chosen = [None]
            else:
                chosen = [(cand["text"], tuple(int(t) for t in cand["ids"]))]
            spliced_ids, expanded_text, _, _, _ = exp._splice_tokens_direct(
                hf_tok, prefix, suffix, parsed.clean_text, parsed.markers, chosen
            )
            tokens = {"qwen3vl_4b": [[(int(t), 1.0) for t in spliced_ids]]}
            cond = clip.encode_from_tokens_scheduled(tokens)
            latent = comfy.sample.fix_empty_latent_channels(turbo, torch.zeros(1, 16, 128, 128))
            noise = comfy.sample.prepare_noise(latent, j["diff_seed"])
            t1 = time.perf_counter()
            x = comfy.sample.sample(turbo, noise, 8, 1.0, "euler", "simple", cond, neg(cond), latent, seed=j["diff_seed"], disable_pbar=True)
            pix = vae.decode(x)
            has_grad = bool(x.requires_grad or pix.requires_grad)
            arr = (pix.reshape(-1, 1024, 1024, 3)[0].float().cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
            dt = time.perf_counter() - t1
            im = Image.fromarray(arr)
            fp = blind_dir / f"{bid}.png"
            im.save(fp)
            img_by_bid[bid] = im
            clock.images += 1
            rec = {
                "blind_id": bid,
                "pid": j["pid"],
                "kind": j["kind"],
                "phrase": j["phrase"],
                "prompt": j["prompt"],
                "seed": j["seed"],
                "diff_seed": j["diff_seed"],
                "arm": j["arm"],
                "answer": cand["text"],
                "cm_cached": cand["cm_cached"],
                "cm_uncached": cand["cm"],
                "attempt": cand["attempt"],
                "expanded_text": expanded_text,
                "n_ids": len(spliced_ids),
                "seconds": round(dt, 3),
                "grad": has_grad,
                "host_s": round(clock.elapsed(), 2),
                **vram_info(),
            }
            key_rows.append(rec)
            print(f"[Stage 2] {clock.images:2d}/30 {bid} p{j['pid']} s={j['seed']} {j['arm']} -> {cand['text']!r} ({dt:.2f}s, host={clock.elapsed():.1f}s)", flush=True)

    # Save key ONLY in WSL OUT_DIR (never in WIN_BLIND!)
    key_rows.sort(key=lambda r: r["blind_id"])
    (OUT_DIR / "blind_key.json").write_text(json.dumps(key_rows, indent=2), "utf-8")

    # Build blind prompt map + 5 crisp 3x2 blind sheets (768x768 tiles) in WIN_BLIND
    if WIN_BLIND.exists():
        import shutil
        shutil.rmtree(WIN_BLIND)
    WIN_BLIND.mkdir(parents=True, exist_ok=True)
    blind_meta = [{"blind_id": r["blind_id"], "pid": r["pid"], "kind": r["kind"], "phrase": r["phrase"], "prompt": r["prompt"]} for r in key_rows]
    # Pass 1 metadata (no arm, no answer)
    (WIN_BLIND / "blind_pass1.json").write_text(json.dumps(blind_meta, indent=2), "utf-8")
    # Pass 2 metadata (adds candidate text ONLY — still NO arm, NO seed, NO cm score!)
    pass2_meta = [{"blind_id": r["blind_id"], "pid": r["pid"], "phrase": r["phrase"], "prompt": r["prompt"], "answer": r["answer"]} for r in key_rows]
    (OUT_DIR / "blind_pass2.json").write_text(json.dumps(pass2_meta, indent=2), "utf-8")

    bids = sorted(img_by_bid)
    tile = 768
    pad = 28
    for si in range(0, len(bids), 6):
        chunk = bids[si:si + 6]
        sheet = Image.new("RGB", (3 * tile, 2 * (tile + pad)), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        for ci, bid in enumerate(chunk):
            rx, ry = (ci % 3) * tile, (ci // 3) * (tile + pad)
            meta = next(m for m in blind_meta if m["blind_id"] == bid)
            draw.text((rx + 8, ry + 6), f"{bid}  |  p{meta['pid']} ({meta['phrase'][:38]})", fill=(240, 240, 240))
            sheet.paste(img_by_bid[bid].resize((tile, tile), Image.Resampling.LANCZOS), (rx, ry + pad))
        sheet.save(WIN_BLIND / f"blind_sheet_{si // 6}.jpg", quality=92)
    clock.log("stage2_done", n_images=clock.images, **vram_info())
    print(f"DONE Stage 2: {clock.images} images in {clock.elapsed():.1f}s host")


if __name__ == "__main__":
    main()
