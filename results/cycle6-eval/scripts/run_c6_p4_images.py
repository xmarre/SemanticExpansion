"""Cycle-6 Batch 3 — Priority 4 (18 new Turbo 1024x1024 images, hard host cap 210 s):
Renders ONLY the 18 unchanged (A == C) draws on p3 (6), p5 (2), p7 (4), p8 (6) needed
to establish the EXACT difference in distinct valid visual kinds preserving all 4 conditions
across ALL 80 draws of p0..p9, s=0..7 (matching Cycle-5 run_c5_p1_images.py bit-for-bit).
Also builds a blind shuffled archive (u_00..u_17) with key kept strictly in WSL OUT_DIR.
"""
from __future__ import annotations

import os
import atexit
import importlib
import json
import random
import shutil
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
C5_P1 = Path(os.path.expanduser("~/semantic-expansion-runs/cycle5-eval/p1_encoder/p1_comparison.jsonl"))
OUT_DIR = Path(os.path.expanduser("~/semantic-expansion-runs/cycle6-eval/p4_unchanged"))
WIN_BLIND = Path(os.environ.get("SE_ARTIFACTS", "artifacts") + "/scratch/c6_p4_blind")

ENCODER_PATH = os.path.expanduser("~/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")
TURBO_PATH = os.path.expanduser("~/ComfyUI/models/unet/krea2_turbo_bf16.safetensors")
VAE_PATH = os.path.expanduser("~/ComfyUI/models/vae/qwen_image_vae.safetensors")

NEED_PIDS = {3, 5, 7, 8}
HOST_LIMIT_S = 210.0
MAX_IMAGES = 18
TICK_FILE = Path(os.environ.get("SE_ARTIFACTS", "artifacts") + "/scratch/host_tick.txt")


class HostClock:
    def __init__(self, limit_s: float, ledger: Path):
        self.limit_s = limit_s
        self.ledger = ledger
        self.first = self.last = None
        self.images = 0
        threading.Thread(target=self._read, daemon=True).start()
        t0 = time.monotonic()
        while self.first is None:
            if time.monotonic() - t0 > 20:
                raise SystemExit("no host clock tick file")
            time.sleep(0.05)

    def _read(self):
        while True:
            try:
                s = TICK_FILE.read_text("utf-8").strip()
                if s.isdigit():
                    v = int(s)
                    self.last = v
                    if self.first is None:
                        self.first = v
            except Exception:
                pass
            time.sleep(0.25)

    def elapsed(self) -> float:
        return 0.0 if self.first is None or self.last is None else (self.last - self.first) / 1000.0

    def check(self, need_s: float = 15.0) -> bool:
        return (self.limit_s - self.elapsed()) > need_s

    def log(self, kind: str, **row):
        with self.ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "host_s": round(self.elapsed(), 3), "images": self.images, **row}) + "\n")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blind_dir = OUT_DIR / "blind"
    blind_dir.mkdir(parents=True, exist_ok=True)
    ledger = OUT_DIR / "ledger.jsonl"
    if ledger.exists():
        raise SystemExit("c6 p4_unchanged ledger exists")
    clock = HostClock(HOST_LIMIT_S, ledger)

    rows = [json.loads(l) for l in C5_P1.read_text("utf-8").splitlines() if l.strip()]
    entries = []
    for rec in rows:
        pid = rec["pid"]
        if pid not in NEED_PIDS:
            continue
        phrase = rec["markers"][0]
        prompt = rec["prompt"]
        for s in range(8):
            ea = rec["arm_a"][s]["entries"][0]
            ec = rec["arm_c"][s]["entries"][0]
            if ea["ids"] == ec["ids"]:
                assert ea["answer"] == ec["answer"]
                entries.append({
                    "pid": pid, "kind": rec["kind"], "phrase": phrase, "prompt": prompt,
                    "seed": s, "diff_seed": 4100 + pid * 100 + s, "arm": "UNCH",
                    "answer": ea["answer"], "ids": ea["ids"],
                })
    assert len(entries) == 18, f"expected 18 unchanged, got {len(entries)}"

    rng = random.Random(202612286)
    order = list(range(len(entries)))
    rng.shuffle(order)
    for pos, idx in enumerate(order):
        entries[idx]["blind_id"] = f"u_{pos:02d}"

    sys.path.insert(0, str(COMFY_ROOT))
    pkg = types.ModuleType("slrd_node")
    pkg.__path__ = [str(NODE_ROOT)]
    sys.modules["slrd_node"] = pkg
    exp = importlib.import_module("slrd_node.krea2_semantic_expand")
    import comfy.sample, comfy.sd, comfy.utils

    t0 = time.perf_counter()
    clip = comfy.sd.load_clip([ENCODER_PATH], clip_type=comfy.sd.CLIPType.KREA2)
    clip.encode_from_tokens_scheduled(clip.tokenize("warm up"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))
    turbo = comfy.sd.load_diffusion_model(TURBO_PATH)
    clock.log("loaded_models", seconds=round(time.perf_counter() - t0, 2))

    neg = lambda c: [[torch.zeros_like(c[0][0]), {k: v for k, v in c[0][1].items() if k != "pooled_output"}]]
    key_rows = []
    with torch.inference_mode():
        hf_tok = exp._qwen_wrapper(clip.tokenizer)
        prefix, suffix = exp.effective_template(clip.tokenizer)
        for x in entries:
            if not clock.check(15.0) or clock.images >= MAX_IMAGES:
                clock.log("stopped_early", blind_id=x["blind_id"])
                break
            marked = x["prompt"].replace(x["phrase"], f"[[{x['phrase']}]]", 1)
            parsed = exp.parse_markers(marked)
            chosen = [None] if (x["answer"] == exp.UNFINISHED or not x["ids"]) else [(x["answer"], tuple(int(t) for t in x["ids"]))]
            spliced_ids, exp_text, _, _, _ = exp._splice_tokens_direct(hf_tok, prefix, suffix, parsed.clean_text, parsed.markers, chosen)
            tokens = {"qwen3vl_4b": [[(int(t), 1.0) for t in spliced_ids]]}
            cond = clip.encode_from_tokens_scheduled(tokens)
            latent = comfy.sample.fix_empty_latent_channels(turbo, torch.zeros(1, 16, 128, 128))
            noise = comfy.sample.prepare_noise(latent, x["diff_seed"])
            t1 = time.perf_counter()
            z = comfy.sample.sample(turbo, noise, 8, 1.0, "euler", "simple", cond, neg(cond), latent, seed=x["diff_seed"], disable_pbar=True)
            pix = vae.decode(z)
            arr = (pix.reshape(-1, 1024, 1024, 3)[0].float().cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
            dt = time.perf_counter() - t1
            Image.fromarray(arr).save(blind_dir / f"{x['blind_id']}.png")
            clock.images += 1
            key_rows.append({**x, "seconds": round(dt, 3), "expanded_text": exp_text})
            print(f"[C6 P4 Img] {clock.images:2d}/18 {x['blind_id']} p{x['pid']} s={x['seed']} -> {x['answer']!r} ({dt:.2f}s, host={clock.elapsed():.1f}s)", flush=True)

    key_rows.sort(key=lambda r: r["blind_id"])
    (OUT_DIR / "blind_key.json").write_text(json.dumps(key_rows, indent=2), "utf-8")

    if WIN_BLIND.exists():
        shutil.rmtree(WIN_BLIND)
    WIN_BLIND.mkdir(parents=True, exist_ok=True)
    pass1 = [{"blind_id": r["blind_id"], "pid": r["pid"], "kind": r["kind"], "phrase": r["phrase"], "prompt": r["prompt"]} for r in key_rows]
    (WIN_BLIND / "blind_pass1.json").write_text(json.dumps(pass1, indent=2), "utf-8")

    bids = [r["blind_id"] for r in key_rows]
    tile, pad = 540, 26
    for si in range(0, len(bids), 6):
        chunk = bids[si:si + 6]
        sheet = Image.new("RGB", (3 * tile, 2 * (tile + pad)), (24, 24, 24))
        dr = ImageDraw.Draw(sheet)
        for ci, bid in enumerate(chunk):
            rx, ry = (ci % 3) * tile, (ci // 3) * (tile + pad)
            meta = next(m for m in pass1 if m["blind_id"] == bid)
            dr.text((rx + 6, ry + 5), f"{bid} | p{meta['pid']} ({meta['phrase'][:32]})", fill=(240, 240, 240))
            im = Image.open(blind_dir / f"{bid}.png").resize((tile, tile), Image.Resampling.LANCZOS)
            sheet.paste(im, (rx, ry + pad))
        sheet.save(WIN_BLIND / f"blind_sheet_{si // 6}.jpg", quality=92)
    clock.log("p4_images_done", n_new=clock.images)
    print(f"DONE C6 P4 images: {clock.images} new in {clock.elapsed():.1f}s host", flush=True)


if __name__ == "__main__":
    main()
