"""Cycle-5 Priority 1 image completion (40 new Turbo 1024x1024 images, hard host cap 320 s):
Covers ALL 32/80 actual production PR #35 (Arm A=off vs Arm C=member_check=True) differing draws
on p0..p9, s=0..7:
  - 9 pairs reuse BOTH Cycle-4 Stage-2 PNGs verbatim (verified exact prompt, answer, ids).
  - 6 pairs reuse Cycle-4 Stage-2 raw_anc PNG verbatim and render only Arm C.
  - 17 pairs render both Arm A and Arm C (34 images).
Total new renders: 6 + 34 = 40 Turbo 1024x1024 images (~205 s host).

All 64 images (32 pairs) are copied into a fresh shuffled opaque blind archive (img_00..img_63)
with blind_key.json kept strictly inside WSL OUT_DIR (never in WIN_BLIND).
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
C4_S2 = Path(os.path.expanduser("~/semantic-expansion-runs/cycle4-eval/stage2"))
OUT_DIR = Path(os.path.expanduser("~/semantic-expansion-runs/cycle5-eval/p1_images"))
WIN_BLIND = Path(os.environ.get("SE_ARTIFACTS", "artifacts") + "/scratch/c5_p1_blind")

ENCODER_PATH = os.path.expanduser("~/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")
TURBO_PATH = os.path.expanduser("~/ComfyUI/models/unet/krea2_turbo_bf16.safetensors")
VAE_PATH = os.path.expanduser("~/ComfyUI/models/vae/qwen_image_vae.safetensors")

HOST_LIMIT_S = 320.0
MAX_IMAGES = 40
TICK = (
    "$ErrorActionPreference='Stop'; "
    "for($i=0;$i -lt 1000;$i++){"
    "[Console]::Out.WriteLine([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()); "
    "[Console]::Out.Flush(); Start-Sleep -Milliseconds 500}"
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
        raise SystemExit("c5 p1_images ledger exists")
    clock = HostClock(HOST_LIMIT_S, ledger)

    # Load Cycle-4 reusable images (indexed by (pid, seed, arm, answer))
    c4_key = json.loads((C4_S2 / "blind_key.json").read_text("utf-8"))
    c4_map = {}
    for r in c4_key:
        arm_norm = "A" if r["arm"] == "raw_anc" else "C"
        c4_map[(r["pid"], r["seed"], arm_norm, r["answer"])] = r

    # Build exact 32 pairs (64 entries) from p1_comparison.jsonl (p0..p9, s=0..7)
    rows = [json.loads(l) for l in C5_P1.read_text("utf-8").splitlines() if l.strip()]
    entries = []
    for rec in rows:
        if rec["pid"] >= 10:
            continue
        pid = rec["pid"]
        phrase = rec["markers"][0]
        prompt = rec["prompt"]
        for s in range(8):
            ea = rec["arm_a"][s]["entries"][0]
            ec = rec["arm_c"][s]["entries"][0]
            if ea["answer"] != ec["answer"] or ea["ids"] != ec["ids"]:
                dseed = 4100 + pid * 100 + s
                for arm_lbl, e in (("A", ea), ("C", ec)):
                    reuse = c4_map.get((pid, s, arm_lbl, e["answer"]))
                    entries.append({
                        "pid": pid, "kind": rec["kind"], "phrase": phrase, "prompt": prompt,
                        "seed": s, "diff_seed": dseed, "arm": arm_lbl,
                        "answer": e["answer"], "ids": e["ids"],
                        "score": e.get("member_check_score"),
                        "reuse_src": str(C4_S2 / "blind" / f"{reuse['blind_id']}.png") if reuse else None,
                    })
    n_new = sum(1 for x in entries if x["reuse_src"] is None)
    assert len(entries) == 64 and n_new == 40, f"got len={len(entries)} n_new={n_new}"

    # Assign shuffled opaque blind IDs (deterministic)
    rng = random.Random(202612275)
    order = list(range(len(entries)))
    rng.shuffle(order)
    for pos, idx in enumerate(order):
        entries[idx]["blind_id"] = f"img_{pos:02d}"

    # Copy reusable Cycle-4 images verbatim first
    for x in entries:
        if x["reuse_src"] is not None:
            shutil.copy2(x["reuse_src"], blind_dir / f"{x['blind_id']}.png")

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
            if x["reuse_src"] is not None:
                key_rows.append({**x, "reused": True, "seconds": 0.0})
                continue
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
            key_rows.append({**x, "reused": False, "seconds": round(dt, 3), "expanded_text": exp_text, "grad": bool(z.requires_grad or pix.requires_grad)})
            print(f"[C5 P1 Img] {clock.images:2d}/40 {x['blind_id']} p{x['pid']} s={x['seed']} {x['arm']} -> {x['answer']!r} ({dt:.2f}s, host={clock.elapsed():.1f}s)", flush=True)

    key_rows.sort(key=lambda r: r["blind_id"])
    (OUT_DIR / "blind_key.json").write_text(json.dumps(key_rows, indent=2), "utf-8")

    # Build fresh blind sheets ONLY for the 40 newly rendered + 6 partial? No: ALL 64 images (8 sheets of 8, 4x2 @ 640px)
    if WIN_BLIND.exists():
        shutil.rmtree(WIN_BLIND)
    WIN_BLIND.mkdir(parents=True, exist_ok=True)
    pass1 = [{"blind_id": r["blind_id"], "pid": r["pid"], "kind": r["kind"], "phrase": r["phrase"], "prompt": r["prompt"]} for r in key_rows]
    (WIN_BLIND / "blind_pass1.json").write_text(json.dumps(pass1, indent=2), "utf-8")

    # Build ONLY sheets covering the 49 entries NOT reused from C4-pass1, OR all 64 in 8 crisp sheets!
    # All 64 in 8 sheets (4x2, 512x512 tiles = 2048x1080) is tiny and guarantees uniform blind rating!
    bids = [r["blind_id"] for r in key_rows]
    tile, pad = 540, 26
    for si in range(0, len(bids), 8):
        chunk = bids[si:si + 8]
        sheet = Image.new("RGB", (4 * tile, 2 * (tile + pad)), (24, 24, 24))
        dr = ImageDraw.Draw(sheet)
        for ci, bid in enumerate(chunk):
            rx, ry = (ci % 4) * tile, (ci // 4) * (tile + pad)
            meta = next(m for m in pass1 if m["blind_id"] == bid)
            dr.text((rx + 6, ry + 5), f"{bid} | p{meta['pid']} ({meta['phrase'][:32]})", fill=(240, 240, 240))
            im = Image.open(blind_dir / f"{bid}.png").resize((tile, tile), Image.Resampling.LANCZOS)
            sheet.paste(im, (rx, ry + pad))
        sheet.save(WIN_BLIND / f"blind_sheet_{si // 8}.jpg", quality=90)
    clock.log("p1_images_done", n_new=clock.images, total_entries=len(key_rows))
    print(f"DONE C5 P1 images: {clock.images} new (+{len(key_rows)-clock.images} reused) in {clock.elapsed():.1f}s host")


if __name__ == "__main__":
    main()
