"""Cycle-6 Batch 4 — Enlargement root-cause ablation at lock=0.60, 3 Euler steps (single GPU load, hard host cap 290 s).
Tests whether replacing bilinear latent upsampling of the 2048^2 trajectory clean state eliminates
the vertical triple-bar 'HARBOR' ghosting & gt8=0.261 ringing WITHOUT raising lock to 0.75 or adding DiT steps:
  1) Pre-refinement VAE decodes (no DiT, ~3 s each):
     - bicubic_pre (latent bicubic 2x)
     - nearest_pre (latent nearest 2x)
     - sesqui_pre  (pretrained SesquiLSR Wan 2.1 latent upscaler 2x — already in repo!)
     - pixlanc_pre (VAE decode 2048^2 -> PIL Lanczos 2x -> VAE encode 4096^2)
  2) Full 3-step Euler refinement at lock=0.60 (same sigmas[9:] & highres_noise!):
     - G_pixlanc_060_3 (from pixlanc clean state)
     - H_sesqui_060_3  (from sesqui_wan21 clean state)
"""
from __future__ import annotations

import os
import importlib
import json
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

COMFY_ROOT = Path(os.path.expanduser("~/ComfyUI"))
NODE_ROOT = Path(os.path.expanduser("~/semantic-expansion-runs/slrd-planner-worktree"))
OUT_DIR = Path(os.path.expanduser("~/semantic-expansion-runs/cycle6-eval/p1_enlargement"))
CACHE_PATH = Path(os.path.expanduser("~/semantic-expansion-runs/cycle6-eval/cache/sB_d5501_euler_planner.pt"))
TICK_FILE = Path(os.environ.get("SE_ARTIFACTS", "artifacts") + "/scratch/host_tick.txt")

ENCODER_PATH = os.path.expanduser("~/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")
TURBO_PATH = os.path.expanduser("~/ComfyUI/models/unet/krea2_turbo_bf16.safetensors")
VAE_PATH = os.path.expanduser("~/ComfyUI/models/vae/qwen_image_vae.safetensors")

HOST_LIMIT_S = 290.0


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

    def check(self, need_s: float = 20.0) -> bool:
        return (self.limit_s - self.elapsed()) > need_s

    def log(self, kind: str, **row):
        with self.ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "host_s": round(self.elapsed(), 3), "images": self.images, **row}) + "\n")


def decode_save(vae, lat, path: Path) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pix = vae.decode(lat)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    pix = pix.reshape(-1, *pix.shape[-3:])[0]
    arr = (pix.float().cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
    Image.fromarray(arr).save(path)
    return dt


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger = OUT_DIR / "ledger.jsonl"
    if ledger.exists():
        raise SystemExit("p1_enlargement ledger exists")
    clock = HostClock(HOST_LIMIT_S, ledger)

    sys.path.insert(0, str(COMFY_ROOT))
    pkg = types.ModuleType("slrd_node")
    pkg.__path__ = [str(NODE_ROOT)]
    sys.modules["slrd_node"] = pkg
    sr = importlib.import_module("slrd_node.slrd_runtime")
    sc = importlib.import_module("slrd_node.slrd_core")
    lu = importlib.import_module("slrd_node.latent_upscale")
    import comfy.model_management, comfy.samplers, comfy.sd, comfy.utils

    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
    device = comfy.model_management.get_torch_device()

    t0 = time.perf_counter()
    clip = comfy.sd.load_clip([ENCODER_PATH], clip_type=comfy.sd.CLIPType.KREA2)
    clip.encode_from_tokens_scheduled(clip.tokenize("warm up"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))
    turbo = comfy.sd.load_diffusion_model(TURBO_PATH)
    clock.log("loaded_models", seconds=round(time.perf_counter() - t0, 2))

    neg = lambda c: [[torch.zeros_like(c[0][0]), {k: v for k, v in c[0][1].items() if k != "pooled_output"}]]
    rows = []

    with torch.inference_mode():
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(cache["prompt"]))
        ncond = neg(cond)
        sigmas = cache["sigmas"].to(device=device)
        rel_060 = int(cache["rel_060"])
        hr_noise = cache["highres_noise_patch_coupled"].to(device=device, dtype=torch.float32)

        # Compute exact 256x256 clean trajectory state at release=0.60 BEFORE ANY spatial enlargement!
        preds_low = [a.to(device=device, dtype=torch.float32) for a in cache["anchors_x0"][:rel_060]]
        init_low = torch.zeros_like(preds_low[0])
        clean_low = sc.flow_euler_locked_clean_state(init_low, preds_low, [float(v) for v in sigmas[:rel_060 + 1].tolist()])
        clean_low_out = turbo.model.process_latent_out(clean_low)  # (1, 16, 1, 256, 256)

        # 1) Latent bicubic & nearest 2x (model-space, matching _full_lock_handoff)
        def _up2d(x, mode, align=None):
            kw = {} if align is None else {"align_corners": align}
            return F.interpolate(x.squeeze(2), size=(512, 512), mode=mode, **kw).unsqueeze(2)

        lat_bic = turbo.model.process_latent_out(_up2d(clean_low, "bicubic", False))
        lat_nea = turbo.model.process_latent_out(_up2d(clean_low, "nearest", None))

        # 2) SesquiLSR Wan 2.1 (output-space, exact repo call!)
        t_sq = time.perf_counter()
        lat_sesqui = lu.enlarge_completed_latent(clean_low_out, (512, 512), "sesqui_wan21", device=device).to(dtype=torch.float32)
        torch.cuda.synchronize()
        dt_sq = time.perf_counter() - t_sq
        print(f"[C6 Enl] sesqui_wan21 upscale: {dt_sq:.2f}s", flush=True)

        # 3) Pixel-space Lanczos roundtrip: VAE decode 2048^2 -> Lanczos 4096^2 -> VAE encode 4096^2
        t_px = time.perf_counter()
        pix2k = vae.decode(clean_low_out)
        pix2k_u8 = (pix2k.reshape(-1, *pix2k.shape[-3:])[0].float().cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
        pix4k_pil = Image.fromarray(pix2k_u8).resize((4096, 4096), Image.LANCZOS)
        pix4k_t = torch.from_numpy(np.asarray(pix4k_pil, np.float32) / 255.0).unsqueeze(0)  # (1, H, W, 3)
        lat_pixlanc = vae.encode(pix4k_t).to(device=device, dtype=torch.float32)
        if lat_pixlanc.ndim == 4 and clean_low_out.ndim == 5:
            lat_pixlanc = lat_pixlanc.unsqueeze(2)
        torch.cuda.synchronize()
        dt_px = time.perf_counter() - t_px
        print(f"[C6 Enl] pixel_lanczos roundtrip (2k dec + Lanczos + 4k enc): {dt_px:.2f}s, shape={tuple(lat_pixlanc.shape)}", flush=True)

        # Decode all 4 pre-refinement clean states (0 DiT cost!)
        for tag, lat, up_s in (
            ("bicubic_pre", lat_bic, 0.0),
            ("nearest_pre", lat_nea, 0.0),
            ("sesqui_pre", lat_sesqui, dt_sq),
            ("pixlanc_pre", lat_pixlanc, dt_px),
        ):
            fp = OUT_DIR / f"{tag}.png"
            dec_s = decode_save(vae, lat, fp)
            clock.images += 1
            rows.append({"id": tag, "file": str(fp), "upscale_s": round(up_s, 3), "decode_s": round(dec_s, 3), "host_s": round(clock.elapsed(), 2)})
            print(f"[C6 Enl] {tag:14s}: up={up_s:.2f}s dec={dec_s:.2f}s host={clock.elapsed():.1f}s", flush=True)

        # 4) Full 3-step Euler refinement at lock=0.60 using SAME sigmas[9:] & SAME highres_noise!
        esig = sigmas[rel_060:]
        hr_lat = {"samples": torch.zeros(1, 16, 1, 512, 512, dtype=torch.float32, device=comfy.model_management.intermediate_device())}
        lr_out = {"samples": cache["lowres_out"].to(device=comfy.model_management.intermediate_device())}
        rt = sr.ScaleLockedRuntimeContext(
            model=turbo, highres_latent=hr_lat, lowres_latent={"samples": torch.zeros(1, 16, 1, 256, 256)},
            lowres_out=lr_out, sigmas=sigmas,
            anchors_x0=[a.to(dtype=torch.float32) for a in cache["anchors_x0"]],
            planner_sigmas=list(cache["planner_sigmas"]),
            highres_noise=hr_noise, noise_seed=int(cache["detail_seed"]),
            pece_corrected_anchors=None,
        )
        cfg = sr.ScaleLockConfig(
            lock_strength=0.0, lock_strength_start=1.0, lock_strength_end=0.20,
            cutoff=0.33, mid_cutoff=0.60, mid_strength=0.0,
            schedule="hold_then_drop", schedule_power=2.0, schedule_hold=0.25,
            mid_strength_start=1.0, mid_strength_end=0.0, mid_schedule="linked",
            mid_schedule_power=2.0, mid_schedule_hold=0.0, full_lock_sigma=0.60,
        )
        for arm_id, start_lat, up_s in (
            ("G_pixlanc_060_3", lat_pixlanc, dt_px),
            ("H_sesqui_060_3", lat_sesqui, dt_sq),
        ):
            if not clock.check(80.0):
                clock.log("stopped_early", arm=arm_id)
                break
            guider = sr.create_cfg_guider(turbo, cond, ncond, 1.0, spectrum_stage="highres", nag_stage="final")
            sr.apply_scale_lock_to_guider(guider, rt, cfg, skip_locked_model_calls=True)
            sampler = comfy.samplers.sampler_object("euler")
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t1 = time.perf_counter()
            samples = guider.sample(
                hr_noise, start_lat, sampler, esig,
                denoise_mask=None, disable_pbar=True, seed=rt.noise_seed,
            )
            sr.restore_original_predict_noise(guider)
            torch.cuda.synchronize(device)
            dt_samp = time.perf_counter() - t1
            pa = round(torch.cuda.max_memory_allocated(device) / 1e6, 1)
            pr = round(torch.cuda.max_memory_reserved(device) / 1e6, 1)
            samples = samples.to(comfy.model_management.intermediate_device())
            fp = OUT_DIR / f"{arm_id}.png"
            dt_dec = decode_save(vae, samples, fp)
            clock.images += 1
            rows.append({
                "id": arm_id, "file": str(fp), "lock_sigma": 0.60, "upscale_s": round(up_s, 3),
                "sample_s": round(dt_samp, 3), "decode_s": round(dt_dec, 3),
                "peak_alloc_mb": pa, "peak_res_mb": pr, "host_s": round(clock.elapsed(), 2),
            })
            print(f"[C6 Enl] {arm_id:16s}: up={up_s:.2f}s samp={dt_samp:.2f}s dec={dt_dec:.2f}s pk={pa:.0f}/{pr:.0f}MB host={clock.elapsed():.1f}s", flush=True)

    (OUT_DIR / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", "utf-8")
    clock.log("enlargement_done", n_rows=len(rows))
    print(f"DONE C6 Batch 4: {clock.images} new images in {clock.elapsed():.1f}s host", flush=True)


if __name__ == "__main__":
    main()
