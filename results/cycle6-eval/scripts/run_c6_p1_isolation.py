"""Cycle-6 Batch 1 — Priority 1 & Priority 3 (single GPU load, hard host cap 560 s, 8 images):
Reuses ONE captured 2048^2 sB (seed=5501, euler/simple, 12 steps) planner trajectory
and executes exact matched 2x2 factorial at 4096^2 (same anchors_x0, lowres_noise, highres_noise, cond):
  - Pre-refinement VAE decodes: clean_060 (no DiT!), clean_075 (no DiT!)
  - A_060_3: exact production 0.60 release (0.512844), 3 Euler steps (+ capture step0/step1 denoised x0!)
  - B_060_5: exact same clean_060 & highres_noise, 5 flow-uniform Euler steps
  - C_075_3: exact same clean_075 & highres_noise, 3 flow-uniform Euler steps
  - D_075_5: exact production 0.75 release, 5 Euler steps (warm!)
Also saves anchors_x0 + lowres_noise + highres_noise + planner_sigmas to cache/sB_d5501_euler_planner.pt
so Batch 2 (SA-PECE final-only, noise/enlargement ablations) avoids re-running the planner.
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
OUT_DIR = Path(os.path.expanduser("~/semantic-expansion-runs/cycle6-eval/p1_isolation"))
CACHE_DIR = Path(os.path.expanduser("~/semantic-expansion-runs/cycle6-eval/cache"))
C5_A = Path(os.path.expanduser("~/semantic-expansion-runs/cycle5-eval/p3_4096_probe/sB4k_d5501_C_sa2048.png"))
C5_D = Path(os.path.expanduser("~/semantic-expansion-runs/cycle5-eval/p3_4096_sP/sB4k_d5501_C_sa2048_lock075.png"))

ENCODER_PATH = os.path.expanduser("~/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")
TURBO_PATH = os.path.expanduser("~/ComfyUI/models/unet/krea2_turbo_bf16.safetensors")
VAE_PATH = os.path.expanduser("~/ComfyUI/models/vae/qwen_image_vae.safetensors")

HOST_LIMIT_S = 560.0
TICK_FILE = Path(os.environ.get("SE_ARTIFACTS", "artifacts") + "/scratch/host_tick.txt")

PROMPT_SB = (
    "Wide daylight photograph of a steel suspension bridge over a calm river estuary. "
    "Crisp taut diagonal suspension cables, dark riveted lattice towers, a sharp blue-and-white "
    "ferry terminal sign reading HARBOR, rippling reflections on the water, distant hills under "
    "clear sky. Natural photography, high detail."
)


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


class _CaptureHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []
    def emit(self, record):
        msg = self.format(record)
        if any(k in msg for k in ("stage-aware", "resolution stages", "stage timing", "first stage:", "high-resolution pass")):
            self.lines.append(msg)


def decode_save(vae, lat, path: Path) -> float:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pix = vae.decode(lat)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    pix = pix.reshape(-1, *pix.shape[-3:])[0]
    arr = (pix.float().cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
    Image.fromarray(arr).save(path)
    return dt


def mae_against(path: Path, ref_path: Path) -> float | None:
    if not ref_path.exists():
        return None
    a = np.asarray(Image.open(path).convert("RGB"), np.float32)
    b = np.asarray(Image.open(ref_path).convert("RGB"), np.float32)
    return round(float(np.abs(a - b).mean()), 4)


def run_final_arm(
    *, arm_id: str, turbo, cond, ncond, sr, sc, comfy, vae, runtime_base,
    exec_sigmas: torch.Tensor, clean_in: torch.Tensor, lock_sigma: float,
    highres_noise: torch.Tensor, save_x0: bool, clock: HostClock,
) -> dict:
    device = comfy.model_management.get_torch_device()
    latent_samples = turbo.model.process_latent_out(clean_in).to(dtype=runtime_base.highres_latent["samples"].dtype)
    # Build fresh runtime + guider using EXACT production slrd_runtime helpers
    guider = sr.create_cfg_guider(turbo, cond, ncond, 1.0, spectrum_stage="highres", nag_stage="final")
    cfg = sr.ScaleLockConfig(
        lock_strength=0.0, lock_strength_start=1.0, lock_strength_end=0.20,
        cutoff=0.33, mid_cutoff=0.60, mid_strength=0.0,
        schedule="hold_then_drop", schedule_power=2.0, schedule_hold=0.25,
        mid_strength_start=1.0, mid_strength_end=0.0, mid_schedule="linked",
        mid_schedule_power=2.0, mid_schedule_hold=0.0, full_lock_sigma=lock_sigma,
    )
    sr.apply_scale_lock_to_guider(guider, runtime_base, cfg, skip_locked_model_calls=True)
    sampler = comfy.samplers.sampler_object("euler")

    # Capture intermediate denoised x0 predictions if requested (no extra DiT calls)
    x0_snaps = {}
    def _cb(info):
        if save_x0 and "denoised" in info:
            idx = int(info["i"])
            if idx in (0, 1):
                x0_snaps[idx] = info["denoised"].detach().to("cpu", dtype=torch.float16)

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    samples = guider.sample(
        highres_noise, latent_samples, sampler, exec_sigmas,
        denoise_mask=None, callback=_cb, disable_pbar=True, seed=runtime_base.noise_seed,
    )
    sr.restore_original_predict_noise(guider)
    torch.cuda.synchronize(device)
    dt_samp = time.perf_counter() - t0
    pk_alloc = round(torch.cuda.max_memory_allocated(device) / 1e6, 1)
    pk_res = round(torch.cuda.max_memory_reserved(device) / 1e6, 1)
    samples = samples.to(comfy.model_management.intermediate_device())

    fp = OUT_DIR / f"{arm_id}.png"
    dt_dec = decode_save(vae, samples, fp)
    pk_dec_alloc = round(torch.cuda.max_memory_allocated(device) / 1e6, 1)
    pk_dec_res = round(torch.cuda.max_memory_reserved(device) / 1e6, 1)
    clock.images += 1

    extra = {}
    if save_x0:
        for idx, t in sorted(x0_snaps.items()):
            sfp = OUT_DIR / f"{arm_id}_x0_step{idx}.png"
            t_out = turbo.model.process_latent_out(t.to(device=device, dtype=torch.float32)).to(dtype=samples.dtype)
            s_dt = decode_save(vae, t_out, sfp)
            clock.images += 1
            extra[f"x0_step{idx}_file"] = str(sfp)
            extra[f"x0_step{idx}_dec_s"] = round(s_dt, 2)

    rec = {
        "id": arm_id, "file": str(fp),
        "lock_sigma": lock_sigma,
        "exec_sigmas": [round(float(v), 6) for v in exec_sigmas.tolist()],
        "steps": int(len(exec_sigmas) - 1),
        "sample_s": round(dt_samp, 3), "decode_s": round(dt_dec, 3),
        "peak_alloc_mb": pk_alloc, "peak_res_mb": pk_res,
        "vae_peak_alloc_mb": pk_dec_alloc, "vae_peak_res_mb": pk_dec_res,
        "host_s": round(clock.elapsed(), 2),
        **extra,
    }
    print(f"[C6 P1] {arm_id:12s} stp={rec['steps']} rel={rec['exec_sigmas'][0]:.6f} samp={dt_samp:6.2f}s dec={dt_dec:5.2f}s pk={pk_alloc:.0f}/{pk_res:.0f}MB host={clock.elapsed():.1f}s", flush=True)
    return rec


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ledger = OUT_DIR / "ledger_attempt2.jsonl"
    if ledger.exists():
        raise SystemExit("c6 p1_isolation ledger exists")
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    cap = _CaptureHandler()
    logging.getLogger().addHandler(cap)
    clock = HostClock(HOST_LIMIT_S, ledger)

    sys.path.insert(0, str(COMFY_ROOT))
    pkg = types.ModuleType("slrd_node")
    pkg.__path__ = [str(NODE_ROOT)]
    sys.modules["slrd_node"] = pkg
    slrd_nodes = importlib.import_module("slrd_node.nodes")
    sr = importlib.import_module("slrd_node.slrd_runtime")
    sc = importlib.import_module("slrd_node.slrd_core")
    import comfy.model_management, comfy.samplers, comfy.sd, comfy.utils

    t0 = time.perf_counter()
    clip = comfy.sd.load_clip([ENCODER_PATH], clip_type=comfy.sd.CLIPType.KREA2)
    clip.encode_from_tokens_scheduled(clip.tokenize("warm up"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))
    turbo = comfy.sd.load_diffusion_model(TURBO_PATH)
    clock.log("loaded_models", seconds=round(time.perf_counter() - t0, 2))

    neg = lambda c: [[torch.zeros_like(c[0][0]), {k: v for k, v in c[0][1].items() if k != "pooled_output"}]]
    node = slrd_nodes.Krea2TurboFlowAlignedRegenerate()

    captured = {}
    orig_ctx = sr.ScaleLockedRuntimeContext
    def _cap_ctx(*args, **kwargs):
        ctx = orig_ctx(*args, **kwargs)
        captured["ctx"] = ctx
        return ctx
    sr.ScaleLockedRuntimeContext = _cap_ctx

    rows = []
    with torch.inference_mode():
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(PROMPT_SB))
        ncond = neg(cond)
        # 1) Capture real production 2048->4096 planner + single-stage runtime context via A (0.60, 3 steps)
        #    Note: capture also runs A inside production node.sample (cold planner + warm/cold final!).
        #    Wait: intercepting sample_with_runtime lets us time planner cleanly without running A twice!
        orig_swr = sr.sample_with_runtime
        def _skip_swr(**kwargs):
            captured["swr_kwargs"] = kwargs
            return sr.ScaleLockedSampleResult(
                output=kwargs["runtime"].highres_latent,
                lowres_planner=kwargs["runtime"].lowres_out,
                denoised_output=kwargs["runtime"].highres_latent,
            )
        sr.sample_with_runtime = _skip_swr

        cap.lines.clear()
        t_pl = time.perf_counter()
        node.sample(
            turbo, cond, ncond,
            {"samples": torch.zeros(1, 16, 512, 512)},
            5501, 3.5, 0.0, 0.0,
            steps=12, composition_lock_sigma=0.60, max_stage_upscale=4.0,
            sampler_name="euler", scheduler="simple",
            restart_noise="coupled", stage_profiling=True,
            stage_aware_planner="min_area_drop_stage", stage_aware_max_area_increase=0.20,
        )
        dt_pl_total = time.perf_counter() - t_pl
        sr.sample_with_runtime = orig_swr
        sr.ScaleLockedRuntimeContext = orig_ctx

        rt = captured["ctx"]
        planner_logs = list(cap.lines)
        clock.log("captured_planner", total_s=round(dt_pl_total, 2), logs=planner_logs,
                  sigmas=[round(float(v), 6) for v in rt.sigmas.tolist()])

        # Compute exact clean_060 and clean_075 via production _full_lock_handoff
        def make_cfg(lock_s):
            return sr.ScaleLockConfig(
                lock_strength=0.0, lock_strength_start=1.0, lock_strength_end=0.20,
                cutoff=0.33, mid_cutoff=0.60, mid_strength=0.0,
                schedule="hold_then_drop", schedule_power=2.0, schedule_hold=0.25,
                mid_strength_start=1.0, mid_strength_end=0.0, mid_schedule="linked",
                mid_schedule_power=2.0, mid_schedule_hold=0.0, full_lock_sigma=lock_s,
            )

        rel_060, clean_060 = sr._full_lock_handoff(rt, make_cfg(0.60))
        rel_075, clean_075 = sr._full_lock_handoff(rt, make_cfg(0.75))
        print(f"[C6 P1] rel_060={rel_060} (sigma={float(rt.sigmas[rel_060]):.6f}), rel_075={rel_075} (sigma={float(rt.sigmas[rel_075]):.6f})", flush=True)

        # Save planner cache for Batch 2 (CPU tensors, ~few dozen MB)
        cache_path = CACHE_DIR / "sB_d5501_euler_planner.pt"
        torch.save({
            "prompt": PROMPT_SB, "seed": 5501, "detail_seed": int(rt.noise_seed),
            "sigmas": rt.sigmas.detach().cpu(),
            "planner_sigmas": list(rt.planner_sigmas),
            "lowres_out": rt.lowres_out["samples"].detach().cpu(),
            "anchors_x0": [a.detach().to("cpu", dtype=torch.float16) for a in rt.anchors_x0],
            "highres_noise_patch_coupled": rt.highres_noise.detach().to("cpu", dtype=torch.float16),
            "clean_060": clean_060.detach().to("cpu", dtype=torch.float32),
            "clean_075": clean_075.detach().to("cpu", dtype=torch.float32),
            "rel_060": int(rel_060), "rel_075": int(rel_075),
        }, cache_path)
        print(f"[C6 P1] Saved planner cache: {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)

        # 2) Pre-refinement VAE decodes (NO DiT steps!)
        for tag, cl in (("clean060_pre", clean_060), ("clean075_pre", clean_075)):
            fp = OUT_DIR / f"{tag}.png"
            lat = turbo.model.process_latent_out(cl).to(dtype=rt.highres_latent["samples"].dtype)
            dt_dec = decode_save(vae, lat, fp)
            clock.images += 1
            rows.append({"id": tag, "file": str(fp), "decode_s": round(dt_dec, 3), "host_s": round(clock.elapsed(), 2)})
            print(f"[C6 P1] {tag}: dec={dt_dec:.2f}s host={clock.elapsed():.1f}s", flush=True)

        # 3) Exact 2x2 factorial schedules (flow-uniform for cross-cells B and C!)
        sig_060_3 = rt.sigmas[rel_060:]
        sig_060_5 = sr.restart_stage_sigmas(turbo, float(rt.sigmas[rel_060]), 5, dtype=rt.sigmas.dtype).to(rt.sigmas.device)
        sig_075_3 = sr.restart_stage_sigmas(turbo, float(rt.sigmas[rel_075]), 3, dtype=rt.sigmas.dtype).to(rt.sigmas.device)
        sig_075_5 = rt.sigmas[rel_075:]

        plan = [
            ("A_060_3", sig_060_3, clean_060, 0.60, True, 80.0),
            ("B_060_5", sig_060_5, clean_060, 0.60, False, 115.0),
            ("C_075_3", sig_075_3, clean_075, 0.75, False, 80.0),
            ("D_075_5", sig_075_5, clean_075, 0.75, False, 115.0),
        ]
        for arm_id, esig, cl, lsig, snap, need_s in plan:
            if not clock.check(need_s):
                clock.log("stopped_early", arm=arm_id)
                break
            rec = run_final_arm(
                arm_id=arm_id, turbo=turbo, cond=cond, ncond=ncond, sr=sr, sc=sc,
                comfy=comfy, vae=vae, runtime_base=rt, exec_sigmas=esig,
                clean_in=cl, lock_sigma=lsig, highres_noise=rt.highres_noise,
                save_x0=snap, clock=clock,
            )
            if arm_id == "A_060_3":
                rec["mae_vs_c5"] = mae_against(Path(rec["file"]), C5_A)
            elif arm_id == "D_075_5":
                rec["mae_vs_c5"] = mae_against(Path(rec["file"]), C5_D)
            rows.append(rec)

    (OUT_DIR / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", "utf-8")
    clock.log("p1_done", n_rows=len(rows))
    print(f"DONE C6 Batch 1: {clock.images} images in {clock.elapsed():.1f}s host", flush=True)


if __name__ == "__main__":
    main()
