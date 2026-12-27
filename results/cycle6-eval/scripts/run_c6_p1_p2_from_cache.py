"""Cycle-6 Batch 1+2 combined (single GPU load, loads cached sB_d5501_euler_planner.pt — ZERO Euler planner rerun!).
Hard host cap 740 s, 8 new images:
  - A_060_3 (exact 0.60 release, 3 Euler steps) + x0_step0 & x0_step1 decoded previews (3 imgs)
  - B_060_5 (exact same clean_060 & highres_noise, 5 flow-uniform Euler steps) (1 img)
  - C_075_3 (exact same clean_075 & highres_noise, 3 flow-uniform Euler steps) (1 img)
  - D_075_5 (exact 0.75 release, 5 Euler steps — warm!) (1 img)
  - E_pece_final_060 (exact same Euler anchors_x0, SA-PECE final with HDR options, lock=0.60) (1 img)
  - F_pece_full_060 (full production node.sample with HDR SA-PECE planner+final, lock=0.60) (1 img)
Also counts actual UNet NFEs for E and F, and records true per-stage & whole-pipeline peak memory.
"""
from __future__ import annotations

import os
import importlib
import json
import logging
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
OUT_P1 = Path(os.path.expanduser("~/semantic-expansion-runs/cycle6-eval/p1_isolation"))
OUT_P2 = Path(os.path.expanduser("~/semantic-expansion-runs/cycle6-eval/p2_pece"))
CACHE_PATH = Path(os.path.expanduser("~/semantic-expansion-runs/cycle6-eval/cache/sB_d5501_euler_planner.pt"))
C5_A = Path(os.path.expanduser("~/semantic-expansion-runs/cycle5-eval/p3_4096_probe/sB4k_d5501_C_sa2048.png"))
C5_D = Path(os.path.expanduser("~/semantic-expansion-runs/cycle5-eval/p3_4096_sP/sB4k_d5501_C_sa2048_lock075.png"))
TICK_FILE = Path(os.environ.get("SE_ARTIFACTS", "artifacts") + "/scratch/host_tick.txt")

ENCODER_PATH = os.path.expanduser("~/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")
TURBO_PATH = os.path.expanduser("~/ComfyUI/models/unet/krea2_turbo_bf16.safetensors")
VAE_PATH = os.path.expanduser("~/ComfyUI/models/vae/qwen_image_vae.safetensors")

HOST_LIMIT_S = 740.0
HDR_SA = dict(
    sa_eta=0.0,
    sa_sde_start_percent=0.2,
    sa_sde_end_percent=0.35,
    sa_s_noise=0.5,
    sa_predictor_order=1,
    sa_corrector_order=4,
    sa_simple_order_2=False,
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
        if any(k in msg for k in ("stage-aware", "resolution stages", "stage timing", "first stage:", "high-resolution pass", "locked")):
            self.lines.append(msg)


def decode_save(vae, lat, path: Path) -> tuple[float, float, float]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pix = vae.decode(lat)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    pa = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    pr = round(torch.cuda.max_memory_reserved() / 1e6, 1)
    pix = pix.reshape(-1, *pix.shape[-3:])[0]
    arr = (pix.float().cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
    Image.fromarray(arr).save(path)
    return dt, pa, pr


def mae_against(path: Path, ref_path: Path) -> float | None:
    if not ref_path.exists():
        return None
    a = np.asarray(Image.open(path).convert("RGB"), np.float32)
    b = np.asarray(Image.open(ref_path).convert("RGB"), np.float32)
    return round(float(np.abs(a - b).mean()), 4)


def make_cfg(sr, lock_s: float):
    return sr.ScaleLockConfig(
        lock_strength=0.0, lock_strength_start=1.0, lock_strength_end=0.20,
        cutoff=0.33, mid_cutoff=0.60, mid_strength=0.0,
        schedule="hold_then_drop", schedule_power=2.0, schedule_hold=0.25,
        mid_strength_start=1.0, mid_strength_end=0.0, mid_schedule="linked",
        mid_schedule_power=2.0, mid_schedule_hold=0.0, full_lock_sigma=lock_s,
    )


def main():
    OUT_P1.mkdir(parents=True, exist_ok=True)
    OUT_P2.mkdir(parents=True, exist_ok=True)
    ledger = OUT_P1 / "ledger_from_cache.jsonl"
    if ledger.exists():
        raise SystemExit("ledger_from_cache.jsonl already exists")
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
    import comfy.model_management, comfy.samplers, comfy.sd, comfy.utils

    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
    prompt = cache["prompt"]
    device = comfy.model_management.get_torch_device()

    t0 = time.perf_counter()
    clip = comfy.sd.load_clip([ENCODER_PATH], clip_type=comfy.sd.CLIPType.KREA2)
    clip.encode_from_tokens_scheduled(clip.tokenize("warm up"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))
    turbo = comfy.sd.load_diffusion_model(TURBO_PATH)
    clock.log("loaded_models", seconds=round(time.perf_counter() - t0, 2))

    # Count REAL diffusion-model NFEs by latent resolution
    nfe_counts: dict[str, int] = {}
    orig_apply = turbo.model.apply_model
    def _counted_apply(x, t, **kwargs):
        hw = f"{x.shape[-2]*8}x{x.shape[-1]*8}"
        nfe_counts[hw] = nfe_counts.get(hw, 0) + 1
        return orig_apply(x, t, **kwargs)
    turbo.model.apply_model = _counted_apply

    neg = lambda c: [[torch.zeros_like(c[0][0]), {k: v for k, v in c[0][1].items() if k != "pooled_output"}]]
    p1_rows = [
        {"id": "clean060_pre", "file": str(OUT_P1 / "clean060_pre.png")},
        {"id": "clean075_pre", "file": str(OUT_P1 / "clean075_pre.png")},
    ]
    p2_rows = []

    with torch.inference_mode():
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        ncond = neg(cond)

        sigmas = cache["sigmas"].to(device=device)
        rel_060 = int(cache["rel_060"])
        rel_075 = int(cache["rel_075"])
        clean_060 = cache["clean_060"].to(device=device, dtype=torch.float32)
        clean_075 = cache["clean_075"].to(device=device, dtype=torch.float32)
        hr_noise = cache["highres_noise_patch_coupled"].to(device=device, dtype=torch.float32)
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

        # ---- PART 1: Exact 2x2 factorial (Euler, same planner & patch-coupled noise) ----
        sig_060_3 = sigmas[rel_060:]
        sig_060_5 = sr.restart_stage_sigmas(turbo, float(sigmas[rel_060]), 5, dtype=sigmas.dtype).to(device)
        sig_075_3 = sr.restart_stage_sigmas(turbo, float(sigmas[rel_075]), 3, dtype=sigmas.dtype).to(device)
        sig_075_5 = sigmas[rel_075:]

        plan = [
            ("A_060_3", sig_060_3, clean_060, 0.60, True, 85.0),
            ("B_060_5", sig_060_5, clean_060, 0.60, False, 120.0),
            ("C_075_3", sig_075_3, clean_075, 0.75, False, 80.0),
            ("D_075_5", sig_075_5, clean_075, 0.75, False, 120.0),
        ]
        for arm_id, esig, cl, lsig, save_x0, need_s in plan:
            if not clock.check(need_s):
                clock.log("stopped_early", arm=arm_id)
                break
            latent_samples = turbo.model.process_latent_out(cl).to(dtype=torch.float32)
            guider = sr.create_cfg_guider(turbo, cond, ncond, 1.0, spectrum_stage="highres", nag_stage="final")
            sr.apply_scale_lock_to_guider(guider, rt, make_cfg(sr, lsig), skip_locked_model_calls=True)
            sampler = comfy.samplers.sampler_object("euler")

            x0_snaps = {}
            def _cb(step, x0, x, total_steps):
                if save_x0 and step in (0, 1):
                    x0_snaps[int(step)] = x0.detach().to("cpu", dtype=torch.float16)

            nfe_counts.clear()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t1 = time.perf_counter()
            samples = guider.sample(
                hr_noise, latent_samples, sampler, esig,
                denoise_mask=None, callback=_cb, disable_pbar=True, seed=rt.noise_seed,
            )
            sr.restore_original_predict_noise(guider)
            torch.cuda.synchronize(device)
            dt_samp = time.perf_counter() - t1
            pk_alloc = round(torch.cuda.max_memory_allocated(device) / 1e6, 1)
            pk_res = round(torch.cuda.max_memory_reserved(device) / 1e6, 1)
            nfes = dict(nfe_counts)
            samples = samples.to(comfy.model_management.intermediate_device())

            fp = OUT_P1 / f"{arm_id}.png"
            dt_dec, va, vr = decode_save(vae, samples, fp)
            clock.images += 1
            extra = {}
            for idx, t in sorted(x0_snaps.items()):
                sfp = OUT_P1 / f"{arm_id}_x0_step{idx}.png"
                t_out = turbo.model.process_latent_out(t.to(device=device, dtype=torch.float32))
                s_dt, _, _ = decode_save(vae, t_out, sfp)
                clock.images += 1
                extra[f"x0_step{idx}_file"] = str(sfp)
                extra[f"x0_step{idx}_dec_s"] = round(s_dt, 2)
            if arm_id == "A_060_3":
                extra["mae_vs_c5"] = mae_against(fp, C5_A)
            elif arm_id == "D_075_5":
                extra["mae_vs_c5"] = mae_against(fp, C5_D)

            rec = {
                "id": arm_id, "file": str(fp), "lock_sigma": lsig,
                "exec_sigmas": [round(float(v), 6) for v in esig.tolist()],
                "steps": int(len(esig) - 1), "nfes": nfes,
                "sample_s": round(dt_samp, 3), "decode_s": round(dt_dec, 3),
                "peak_alloc_mb": pk_alloc, "peak_res_mb": pk_res,
                "vae_peak_alloc_mb": va, "vae_peak_res_mb": vr,
                "host_s": round(clock.elapsed(), 2), **extra,
            }
            p1_rows.append(rec)
            print(f"[C6 P1] {arm_id:10s} stp={rec['steps']} nfes={nfes} samp={dt_samp:6.2f}s dec={dt_dec:5.2f}s pk={pk_alloc:.0f}/{pk_res:.0f}MB mae={extra.get('mae_vs_c5')} host={clock.elapsed():.1f}s", flush=True)

        # ---- PART 2: Priority 2 — Krea2_HDR_25LoRAs SA-PECE at 4096^2 (lock=0.60) ----
        if clock.check(130.0):
            sa_opts = sr.krea2_sa_solver_options(
                turbo, eta=HDR_SA["sa_eta"], sde_start_percent=HDR_SA["sa_sde_start_percent"],
                sde_end_percent=HDR_SA["sa_sde_end_percent"], s_noise=HDR_SA["sa_s_noise"],
                predictor_order=HDR_SA["sa_predictor_order"], corrector_order=HDR_SA["sa_corrector_order"],
                simple_order_2=HDR_SA["sa_simple_order_2"],
            )
            sampler = sr._krea2_sampler_object(
                "sa_solver_pece", sa_opts, model=turbo, low_shape=(1, 16, 1, 256, 256),
                stage_shapes=((1, 16, 1, 512, 512),), stage_index=0,
                seed=int(cache["seed"]), start_step=0, sigmas=sigmas, noise_like=hr_noise,
            )
            guider = sr.create_cfg_guider(turbo, cond, ncond, 1.0, spectrum_stage="highres", nag_stage="final")
            nfe_counts.clear()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t1 = time.perf_counter()
            res_e = sr.sample_with_runtime(
                guider=guider, sampler=sampler, runtime=rt, config=make_cfg(sr, 0.60),
                analytic_full_lock=False, skip_locked_model_calls=True,
            )
            torch.cuda.synchronize(device)
            dt_e = time.perf_counter() - t1
            pa_e = round(torch.cuda.max_memory_allocated(device) / 1e6, 1)
            pr_e = round(torch.cuda.max_memory_reserved(device) / 1e6, 1)
            e_nfes = dict(nfe_counts)
            fp_e = OUT_P2 / "E_pece_final_060.png"
            dec_e, va_e, vr_e = decode_save(vae, res_e.output["samples"], fp_e)
            clock.images += 1
            rec_e = {
                "id": "E_pece_final_060", "file": str(fp_e), "lock_sigma": 0.60,
                "nominal_steps_remaining": int(len(sigmas) - 1 - rel_060),
                "nfes": e_nfes, "sample_s": round(dt_e, 3), "decode_s": round(dec_e, 3),
                "peak_alloc_mb": pa_e, "peak_res_mb": pr_e,
                "vae_peak_alloc_mb": va_e, "vae_peak_res_mb": vr_e,
                "host_s": round(clock.elapsed(), 2), "sa_opts": HDR_SA,
            }
            p2_rows.append(rec_e)
            print(f"[C6 P2] E_pece_final_060: nfes={e_nfes} samp={dt_e:.2f}s dec={dec_e:.2f}s pk={pa_e:.0f}/{pr_e:.0f}MB host={clock.elapsed():.1f}s", flush=True)

        if clock.check(180.0):
            node = slrd_nodes.Krea2TurboFlowAlignedRegenerate()
            cap.lines.clear()
            nfe_counts.clear()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t2 = time.perf_counter()
            res_f = node.sample(
                turbo, cond, ncond,
                {"samples": torch.zeros(1, 16, 512, 512)},
                5501, 3.5, 0.0, 0.0,
                steps=12, composition_lock_sigma=0.60, max_stage_upscale=4.0,
                sampler_name="sa_solver_pece", scheduler="simple",
                latent_upscale_method="sesqui_wan21",
                restart_noise="coupled", stage_profiling=True,
                stage_aware_planner="min_area_drop_stage", stage_aware_max_area_increase=0.20,
                sa_spectrum_forecasts=True, sa_planner_spectrum_forecasts=True,
                **HDR_SA,
            )
            torch.cuda.synchronize(device)
            dt_f = time.perf_counter() - t2
            pa_f = round(torch.cuda.max_memory_allocated(device) / 1e6, 1)
            pr_f = round(torch.cuda.max_memory_reserved(device) / 1e6, 1)
            f_nfes = dict(nfe_counts)
            fp_f = OUT_P2 / "F_pece_full_060.png"
            dec_f, va_f, vr_f = decode_save(vae, res_f[0]["samples"], fp_f)
            pfp_f = OUT_P2 / "planner_F_pece_full_060.png"
            dec_pf, _, _ = decode_save(vae, res_f[1]["samples"], pfp_f)
            clock.images += 1
            rec_f = {
                "id": "F_pece_full_060", "file": str(fp_f), "planner_file": str(pfp_f),
                "lock_sigma": 0.60, "nfes": f_nfes,
                "sample_s": round(dt_f, 3), "decode_s": round(dec_f, 3),
                "planner_decode_s": round(dec_pf, 3),
                "last_stage_peak_alloc_mb": pa_f, "last_stage_peak_res_mb": pr_f,
                "vae_peak_alloc_mb": va_f, "vae_peak_res_mb": vr_f,
                "logs": list(cap.lines), "host_s": round(clock.elapsed(), 2), "sa_opts": HDR_SA,
            }
            p2_rows.append(rec_f)
            print(f"[C6 P2] F_pece_full_060: nfes={f_nfes} samp={dt_f:.2f}s dec={dec_f:.2f}s last_pk={pa_f:.0f}/{pr_f:.0f}MB host={clock.elapsed():.1f}s", flush=True)
        else:
            clock.log("stopped_early", arm="F_pece_full_060")

    turbo.model.apply_model = orig_apply
    (OUT_P1 / "results.jsonl").write_text("\n".join(json.dumps(r) for r in p1_rows) + "\n", "utf-8")
    (OUT_P2 / "results.jsonl").write_text("\n".join(json.dumps(r) for r in p2_rows) + "\n", "utf-8")
    clock.log("p1_p2_done", n_p1=len(p1_rows), n_p2=len(p2_rows))
    print(f"DONE C6 P1+P2: {clock.images} new images in {clock.elapsed():.1f}s host", flush=True)


if __name__ == "__main__":
    main()
