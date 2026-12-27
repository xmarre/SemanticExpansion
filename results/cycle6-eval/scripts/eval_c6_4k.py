"""Cycle-6 unified 4096^2 evaluator:
- grid_measure.py (8-px patch-lattice grid metric)
- signed horizontal & vertical gradient autocorrelation s4, s8, s12, s16, s24, s32 + pk[6..32]
- unsigned |gx| / |gy| autocorrelation xBand, yBand
- matched 1:1 512px native crop sheets (HARBOR sign, tower/cables, full frame)
"""
from __future__ import annotations

import os
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SE_2048 = Path(os.path.expanduser("~/semantic-expansion-runs/se-pr5/results/scale-locked-2048"))
sys.path.insert(0, str(SE_2048))
import grid_measure as gm

ART = Path(os.environ.get("SE_ARTIFACTS", "artifacts"))
SIGN_BOX = (563, 2012, 1075, 2524)
TOWER_BOX = (1700, 750, 2212, 1262)


def ac_1d(g: np.ndarray, axis: int, max_lag: int = 36, center: bool = False) -> np.ndarray:
    x = g.astype(np.float64)
    if center:
        x = x - x.mean(axis=axis, keepdims=True)
    v = (x * x).mean()
    if v < 1e-9:
        return np.zeros(max_lag + 1)
    out = [1.0]
    for d in range(1, max_lag + 1):
        out.append(float((x[:, :-d] * x[:, d:]).mean() / v) if axis == 1 else float((x[:-d, :] * x[d:, :]).mean() / v))
    return np.array(out)


def analyze_image(path: Path, resize_to: tuple[int, int] | None = None) -> dict:
    im = Image.open(path).convert("L")
    if resize_to is not None:
        im = im.resize(resize_to, Image.LANCZOS)
    a = np.asarray(im, np.float32)
    # 8-px grid metric (only on native 4096)
    if resize_to is None and im.size == (4096, 4096):
        P, R = gm.run(str(path))
        T = R[R[:, 4] > 0.02]
        g_gt8 = float((T[:, 3] > 8).mean())
        g_gt15 = float((T[:, 3] > 15).mean())
        ex8 = [float(P[d][16] / np.sqrt(P[d][14] * P[d][18])) for d in (0, 1)]
    else:
        g_gt8 = g_gt15 = float("nan")
        ex8 = [float("nan"), float("nan")]
    lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
    a2k = np.asarray(im.resize((2048, 2048), Image.LANCZOS), np.float32)
    gx2 = np.zeros_like(a2k); gy2 = np.zeros_like(a2k)
    gx2[:, 1:-1] = (a2k[:, 2:] - a2k[:, :-2]) * 0.5
    gy2[1:-1, :] = (a2k[2:, :] - a2k[:-2, :]) * 0.5
    g2k = float(np.hypot(gx2, gy2).mean())

    def roi_stats(box):
        r = np.asarray(im.crop(box), np.float32)
        gx = np.diff(r, axis=1)
        gy = np.diff(r, axis=0)
        sx = ac_1d(gx, 1, 36, center=False)
        sy = ac_1d(gy, 0, 36, center=False)
        ux = ac_1d(np.abs(gx), 1, 36, center=True)
        px_i = int(np.argmax(sx[6:33])) + 6
        py_i = int(np.argmax(sy[6:33])) + 6
        return {
            "s4": round(float(sx[4]), 3), "s8": round(float(sx[8]), 3),
            "s16": round(float(sx[16]), 3), "s24": round(float(sx[24]), 3),
            "sx_pk": round(float(sx[px_i]), 3), "sx_lag": px_i,
            "sy8": round(float(sy[8]), 3), "sy_pk": round(float(sy[py_i]), 3), "sy_lag": py_i,
            "ux8": round(float(ux[8]), 3), "ux_band": round(float(ux[8:29].mean()), 3),
            "gmean": round(float(np.hypot(gx[:-1, :], gy[:, :-1]).mean()), 2),
        }

    return {
        "grid_gt8": round(g_gt8, 4) if not np.isnan(g_gt8) else None,
        "grid_gt15": round(g_gt15, 4) if not np.isnan(g_gt15) else None,
        "ex8_x": round(ex8[0], 3) if not np.isnan(ex8[0]) else None,
        "ex8_y": round(ex8[1], 3) if not np.isnan(ex8[1]) else None,
        "lap_std": round(float(lap.std()), 2),
        "grad_2k": round(g2k, 2),
        "sign": roi_stats(SIGN_BOX),
        "tower": roi_stats(TOWER_BOX),
    }


def make_sheet(items: list[tuple[str, Path, tuple[int, int] | None, str]], out_path: Path, out_jpg: str, title: str):
    tw, cw, pad = 512, 512, 42
    sheet = Image.new("RGB", (len(items) * tw, 28 + pad + 3 * cw), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    dr.text((8, 6), title, fill=(245, 245, 245))
    for ci, (lbl, path, rsz, sub) in enumerate(items):
        x = ci * tw
        im = Image.open(path).convert("RGB")
        if rsz is not None:
            im = im.resize(rsz, Image.LANCZOS)
        dr.text((x + 6, 30), lbl, fill=(255, 245, 160))
        dr.text((x + 6, 48), sub, fill=(220, 220, 220))
        sheet.paste(im.resize((tw, tw), Image.LANCZOS), (x, 28 + pad))
        sheet.paste(im.crop(SIGN_BOX), (x, 28 + pad + cw))
        sheet.paste(im.crop(TOWER_BOX), (x, 28 + pad + 2 * cw))
    sheet.save(out_path, quality=92)
    sheet.save(ART / out_jpg, quality=92)
    print("Saved", out_path)


def run_eval(which: str = "all"):
    C5P = Path(os.path.expanduser("~/semantic-expansion-runs/cycle5-eval/p3_4096_probe"))
    C6P1 = Path(os.path.expanduser("~/semantic-expansion-runs/cycle6-eval/p1_isolation"))
    C6P2 = Path(os.path.expanduser("~/semantic-expansion-runs/cycle6-eval/p2_pece"))

    entries = []
    if which in ("p1", "all") and (C6P1 / "results.jsonl").exists():
        entries.append(("planner_2x", C5P / "planner_sB4k_d5501_C_sa2048.png", (4096, 4096), {}))
        for ln in (C6P1 / "results.jsonl").read_text("utf-8").splitlines():
            if not ln.strip(): continue
            r = json.loads(ln)
            entries.append((r["id"], Path(r["file"]), None, r))
            for k in ("x0_step0_file", "x0_step1_file"):
                if k in r:
                    entries.append((f"{r['id']}_{k[:8]}", Path(r[k]), None, {}))
    if which in ("p2", "all") and (C6P2 / "results.jsonl").exists():
        for ln in (C6P2 / "results.jsonl").read_text("utf-8").splitlines():
            if not ln.strip(): continue
            r = json.loads(ln)
            entries.append((r["id"], Path(r["file"]), None, r))
            if r.get("planner_file"):
                entries.append((f"{r['id']}_pl2x", Path(r["planner_file"]), (4096, 4096), {}))

    if not entries:
        print("No entries found yet for", which)
        return

    print(f"\n{'ID':22s} {'samp':>6s} {'gt8':>6s} {'gt15':>6s} {'ex8(x,y)':>11s} {'lap':>5s} {'g2k':>4s} | {'sg_s4':>6s} {'sg_s8':>6s} {'sg_s16':>6s} {'sg_pk':>9s} {'sg_ux8':>6s} | {'tw_s8':>6s} {'tw_pk':>9s}")
    out_rows = []
    for nm, path, rsz, meta in entries:
        if not path.exists(): continue
        m = analyze_image(path, rsz)
        s = m["sign"]; t = m["tower"]
        samp_s = f"{meta['sample_s']:6.1f}" if "sample_s" in meta else "   n/a"
        gt8_s = f"{m['grid_gt8']:6.4f}" if m["grid_gt8"] is not None else "   n/a"
        gt15_s = f"{m['grid_gt15']:6.4f}" if m["grid_gt15"] is not None else "   n/a"
        ex_s = f"({m['ex8_x']:4.2f},{m['ex8_y']:4.2f})" if m["ex8_x"] is not None else "        n/a"
        print(f"{nm:22s} {samp_s} {gt8_s} {gt15_s} {ex_s} {m['lap_std']:5.1f} {m['grad_2k']:4.2f} | {s['s4']:6.3f} {s['s8']:6.3f} {s['s16']:6.3f} {s['sx_pk']:5.3f}@{s['sx_lag']:2d} {s['ux8']:6.3f} | {t['s8']:6.3f} {t['sx_pk']:5.3f}@{t['sx_lag']:2d}")
        out_rows.append({"id": nm, "file": str(path), **meta, "metrics": m})

    if which in ("p1", "all") and (C6P1 / "results.jsonl").exists():
        (C6P1 / "metrics.json").write_text(json.dumps(out_rows, indent=2), "utf-8")
        # Sheet 1: 2x2 factorial (A, B, C, D)
        fac = [x for x in out_rows if x["id"] in ("A_060_3", "B_060_5", "C_075_3", "D_075_5")]
        if fac:
            items = [(x["id"], Path(x["file"]), None, f"s={x['sample_s']:.1f}s gt8={x['metrics']['grid_gt8']} s8={x['metrics']['sign']['s8']}") for x in fac]
            make_sheet(items, C6P1 / "c6_p1_2x2.jpg", "c6_p1_2x2.jpg", "Cycle-6 P1: Matched 2x2 factorial (same planner & noise) — full + 1:1 HARBOR + 1:1 tower/cables")
        # Sheet 2: progression (planner_2x, clean060_pre, A_060_3_x0_step0, A_060_3_x0_step1, A_060_3)
        prog_ids = ("planner_2x", "clean060_pre", "A_060_3_x0_step0", "A_060_3_x0_step1", "A_060_3")
        prog = [next(x for x in out_rows if x["id"] == pid) for pid in prog_ids if any(x["id"] == pid for x in out_rows)]
        if len(prog) >= 3:
            items = [(x["id"], Path(x["file"]), (4096, 4096) if x["id"] == "planner_2x" else None, f"s8={x['metrics']['sign']['s8']} s4={x['metrics']['sign']['s4']} ux8={x['metrics']['sign']['ux8']}") for x in prog]
            make_sheet(items, C6P1 / "c6_p1_onset.jpg", "c6_p1_onset.jpg", "Cycle-6 P1: Echo onset trace (planner 2x -> clean060 pre -> x0 step0 -> x0 step1 -> final A_060_3)")

    if which in ("p2", "all") and (C6P2 / "results.jsonl").exists():
        (C6P2 / "metrics.json").write_text(json.dumps(out_rows, indent=2), "utf-8")
        cmp_ids = ("A_060_3", "B_060_5", "E_pece_final_060", "F_pece_full_060", "D_075_5")
        cmp_rows = [next(x for x in out_rows if x["id"] == pid) for pid in cmp_ids if any(x["id"] == pid for x in out_rows)]
        if cmp_rows:
            items = [(x["id"], Path(x["file"]), None, f"s={x.get('sample_s', 0):.1f}s gt8={x['metrics']['grid_gt8']} s8={x['metrics']['sign']['s8']}") for x in cmp_rows]
            make_sheet(items, C6P2 / "c6_p2_pece.jpg", "c6_p2_pece.jpg", "Cycle-6 P2: Euler 0.60/0.75 vs Krea2_HDR_25LoRAs SA-PECE 0.60 (1:1 HARBOR + tower/cables)")


if __name__ == "__main__":
    run_eval(sys.argv[1] if len(sys.argv) > 1 else "all")
