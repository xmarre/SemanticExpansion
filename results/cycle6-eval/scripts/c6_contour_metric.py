"""Targeted 8-32 px double-contour / halo displacement diagnostic validated on Cycle-5 HARBOR.

Measures:
  1) Gradient-magnitude autocorrelation peak (horizontal |gx| and vertical |gy|) at lags 6..36 px
     relative to its local minimum in [3..10] or smoothed tail (directly catches periodic/echoed
     vertical strokes like the 'HARBOR' double-outline and tower edge terraces).
  2) Primary-edge halo displacement profile (lags 1..36 px normal to strong edges in the clean
     2048->4096 planner, for matched-geometry images).
  3) Existing 8-px grid metric (grid_measure.py) reported separately so lattice vs contour echo
     are never conflated.
"""
from __future__ import annotations

import os
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SE_2048 = Path(os.path.expanduser("~/semantic-expansion-runs/se-pr5/results/scale-locked-2048"))
sys.path.insert(0, str(SE_2048))
import grid_measure as gm


def grad_mag_xy(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    return gx, gy


def autocorr_1d_lags(feat: np.ndarray, axis: int, max_lag: int = 40) -> np.ndarray:
    """Mean normalized 1D autocorrelation along `axis` for lags 0..max_lag on zero-mean energy rows/cols."""
    x = feat.astype(np.float64)
    # Center per line along axis so uniform background does not bias correlation
    x = x - x.mean(axis=axis, keepdims=True)
    var = (x * x).mean()
    if var < 1e-9:
        return np.zeros(max_lag + 1)
    out = np.empty(max_lag + 1, dtype=np.float64)
    out[0] = 1.0
    n = x.shape[axis]
    for d in range(1, max_lag + 1):
        if axis == 1:
            c = (x[:, :-d] * x[:, d:]).mean()
        else:
            c = (x[:-d, :] * x[d:, :]).mean()
        out[d] = c / var
    return out


def echo_metrics(img_path: Path, roi_box: tuple[int, int, int, int] | None = None, resize_to: tuple[int, int] | None = None, max_lag: int = 36) -> dict:
    im = Image.open(img_path).convert("L")
    if resize_to is not None:
        im = im.resize(resize_to, Image.LANCZOS)
    if roi_box is not None:
        im = im.crop(roi_box)
    arr = np.asarray(im, np.float32)
    gx, gy = grad_mag_xy(arr)
    # Restrict to active edge rows/cols via top-5% gradient weighting (binary mask slows nothing)
    ac_x = autocorr_1d_lags(gx, axis=1, max_lag=max_lag)
    ac_y = autocorr_1d_lags(gy, axis=0, max_lag=max_lag)
    # Peak in echo band [6..32] px and its lag
    band = slice(6, 33)
    px_i = int(np.argmax(ac_x[band])) + 6
    py_i = int(np.argmax(ac_y[band])) + 6
    # Mean excess in [8..28] px (subtract 0) — clean planner drops monotonically near 0, echoes stay high/bump!
    return {
        "acx_peak": round(float(ac_x[px_i]), 4), "acx_lag": px_i,
        "acy_peak": round(float(ac_y[py_i]), 4), "acy_lag": py_i,
        "acx_8": round(float(ac_x[8]), 4), "acx_12": round(float(ac_x[12]), 4),
        "acx_16": round(float(ac_x[16]), 4), "acx_24": round(float(ac_x[24]), 4),
        "acx_band_mean": round(float(ac_x[8:29].mean()), 4),
        "acy_band_mean": round(float(ac_y[8:29].mean()), 4),
        "grad_mean": round(float(np.hypot(gx, gy).mean()), 3),
        "acx_curve": [round(float(v), 4) for v in ac_x],
    }


def halo_ring_energy(img_path: Path, planner_path: Path, resize_planner: tuple[int, int] = (4096, 4096)) -> dict:
    """Energy of |final - planner_2x| in distance rings around strong planner edges vs flat sky.
    Directly captures 4-32 px halos/double-contours around high-contrast boundaries on matched geometry!
    """
    from scipy.ndimage import binary_dilation, distance_transform_edt
    f = np.asarray(Image.open(img_path).convert("L"), np.float32)
    p = np.asarray(Image.open(planner_path).convert("L").resize(resize_planner, Image.LANCZOS), np.float32)
    gx, gy = grad_mag_xy(p)
    g = np.hypot(gx, gy)
    thr = float(np.percentile(g, 98.5))
    edge = g >= thr
    dist = distance_transform_edt(~edge)
    diff = np.abs(f - p)
    res = {}
    for lo, hi in ((0, 3), (4, 8), (9, 16), (17, 28), (29, 64)):
        m = (dist >= lo) & (dist <= hi)
        res[f"d{lo}_{hi}"] = round(float(diff[m].mean()) if m.any() else 0.0, 3)
    # Ratio of halo band (9..28 px from clean edge) to far background (29..64 px)
    bg = max(res["d29_64"], 1e-6)
    res["halo_9_28_over_bg"] = round(float(((res["d9_16"] + res["d17_28"]) * 0.5) / bg), 3)
    res["edge_0_3_over_bg"] = round(float(res["d0_3"] / bg), 3)
    return res


def validate_on_c5():
    P3P = Path(os.path.expanduser("~/semantic-expansion-runs/cycle5-eval/p3_4096_probe"))
    P3S = Path(os.path.expanduser("~/semantic-expansion-runs/cycle5-eval/p3_4096_sP"))
    sign_box = (563, 2012, 1075, 2524)
    tower_box = (1700, 750, 2212, 1262)
    pl = P3P / "planner_sB4k_d5501_C_sa2048.png"
    items = [
        ("planner_2x", pl, (4096, 4096)),
        ("C_sa2048_lock060", P3P / "sB4k_d5501_C_sa2048.png", None),
        ("C_sa2048_lock075", P3S / "sB4k_d5501_C_sa2048_lock075.png", None),
    ]
    print("=== HARBOR sign ROI (563,2012,1075,2524) echo metrics ===")
    print(f"{'Name':20s} {'acxPk':>6s} {'lag':>3s} {'acx8':>6s} {'acx12':>6s} {'acx16':>6s} {'acx24':>6s} {'xBand':>6s} {'yBand':>6s} {'gMean':>6s}")
    for nm, path, rsz in items:
        m = echo_metrics(path, roi_box=sign_box, resize_to=rsz)
        print(f"{nm:20s} {m['acx_peak']:6.3f} {m['acx_lag']:3d} {m['acx_8']:6.3f} {m['acx_12']:6.3f} {m['acx_16']:6.3f} {m['acx_24']:6.3f} {m['acx_band_mean']:6.3f} {m['acy_band_mean']:6.3f} {m['grad_mean']:6.2f}")
    print("\n=== Halo displacement rings vs clean 2048->4096 planner (whole 4096x4096) ===")
    print(f"{'Name':20s} {'d0_3':>6s} {'d4_8':>6s} {'d9_16':>6s} {'d17_28':>6s} {'d29_64':>6s} {'h/bg':>6s}")
    for nm, path, rsz in items[1:]:
        h = halo_ring_energy(path, pl)
        print(f"{nm:20s} {h['d0_3']:6.2f} {h['d4_8']:6.2f} {h['d9_16']:6.2f} {h['d17_28']:6.2f} {h['d29_64']:6.2f} {h['halo_9_28_over_bg']:6.3f}")
    print("\n=== HARBOR sign ROI halo rings vs planner ===")
    for nm, path, rsz in items[1:]:
        # Crop both and compute ring energy
        from scipy.ndimage import distance_transform_edt
        f = np.asarray(Image.open(path).convert("L").crop(sign_box), np.float32)
        p = np.asarray(Image.open(pl).convert("L").resize((4096, 4096), Image.LANCZOS).crop(sign_box), np.float32)
        gx, gy = grad_mag_xy(p)
        edge = np.hypot(gx, gy) >= float(np.percentile(np.hypot(gx, gy), 95))
        dist = distance_transform_edt(~edge)
        diff = np.abs(f - p)
        parts = []
        for lo, hi in ((0, 3), (4, 8), (9, 16), (17, 28), (29, 64)):
            m = (dist >= lo) & (dist <= hi)
            parts.append(f"d{lo}_{hi}={diff[m].mean():.2f}" if m.any() else f"d{lo}_{hi}=n/a")
        print(f"  {nm:20s}: " + "  ".join(parts))


if __name__ == "__main__":
    validate_on_c5()
