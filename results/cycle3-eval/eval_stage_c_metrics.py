"""Compute grid, sharpness, planner-alignment/ghosting metrics and comparison crop sheets for Stage C."""
import os
import json, pathlib, sys
import numpy as np
from PIL import Image, ImageDraw

SE_2048 = pathlib.Path(os.path.expanduser('~/semantic-expansion-runs/se-pr5/results/scale-locked-2048'))
sys.path.insert(0, str(SE_2048))
import grid_measure as gm

C_DIR = pathlib.Path(os.path.expanduser('~/semantic-expansion-runs/cycle3-eval/stage_c'))
OLD_ANCH = pathlib.Path(os.path.expanduser('~/semantic-expansion-runs/pr35-hardening/out/anchored/images'))
OLD_IMG = pathlib.Path(os.path.expanduser('~/semantic-expansion-runs/pr35-hardening/out/images'))
ART = pathlib.Path(os.environ.get('SE_ARTIFACTS', 'artifacts'))

def edge_map(arr_gray: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(arr_gray)
    gy = np.zeros_like(arr_gray)
    gx[:, 1:-1] = (arr_gray[:, 2:] - arr_gray[:, :-2]) * 0.5
    gy[1:-1, :] = (arr_gray[2:, :] - arr_gray[:-2, :]) * 0.5
    return np.hypot(gx, gy)

def metrics(img_path: pathlib.Path, planner_path: pathlib.Path | None):
    P, R = gm.run(str(img_path))
    T = R[R[:, 4] > 0.02]
    im = Image.open(img_path).convert('L')
    a = np.asarray(im, np.float32)
    # 8px excess ratio & share of windows >8, >15
    ex8 = [float(P[d][16] / np.sqrt(P[d][14] * P[d][18])) for d in (0, 1)]
    # Band-limited sharpness excluding 8px spike: downscale to 1024 and measure gradient RMS
    a1k = np.asarray(im.resize((1024, 1024), Image.LANCZOS), np.float32)
    g1k = float(edge_map(a1k).mean())
    lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
    out = {
        "grid_gt8": round(float((T[:, 3] > 8).mean()), 4),
        "grid_gt15": round(float((T[:, 3] > 15).mean()), 4),
        "ex8_x": round(ex8[0], 3), "ex8_y": round(ex8[1], 3),
        "lap_std": round(float(lap.std()), 2),
        "grad_1k": round(g1k, 2),
    }
    if planner_path and planner_path.exists():
        pm = Image.open(planner_path).convert('L').resize((1024, 1024), Image.LANCZOS)
        p1k = np.asarray(pm, np.float32)
        corr = float(np.corrcoef(a1k.ravel(), p1k.ravel())[0, 1])
        ecorr = float(np.corrcoef(edge_map(a1k).ravel(), edge_map(p1k).ravel())[0, 1])
        out["plan_corr"] = round(corr, 4)
        out["plan_edge_corr"] = round(ecorr, 4)
    return out

rows = [json.loads(l) for l in (C_DIR / 'stage_c.jsonl').read_text().splitlines() if l.strip()]
# Include reused s0 d=2201 images from pr35-hardening!
reused = [
    ("s0_d2201_coup_22_old", OLD_IMG / 's0-d1-plain-2048.png', OLD_ANCH / 'large2-planner.png', "s0", 2201, 1.00, 0.60, "coupled", 2),
    ("s0_d2201_coup_33_old", OLD_ANCH / 'large1.png', OLD_ANCH / 'large1-planner.png', "s0", 2201, 1.00, 0.60, "coupled", 3),
    ("s0_d2201_coup_44_old", OLD_ANCH / 'large2.png', OLD_ANCH / 'large2-planner.png', "s0", 2201, 1.00, 0.60, "coupled", 4),
    ("s0_d2201_indep_22_old", OLD_ANCH / 'large4.png', OLD_ANCH / 'large4-planner.png', "s0", 2201, 1.00, 0.60, "independent", 2),
    ("s0_d2201_066_33_old", OLD_ANCH / 'large3.png', OLD_ANCH / 'large3-planner.png', "s0", 2201, 1.00, 0.66, "coupled", 3),
    ("s0_d2201_105mp_2_old", OLD_ANCH / 'large6.png', OLD_ANCH / 'large6-planner.png', "s0", 2201, 1.05, 0.60, "coupled_1stg", 2),
]

results = []
print(f"{'ID':24s} {'s':>4s} {'grid>8':>7s} {'grid>15':>7s} {'ex8(x,y)':>12s} {'lap':>6s} {'g1k':>5s} {'pCorr':>6s} {'eCorr':>6s} {'nyq(x,y)':>12s}")
for rid, fp, pp, sk, sd, pmp, ls, arm, st in reused:
    if not fp.exists(): continue
    m = metrics(fp, pp)
    rec = dict(id=rid, file=str(fp), scene=sk, seed=sd, planner_mp=pmp, lock=ls, arm=arm, steps=st, seconds=None, **m)
    results.append(rec)
    print(f"{rid:24s} {'old':>4s} {m['grid_gt8']:7.4f} {m['grid_gt15']:7.4f} ({m['ex8_x']:4.2f},{m['ex8_y']:4.2f}) {m['lap_std']:6.2f} {m['grad_1k']:5.2f} {m.get('plan_corr',0):6.3f} {m.get('plan_edge_corr',0):6.3f}")

for r in rows:
    sk, sd, pmp = r['scene'], r['seed'], r['planner_mp']
    pp = C_DIR / f"planner_{sk}_d{sd}_{int(round(pmp*100))}.png"
    m = metrics(pathlib.Path(r['file']), pp)
    ls = r['lat_stats']
    rec = dict(id=r['id'], file=r['file'], scene=sk, seed=sd, planner_mp=pmp, lock=r['lock_sigma'], arm=r['restart_noise_arm'], steps=r['stage_steps'], seconds=r['seconds'], lat_stats=ls, **m)
    results.append(rec)
    print(f"{r['id']:24s} {r['seconds']:4.1f} {m['grid_gt8']:7.4f} {m['grid_gt15']:7.4f} ({m['ex8_x']:4.2f},{m['ex8_y']:4.2f}) {m['lap_std']:6.2f} {m['grad_1k']:5.2f} {m.get('plan_corr',0):6.3f} {m.get('plan_edge_corr',0):6.3f} ({ls['nyq_x_ratio']:4.2f},{ls['nyq_y_ratio']:4.2f})")

(C_DIR / 'metrics.json').write_text(json.dumps(results, indent=2))

# Build two high-res comparison crop sheets: s0 (d2201 & d2202) and sG (d2201 & d2202)
def build_sheet(title_groups, out_path, crops):
    # Each group = (header, [(label, path), ...]); rows = full + crops
    max_cols = max(len(items) for _, items in title_groups)
    tw = 320
    lbl_h = 26
    hdr_h = 30
    total_h = sum(hdr_h + (1 + len(crops)) * tw + lbl_h for _ in title_groups)
    sheet = Image.new('RGB', (max_cols * tw, total_h), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    y = 0
    for hdr, items in title_groups:
        dr.text((8, y + 6), hdr, fill=(0, 0, 0))
        y += hdr_h
        for col, (lbl, path) in enumerate(items):
            im = Image.open(path).convert('RGB')
            x = col * tw
            dr.text((x + 6, y + 4), lbl, fill=(0, 0, 0))
            sheet.paste(im.resize((tw, tw), Image.LANCZOS), (x, y + lbl_h))
            for ri, box in enumerate(crops):
                c = im.crop(box).resize((tw, tw), Image.NEAREST)
                sheet.paste(c, (x, y + lbl_h + (ri + 1) * tw))
        y += lbl_h + (1 + len(crops)) * tw
    sheet.save(out_path, quality=92)
    print("Saved", out_path)

by_id = {r['id']: r['file'] for r in results}
def pick(pairs):
    return [(lbl, by_id[k]) for lbl, k in pairs if k in by_id]

build_sheet([
    ("s0 terrace d=2201 (lock=0.60 release=0.513 unless noted) — rows: full, stone wall 1:1, face 1:1, flowers 1:1", pick([
        ("coup 2+2", "s0_d2201_coup_22_old"), ("coup 4+4", "s0_d2201_coup_44_old"),
        ("indep 2+2", "s0_d2201_indep_22_old"), ("indep 3+3", "s0_d2201_indep_33"), ("indep 4+4", "s0_d2201_indep_44"),
        ("white 2+2", "s0_d2201_white_22"), ("white 4+4", "s0_d2201_white_44"),
        ("0.66 3+3", "s0_d2201_066_33_old"), ("1.05MP 2", "s0_d2201_105mp_2_old"),
    ])),
    ("s0 terrace d=2202", pick([
        ("coup 2+2", "s0_d2202_coup_22"), ("coup 4+4", "s0_d2202_coup_44"),
        ("indep 2+2", "s0_d2202_indep_22"), ("indep 3+3", "s0_d2202_indep_33"), ("indep 4+4", "s0_d2202_indep_44"),
        ("0.66 3+3", "s0_d2202_066_33"), ("1.05MP 2", "s0_d2202_105mp_2"),
    ])),
], ART / 'sl2048_cycle3_s0.jpg', [(1250, 900, 1570, 1220), (1440, 460, 1760, 780), (420, 420, 740, 740)])

build_sheet([
    ("sG portrait+brick+railing d=2201 — rows: full, face/eyes 1:1, brick/iron edge 1:1, striped shirt 1:1", pick([
        ("coup 2+2", "sG_d2201_coup_22"), ("coup 4+4", "sG_d2201_coup_44"),
        ("indep 2+2", "sG_d2201_indep_22"), ("indep 3+3", "sG_d2201_indep_33"), ("indep 4+4", "sG_d2201_indep_44"),
        ("white 4+4", "sG_d2201_white_44"),
        ("0.66 3+3", "sG_d2201_066_33"), ("1.05MP 2", "sG_d2201_105mp_2"),
    ])),
    ("sG portrait+brick+railing d=2202", pick([
        ("coup 4+4", "sG_d2202_coup_44"),
        ("indep 2+2", "sG_d2202_indep_22"), ("indep 4+4", "sG_d2202_indep_44"),
        ("0.66 3+3", "sG_d2202_066_33"), ("1.05MP 2", "sG_d2202_105mp_2"),
    ])),
], ART / 'sl2048_cycle3_sG.jpg', [(860, 260, 1180, 580), (240, 480, 560, 800), (860, 1120, 1180, 1440)])
