"""Metrics + native 1:1 crop sheets for Cycle-5 4096x4096 images (sB probe + lock=0.75 + sP)."""
import os
import json, pathlib, sys
import numpy as np
from PIL import Image, ImageDraw

SE_2048 = pathlib.Path(os.path.expanduser('~/semantic-expansion-runs/se-pr5/results/scale-locked-2048'))
sys.path.insert(0, str(SE_2048))
import grid_measure as gm

ART = pathlib.Path(os.environ.get('SE_ARTIFACTS', 'artifacts'))


def edge_map(arr_gray: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(arr_gray); gy = np.zeros_like(arr_gray)
    gx[:, 1:-1] = (arr_gray[:, 2:] - arr_gray[:, :-2]) * 0.5
    gy[1:-1, :] = (arr_gray[2:, :] - arr_gray[:-2, :]) * 0.5
    return np.hypot(gx, gy)


def measure_rows(rows: list[dict], title: str) -> list[dict]:
    out = []
    print(f"\n=== {title} ===")
    print(f"{'ID':28s} {'samp':>5s} {'dec':>4s} {'peakMB':>11s} {'grid>8':>7s} {'gt15':>6s} {'ex8(x,y)':>12s} {'lap':>6s} {'g2k':>5s} {'pCorr':>6s} {'rel':>6s}")
    for r in rows:
        im = Image.open(r['file']).convert('L')
        P, R = gm.run(r['file'])
        T = R[R[:, 4] > 0.02]
        a = np.asarray(im, np.float32)
        ex8 = [float(P[d][16] / np.sqrt(P[d][14] * P[d][18])) for d in (0, 1)]
        a2k = np.asarray(im.resize((2048, 2048), Image.LANCZOS), np.float32)
        g2k = float(edge_map(a2k).mean())
        lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
        if r.get('planner_file'):
            pm = Image.open(r['planner_file']).convert('L').resize((2048, 2048), Image.LANCZOS)
            pcorr = round(float(np.corrcoef(a2k.ravel(), np.asarray(pm, np.float32).ravel())[0, 1]), 4)
        else:
            pcorr = None
        m = {
            "grid_gt8": round(float((T[:, 3] > 8).mean()), 4),
            "grid_gt15": round(float((T[:, 3] > 15).mean()), 4),
            "ex8_x": round(ex8[0], 3), "ex8_y": round(ex8[1], 3),
            "lap_std": round(float(lap.std()), 2), "grad_2k": round(g2k, 2),
            "plan_corr_own": pcorr,
        }
        rel = r.get("release_sigma")
        rel_s = f"{rel:6.3f}" if isinstance(rel, (int, float)) else "   n/a"
        pc_s = f"{pcorr:6.3f}" if pcorr is not None else "   n/a"
        out.append({**r, **m})
        print(f"{r['id']:28s} {r['sample_s']:5.1f} {r['decode_s']:4.1f} {r['peak_alloc_mb']:5.0f}/{r['peak_res_mb']:5.0f} {m['grid_gt8']:7.4f} {m['grid_gt15']:6.4f} ({m['ex8_x']:4.2f},{m['ex8_y']:4.2f}) {m['lap_std']:6.2f} {m['grad_2k']:5.2f} {pc_s} {rel_s}")
    return out


def save_sheet(out: list[dict], out_path: pathlib.Path, out_jpg: str, crops: list[tuple[str, tuple[int, int, int, int]]], title: str):
    if not out:
        return
    tw, cw, pad = 512, 512, 34
    sheet = Image.new("RGB", (len(out) * tw, 28 + pad + (1 + len(crops)) * cw), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    dr.text((8, 6), title, fill=(245, 245, 245))
    for ci, m in enumerate(out):
        x = ci * tw
        im = Image.open(m['file']).convert('RGB')
        dr.text((x + 6, 32), f"{m['id']} | {m['sample_s']:.1f}s | >8={m['grid_gt8']:.4f} g2k={m['grad_2k']:.2f}", fill=(240, 240, 240))
        sheet.paste(im.resize((tw, tw), Image.LANCZOS), (x, 28 + pad))
        for ri, (lbl, box) in enumerate(crops):
            sheet.paste(im.crop(box), (x, 28 + pad + tw + ri * cw))
            if ci == 0:
                dr.rectangle([4, 28 + pad + tw + ri * cw + 4, 170, 28 + pad + tw + ri * cw + 22], fill=(0, 0, 0))
                dr.text((8, 28 + pad + tw + ri * cw + 7), lbl, fill=(255, 240, 120))
    sheet.save(out_path, quality=92)
    sheet.save(ART / out_jpg, quality=92)
    print("Saved", out_path)


probe_dir = pathlib.Path(os.path.expanduser('~/semantic-expansion-runs/cycle5-eval/p3_4096_probe'))
sp_dir = pathlib.Path(os.path.expanduser('~/semantic-expansion-runs/cycle5-eval/p3_4096_sP'))

sb_rows = []
if (probe_dir / 'probe.jsonl').exists():
    sb_rows += [json.loads(l) for l in (probe_dir / 'probe.jsonl').read_text("utf-8").splitlines() if l.strip()]

sp_plus_rows = []
if (sp_dir / 'sP_plus.jsonl').exists():
    sp_plus_rows = [json.loads(l) for l in (sp_dir / 'sP_plus.jsonl').read_text("utf-8").splitlines() if l.strip()]

sb_lock075 = [r for r in sp_plus_rows if r['id'].startswith('sB4k_')]
sp_rows = [r for r in sp_plus_rows if r['id'].startswith('sP4k_')]

# Measure sB baseline (if probe exists) + lock=0.75 comparison sheet
if sb_rows:
    sb_out = measure_rows(sb_rows, 'Cycle-5 4096x4096 sB probe (lock=0.60)')
    (probe_dir / 'metrics.json').write_text(json.dumps(sb_out, indent=2), "utf-8")
    save_sheet(
        sb_out, probe_dir / 'c5_4k_sB.jpg', 'c5_4k_sB.jpg',
        [('cables/tower', (1600, 900, 2112, 1412)), ('horizon/hills', (2400, 1750, 2912, 2262)), ('sign/water', (2800, 1900, 3312, 2412))],
        'Cycle-5 4096x4096 sB (steps=12, pmp=3.5, U=4, lock=0.60, euler) — full + 1:1 512px crops',
    )
    if sb_lock075:
        sb_l_out = measure_rows(sb_lock075, 'Cycle-5 4096x4096 sB lock=0.75 control')
        comb = [m for m in sb_out if m['id'] in ('sB4k_d5501_B_indep', 'sB4k_d5501_C_sa2048')] + sb_l_out
        save_sheet(
            comb, sp_dir / 'c5_4k_sB_lock075.jpg', 'c5_4k_sB_lock075.jpg',
            [('cables/tower', (1600, 900, 2112, 1412)), ('horizon/hills', (2400, 1750, 2912, 2262)), ('sign/water', (2800, 1900, 3312, 2412))],
            'Cycle-5 4096x4096 sB: B_indep vs C_sa2048 (lock=0.60) vs C_sa2048_lock075 (1:1 512px crops)',
        )
        (sp_dir / 'metrics_sB_lock075.json').write_text(json.dumps(sb_l_out, indent=2), "utf-8")

if sp_rows:
    sp_out = measure_rows(sp_rows, 'Cycle-5 4096x4096 sP (lock=0.60)')
    (sp_dir / 'metrics_sP.json').write_text(json.dumps(sp_out, indent=2), "utf-8")
    save_sheet(
        sp_out, sp_dir / 'c5_4k_sP.jpg', 'c5_4k_sP.jpg',
        [('glasses/mullions', (1050, 750, 1562, 1262)), ('right hair', (2250, 800, 2762, 1312)), ('coats/horizon', (1700, 1600, 2212, 2112))],
        'Cycle-5 4096x4096 sP (steps=12, pmp=3.5, U=4, lock=0.60, euler) — full + 1:1 512px crops',
    )
