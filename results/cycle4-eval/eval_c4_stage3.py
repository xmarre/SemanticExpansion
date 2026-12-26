"""Metrics + high-res crop sheets for Cycle-4 Stage 3 (non-square 2496x1664, steps=12, U=3.0)."""
import json, pathlib, sys
import numpy as np
from PIL import Image, ImageDraw

SE_2048 = pathlib.Path('/home/toor/semantic-expansion-runs/se-pr5/results/scale-locked-2048')
sys.path.insert(0, str(SE_2048))
import grid_measure as gm

S3 = pathlib.Path('/home/toor/semantic-expansion-runs/cycle4-eval/stage3_nonsq')
ART = pathlib.Path('/mnt/c/Users/marre/.gemini/antigravity/brain/3b41a441-36f9-4898-9617-be946cabab3a')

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
    ex8 = [float(P[d][16] / np.sqrt(P[d][14] * P[d][18])) for d in (0, 1)]
    # Aspect-preserving downscale to 1248x832 (half-res, matching 2496x1664)
    a_half = np.asarray(im.resize((1248, 832), Image.LANCZOS), np.float32)
    g_half = float(edge_map(a_half).mean())
    lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
    out = {
        "grid_gt8": round(float((T[:, 3] > 8).mean()), 4),
        "grid_gt15": round(float((T[:, 3] > 15).mean()), 4),
        "ex8_x": round(ex8[0], 3), "ex8_y": round(ex8[1], 3),
        "lap_std": round(float(lap.std()), 2),
        "grad_half": round(g_half, 2),
    }
    # Vertical split (TOP half vs BOT half) to detect patterned lower-half / water bias
    h_mid = im.height // 2
    t_top = R[(R[:, 4] > 0.02) & (R[:, 0] < h_mid)]
    t_bot = R[(R[:, 4] > 0.02) & (R[:, 0] >= h_mid)]
    if len(t_top): out["top_gt8"] = round(float((t_top[:, 3] > 8).mean()), 4)
    if len(t_bot): out["bot_gt8"] = round(float((t_bot[:, 3] > 8).mean()), 4)
    if planner_path and planner_path.exists():
        pm = Image.open(planner_path).convert('L').resize((1248, 832), Image.LANCZOS)
        p_half = np.asarray(pm, np.float32)
        out["plan_corr"] = round(float(np.corrcoef(a_half.ravel(), p_half.ravel())[0, 1]), 4)
        out["plan_edge_corr"] = round(float(np.corrcoef(edge_map(a_half).ravel(), edge_map(p_half).ravel())[0, 1]), 4)
    return out

rows = [json.loads(l) for l in (S3 / 'stage3_nonsq.jsonl').read_text().splitlines() if l.strip()]
results = []
print(f"{'ID':22s} {'s':>5s} {'grid>8':>7s} {'gt15':>6s} {'top>8':>6s} {'bot>8':>6s} {'ex8(x,y)':>12s} {'lap':>6s} {'gHalf':>5s} {'pCorr':>6s} {'eCorr':>6s}")
for r in rows:
    pp = S3 / f"planner_{r['scene']}_d{r['seed']}_{int(round(r['planner_mp']*100))}.png"
    m = metrics(pathlib.Path(r['file']), pp)
    rec = {**r, **m}
    results.append(rec)
    print(f"{r['id']:22s} {r['seconds']:5.1f} {m['grid_gt8']:7.4f} {m['grid_gt15']:6.4f} {m.get('top_gt8',0):6.4f} {m.get('bot_gt8',0):6.4f} ({m['ex8_x']:4.2f},{m['ex8_y']:4.2f}) {m['lap_std']:6.2f} {m['grad_half']:5.2f} {m.get('plan_corr',0):6.3f} {m.get('plan_edge_corr',0):6.3f}")

(S3 / 'metrics.json').write_text(json.dumps(results, indent=2), 'utf-8')

# Build 2 crisp crop sheets (sB bridge, sP duo portrait), 4 cols x 2 seeds x (full + 2 1:1 320px crops)
by_id = {r['id']: r['file'] for r in results}
def build_sheet(sk, header, crops, out_name):
    cols = ["coup_44", "indep_44", "066_33", "142mp_1stg"]
    tw, th = 420, 280
    cw = 360
    lbl_h, hdr_h = 26, 28
    row_h = lbl_h + th + len(crops) * cw
    sheet = Image.new("RGB", (4 * tw, hdr_h + 2 * row_h), (24, 24, 24))
    dr = ImageDraw.Draw(sheet)
    dr.text((8, 6), header, fill=(245, 245, 245))
    for si, seed in enumerate((3301, 3302)):
        ry = hdr_h + si * row_h
        for ci, arm in enumerate(cols):
            jid = f"{sk}_d{seed}_{arm}"
            if jid not in by_id: continue
            im = Image.open(by_id[jid]).convert("RGB")
            x = ci * tw
            m = next(r for r in results if r["id"] == jid)
            dr.text((x + 6, ry + 5), f"d{seed} {arm} | >8={m['grid_gt8']:.3f} g={m['grad_half']:.1f} {m['seconds']:.1f}s", fill=(235, 235, 235))
            sheet.paste(im.resize((tw, th), Image.LANCZOS), (x, ry + lbl_h))
            for ki, box in enumerate(crops):
                c = im.crop(box).resize((cw, cw), Image.NEAREST)
                sheet.paste(c, (x + (tw - cw) // 2, ry + lbl_h + th + ki * cw))
    out_p = S3 / out_name
    sheet.save(out_p, quality=92)
    sheet.save(ART / out_name, quality=92)
    print("Saved", out_p)

build_sheet("sB", "Cycle-4 Stage 3 sB (2496x1664, 3:2, steps=12, U=3.0) — full + 1:1 center-upper cables/tower + 1:1 mid-right sign/water",
            [(880, 260, 1240, 620), (1400, 760, 1760, 1120)], "c4_s3_sB.jpg")
build_sheet("sP", "Cycle-4 Stage 3 sP (2496x1664, 3:2, steps=12, U=3.0) — full + 1:1 left face/glasses/mullions + 1:1 right face/hair",
            [(640, 280, 1000, 640), (1380, 280, 1740, 640)], "c4_s3_sP.jpg")
