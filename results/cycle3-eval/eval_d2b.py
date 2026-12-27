import os
import json, pathlib, sys
import numpy as np
from PIL import Image, ImageDraw
SE_2048 = pathlib.Path(os.path.expanduser('~/semantic-expansion-runs/se-pr5/results/scale-locked-2048'))
sys.path.insert(0, str(SE_2048))
import grid_measure as gm
C_DIR = pathlib.Path(os.path.expanduser('~/semantic-expansion-runs/cycle3-eval/stage_c'))
D2B = pathlib.Path(os.path.expanduser('~/semantic-expansion-runs/cycle3-eval/stage_d2b'))
OLD_ANCH = pathlib.Path(os.path.expanduser('~/semantic-expansion-runs/pr35-hardening/out/anchored/images'))
ART = pathlib.Path(os.environ.get('SE_ARTIFACTS', 'artifacts'))

def edge_map(a):
    gx = np.zeros_like(a); gy = np.zeros_like(a)
    gx[:, 1:-1] = (a[:, 2:] - a[:, :-2]) * 0.5
    gy[1:-1, :] = (a[2:, :] - a[:-2, :]) * 0.5
    return np.hypot(gx, gy)

def meas(fp, pp):
    P, R = gm.run(str(fp))
    T = R[R[:, 4] > 0.02]
    top = T[T[:, 1] < 960]
    im = Image.open(fp).convert('L')
    a = np.asarray(im, np.float32)
    a1k = np.asarray(im.resize((1024, 1024), Image.LANCZOS), np.float32)
    lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
    out = dict(all8=round(float((T[:,3]>8).mean()), 4), top8=round(float((top[:,3]>8).mean()), 4) if len(top) else 0.0,
               lap=round(float(lap.std()), 2), g1k=round(float(edge_map(a1k).mean()), 2))
    if pp and pp.exists():
        p1k = np.asarray(Image.open(pp).convert('L').resize((1024, 1024), Image.LANCZOS), np.float32)
        out['pCorr'] = round(float(np.corrcoef(a1k.ravel(), p1k.ravel())[0,1]), 4)
        out['eCorr'] = round(float(np.corrcoef(edge_map(a1k).ravel(), edge_map(p1k).ravel())[0,1]), 4)
    return out

rows = [json.loads(l) for l in (D2B / 'd2b.jsonl').read_text().splitlines() if l.strip()]
print("=== D2b: 1.05 MP SINGLE-STAGE (1024->2048), 12 STEPS, LOCK=0.60 (release ~0.513) ===")
for r in rows:
    sk, sd = r['scene'], r['seed']
    pp = C_DIR / f"planner_{sk}_d{sd}_105.png"
    if not pp.exists() and sk == 's0' and sd == 2201:
        pp = OLD_ANCH / 'large6-planner.png'
    m = meas(pathlib.Path(r['file']), pp)
    print(f"  {r['id']:24s} {r['seconds']:5.2f}s all>8={m['all8']:.4f} top>8={m['top8']:.4f} lap={m['lap']:5.2f} g1k={m['g1k']:5.2f} pCorr={m.get('pCorr',0):.4f} eCorr={m.get('eCorr',0):.4f}")

# Side-by-side crops: 1.05MP 12s 0.60 vs 1.0MP indep 4+4 (8s 0.60) vs 1.0MP 0.66 3+3
pairs = [
    ("s0 d2202 1.05MP 12s", D2B / "s0_d2202_105mp_12s_060.png"),
    ("s0 d2202 indep 4+4", C_DIR / "s0_d2202_indep_44.png"),
    ("s0 d2202 0.66 3+3", C_DIR / "s0_d2202_066_33.png"),
    ("sG d2202 1.05MP 12s", D2B / "sG_d2202_105mp_12s_060.png"),
    ("sG d2202 indep 4+4", C_DIR / "sG_d2202_indep_44.png"),
    ("sG d2202 0.66 3+3", C_DIR / "sG_d2202_066_33.png"),
]
tw, lh = 320, 26
sh = Image.new('RGB', (6 * tw, lh + 3 * tw), (255, 255, 255))
dr = ImageDraw.Draw(sh)
for col, (lbl, fp) in enumerate(pairs):
    im = Image.open(fp).convert('RGB')
    x = col * tw
    dr.text((x + 6, 5), lbl, fill=(0, 0, 0))
    sh.paste(im.resize((tw, tw), Image.LANCZOS), (x, lh))
    box1 = (1440, 460, 1760, 780) if lbl.startswith("s0") else (860, 260, 1180, 580)
    box2 = (420, 420, 740, 740) if lbl.startswith("s0") else (240, 480, 560, 800)
    sh.paste(im.crop(box1).resize((tw, tw), Image.NEAREST), (x, lh + tw))
    sh.paste(im.crop(box2).resize((tw, tw), Image.NEAREST), (x, lh + 2 * tw))
sh.save(ART / 'sl2048_d2b_vs_indep44.jpg', quality=92)
print("Saved sl2048_d2b_vs_indep44.jpg")
