"""Exact stage-aware planner-sizing analysis across ALL 27 real user workflows!"""
import os
import json, math, pathlib

wf_dir = pathlib.Path(os.path.expanduser('~/ComfyUI/user/default/workflows'))
AR_MAP = {
    '1:1 (Square)': (1, 1),
    '3:2 (Photo)': (3, 2),
    '2:3 (Portrait Photo)': (2, 3),
    '16:9 (Widescreen)': (16, 9),
    '9:16 (Vertical)': (9, 16),
}

def target_wh(ar_str, mp_bin, mult=16):
    wr, hr = AR_MAP.get(ar_str, (1, 1))
    sc = math.sqrt(mp_bin * 1024 * 1024 / (wr * hr))
    w = max(mult, int(round(sc * wr / mult)) * mult)
    h = max(mult, int(round(sc * hr / mult)) * mult)
    return w, h

def lat_hw(w, h, pmp, mult=2):
    aspect = w / h
    ht = math.sqrt(max(pmp, 0.01) * 1_000_000.0 / aspect)
    wt = ht * aspect
    return (int(round(round(ht / 8.0) / mult) * mult), int(round(round(wt / 8.0) / mult) * mult))

def stage_plan(w, h, pmp, max_u):
    hl, wl = lat_hw(w, h, pmp)
    p_area = hl * wl * 64.0
    t_area = float(w * h)
    ratio = t_area / p_area
    if ratio <= 1.0:
        return (wl * 8, hl * 8), [], ratio
    n = max(1, math.ceil(math.log(ratio) / math.log(max_u) - 1e-9))
    mids = []
    for i in range(1, n):
        m_mp = p_area * (ratio ** (i / n)) / 1_000_000.0
        mh, mw = lat_hw(w, h, m_mp)
        mids.append((mw * 8, mh * 8))
    return (wl * 8, hl * 8), mids, ratio

def est_cost(planner_wh, mids_wh, target_wh_, steps=12, lock=0.6):
    # Relative DiT compute cost proxy: pixels * steps * (1 + 0.25 * pixels/4e6 for mild attn growth)
    # Planner runs full `steps`, each later stage runs `(1 - lock) * steps` approx (release ~0.51..0.61 -> ~4..5 steps)
    ref_steps = max(2, round(steps * (1.0 - lock)))
    def c(wh, st):
        px = wh[0] * wh[1] / 1e6
        return st * px * (1.0 + 0.03 * px)
    tot = c(planner_wh, steps)
    for m in mids_wh:
        tot += c(m, ref_steps)
    tot += c(target_wh_, ref_steps)
    return tot

print(f"{'Workflow':44s} {'Target':>10s} {'pmp':>4s} {'U':>2s} {'Planner':>10s} {'Mids':>11s} {'r':>5s} {'N':>2s} | {'Min 1-fewer-stage (area+%, cost delta)'}")
seen_cfg = set()
for p in sorted(wf_dir.glob('*.json')):
    if any(x in p.name for x in ('MiniMax', 'minimax', 'maekar', 'working', 'dickon', 'SeedVR2', 'image_')):
        continue
    try:
        d = json.loads(p.read_text('utf-8'))
    except Exception:
        continue
    rs = next((n for n in d.get('nodes', []) if isinstance(n, dict) and n.get('type') == 'ScaleLockedResolutionSelector'), None)
    fn = next((n for n in d.get('nodes', []) if isinstance(n, dict) and 'Krea2TurboFlowAlignedRegenerate' in str(n.get('type', ''))), None)
    if not rs or not fn:
        continue
    ar, mp_b, mult = rs['widgets_values'][:3]
    wv = fn['widgets_values']
    pmp, steps, lock, max_u = float(wv[2]), int(wv[5]), float(wv[6]), float(wv[7])
    w, h = target_wh(ar, float(mp_b), int(mult))
    pw, mids, r = stage_plan(w, h, pmp, max_u)
    n_stg = len(mids) + 1
    cfg_key = (w, h, round(pmp, 2), max_u, round(lock, 2))
    if cfg_key in seen_cfg:
        continue
    seen_cfg.add(cfg_key)
    cur_cost = est_cost(pw, mids, (w, h), steps, lock)
    best = "already 1 stage" if n_stg <= 1 else "needs >+50% area"
    if n_stg > 1:
        for i in range(1, 200):
            tp = pmp + 0.02 * i
            tpw, tmids, tr = stage_plan(w, h, tp, max_u)
            if len(tmids) + 1 < n_stg:
                inc = (tpw[0] * tpw[1] / (pw[0] * pw[1]) - 1.0) * 100.0
                new_cost = est_cost(tpw, tmids, (w, h), steps, lock)
                cdelta = (new_cost / cur_cost - 1.0) * 100.0
                if inc <= 50.0:
                    best = f"{tpw[0]}x{tpw[1]} (mp~{tp:.2f}, +{inc:.1f}%, r={tr:.2f}, cost {cdelta:+.1f}%)"
                break
    mid_s = ",".join(f"{a}x{b}" for a, b in mids) or "-"
    print(f"{p.name[:44]:44s} {f'{w}x{h}':>10s} {pmp:4.1f} {max_u:2.0f} {f'{pw[0]}x{pw[1]}':>10s} {mid_s:>11s} {r:5.2f} {n_stg:2d} | {best}")

print("\n=== NOISE GROUP UNIFORMITY CHECK (2048x2048, 2496x1664, 1664x2496, 4096x4096) ===")
def g_hist(pw, ph, tw, th):
    import numpy as np
    sph, spw, tph, tpw = ph // 16, pw // 16, th // 16, tw // 16
    by = (np.arange(sph + 1) * tph + sph - 1) // sph
    bx = (np.arange(spw + 1) * tpw + spw - 1) // spw
    cy, cx = by[1:] - by[:-1], bx[1:] - bx[:-1]
    gc = cy[:, None] * cx[None, :]
    oy, ox = np.arange(tph) * sph // tph, np.arange(tpw) * spw // tpw
    v, c = np.unique(gc[oy[:, None], ox[None, :]], return_counts=True)
    return dict(zip(v.tolist(), (c / c.sum()).round(3).tolist()))
for name, (pw, ph), (tw, th) in [
    ("4K sq 3.5MP (1872->4096, 1st mid)", (1872, 1872), (2768, 2768)),
    ("4K sq 3.5MP (2nd mid->4096)", (2768, 2768), (4096, 4096)),
    ("4K sq 4.0MP (2000->2864)", (2000, 2000), (2864, 2864)),
    ("4K sq 4.15MP (2048->4096, 1 stg)", (2048, 2048), (4096, 4096)),
    ("20MP 3:2 1.3MP (1408x928->2496x1664)", (1408, 928), (2496, 1664)),
    ("20MP 3:2 1.42MP (1456x960->2496x1664)", (1456, 960), (2496, 1664)),
]:
    print(f"  {name:40s}: {g_hist(pw, ph, tw, th)}")
