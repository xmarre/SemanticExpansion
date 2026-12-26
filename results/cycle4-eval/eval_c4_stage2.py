"""Score Cycle-4 Stage 2 Pass-1 (+ optional Pass-2) blind image labels vs blind_key.json
and build a paired raw_anc vs rej_cm0 comparison sheet.
"""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

S2 = Path("/home/toor/semantic-expansion-runs/cycle4-eval/stage2")
WIN = Path("/mnt/c/Users/marre/.gemini/antigravity/brain/3b41a441-36f9-4898-9617-be946cabab3a/scratch")
ART = Path("/mnt/c/Users/marre/.gemini/antigravity/brain/3b41a441-36f9-4898-9617-be946cabab3a")

key = json.loads((S2 / "blind_key.json").read_text("utf-8"))
by_bid = {r["blind_id"]: r for r in key}
la = json.loads((WIN / "c4_s2_pass1_a.json").read_text("utf-8"))
lb = json.loads((WIN / "c4_s2_pass1_b.json").read_text("utf-8"))
(S2 / "pass1_labels_a.json").write_text(json.dumps(la, indent=2), "utf-8")
(S2 / "pass1_labels_b.json").write_text(json.dumps(lb, indent=2), "utf-8")

# Inter-rater agreement
for fld in ("valid_cat", "cond_ok"):
    ag = sum(la[k][fld] == lb[k][fld] for k in by_bid)
    print(f"Inter-rater {fld} agreement: {ag}/{len(by_bid)} ({ag/len(by_bid):.3f})")

# Optional Pass 2 recognizability
p2a_f, p2b_f = WIN / "c4_s2_pass2_a.json", WIN / "c4_s2_pass2_b.json"
p2a = json.loads(p2a_f.read_text("utf-8")) if p2a_f.exists() else None
p2b = json.loads(p2b_f.read_text("utf-8")) if p2b_f.exists() else None
if p2a: (S2 / "pass2_labels_a.json").write_text(json.dumps(p2a, indent=2), "utf-8")
if p2b: (S2 / "pass2_labels_b.json").write_text(json.dumps(p2b, indent=2), "utf-8")

# Group into 15 pairs
pairs = {}
for r in key:
    pairs.setdefault((r["pid"], r["seed"]), {})[r["arm"]] = r

for r_name, lbl, p2 in [("Rater A", la, p2a), ("Rater B", lb, p2b)]:
    print(f"\n=== {r_name} (15 differing pairs across s=0..7: 10 open + 5 restrictive) ===")
    for grp_name, pred in [("ALL 15 pairs", lambda k: True), ("OPEN 10 pairs", lambda k: k[0] < 8), ("REST 5 pairs", lambda k: k[0] >= 8)]:
        sub = [v for k, v in sorted(pairs.items()) if pred(k)]
        stats = {}
        for arm in ("raw_anc", "rej_cm0"):
            vc = sum(bool(lbl[v[arm]["blind_id"]]["valid_cat"]) for v in sub)
            co = sum(bool(lbl[v[arm]["blind_id"]]["cond_ok"]) for v in sub)
            jt = sum(bool(lbl[v[arm]["blind_id"]]["valid_cat"]) and bool(lbl[v[arm]["blind_id"]]["cond_ok"]) for v in sub)
            ph = sum(lbl[v[arm]["blind_id"]]["style"] == "photo" for v in sub)
            ql = np.mean([lbl[v[arm]["blind_id"]]["quality"] for v in sub])
            rec_s = ""
            if p2:
                rc = sum(bool(p2[v[arm]["blind_id"]]["recognized"]) for v in sub)
                rec_s = f"  rec={rc}/{len(sub)}"
            stats[arm] = (vc, co, jt, ph, ql, rec_s)
        print(f"  {grp_name}:")
        for arm in ("raw_anc", "rej_cm0"):
            vc, co, jt, ph, ql, rec_s = stats[arm]
            print(f"    {arm:8s}: valid_cat={vc:2d}/{len(sub)}  cond_ok={co:2d}/{len(sub)}  joint={jt:2d}/{len(sub)}  photo={ph:2d}/{len(sub)}  qual={ql:.2f}{rec_s}")
        # Paired win/loss on valid_cat and joint
        vc_wl = Counter(int(lbl[v["rej_cm0"]["blind_id"]]["valid_cat"]) - int(lbl[v["raw_anc"]["blind_id"]]["valid_cat"]) for v in sub)
        jt_wl = Counter((int(lbl[v["rej_cm0"]["blind_id"]]["valid_cat"] and lbl[v["rej_cm0"]["blind_id"]]["cond_ok"]) - int(lbl[v["raw_anc"]["blind_id"]]["valid_cat"] and lbl[v["raw_anc"]["blind_id"]]["cond_ok"])) for v in sub)
        print(f"    delta(rej-raw): valid_cat +{vc_wl[1]}/-{vc_wl[-1]} (tie {vc_wl[0]}), joint +{jt_wl[1]}/-{jt_wl[-1]} (tie {jt_wl[0]})")

print("\n=== PAIR-BY-PAIR DETAIL ===")
for (pid, seed), v in sorted(pairs.items()):
    r0, rr = v["raw_anc"], v["rej_cm0"]
    a0, ar = la[r0["blind_id"]], la[rr["blind_id"]]
    b0, br = lb[r0["blind_id"]], lb[rr["blind_id"]]
    print(f"p{pid} s={seed}:")
    print(f"  raw {r0['blind_id']} {r0['answer']!r:28s} cm={r0['cm_cached']:+6.2f} | A:{a0['seen_kind']!r} v={a0['valid_cat']} c={a0['cond_ok']} q={a0['quality']} | B:{b0['seen_kind']!r} v={b0['valid_cat']} c={b0['cond_ok']} q={b0['quality']}")
    print(f"  rej {rr['blind_id']} {rr['answer']!r:28s} cm={rr['cm_cached']:+6.2f} | A:{ar['seen_kind']!r} v={ar['valid_cat']} c={ar['cond_ok']} q={ar['quality']} | B:{br['seen_kind']!r} v={br['valid_cat']} c={br['cond_ok']} q={br['quality']}")

# Build crisp paired comparison sheet: 3 pairs per row x 5 rows = 15 pairs (raw | rej side by side)
tw, pad = 320, 44
cols_pairs = 3
rows_pairs = (len(pairs) + cols_pairs - 1) // cols_pairs
sheet = Image.new("RGB", (cols_pairs * (2 * tw + 12), rows_pairs * (tw + pad) + 28), (20, 20, 20))
dr = ImageDraw.Draw(sheet)
dr.text((8, 6), "Cycle-4 Stage 2: ALL 15 differing pairs in s=0..7 (LEFT = raw_anc, RIGHT = rej_cm0; matched diffusion noise; A/B blind Pass-1 labels)", fill=(245, 245, 245))
for idx, ((pid, seed), v) in enumerate(sorted(pairs.items())):
    ox = (idx % cols_pairs) * (2 * tw + 12)
    oy = 28 + (idx // cols_pairs) * (tw + pad)
    for ai, arm in enumerate(("raw_anc", "rej_cm0")):
        rec = v[arm]
        im = Image.open(S2 / "blind" / f"{rec['blind_id']}.png").resize((tw, tw), Image.Resampling.LANCZOS)
        x = ox + ai * tw
        sheet.paste(im, (x, oy + pad))
        a, b = la[rec["blind_id"]], lb[rec["blind_id"]]
        tag = f"V{int(a['valid_cat'])}{int(b['valid_cat'])} C{int(a['cond_ok'])}{int(b['cond_ok'])} q{a['quality']}/{b['quality']}"
        clr = (150, 255, 150) if (a["valid_cat"] and b["valid_cat"]) else ((255, 140, 140) if (not a["valid_cat"] and not b["valid_cat"]) else (255, 225, 130))
        hdr = f"p{pid}s{seed} {'RAW' if arm=='raw_anc' else 'REJ'}: {rec['answer'][:22]}"
        dr.text((x + 4, oy + 4), hdr, fill=(240, 240, 240))
        dr.text((x + 4, oy + 22), f"cm={rec['cm_cached']:+.1f} | {tag} ({a['seen_kind'][:16]})", fill=clr)
out_sheet = S2 / "c4_s2_compare_sheet.jpg"
sheet.save(out_sheet, quality=92)
sheet.save(ART / "c4_s2_compare_sheet.jpg", quality=92)
print("Saved", out_sheet)
