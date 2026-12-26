"""Score Cycle-5 P1 blind 64-image set (32 differing pairs on p0..p9, s=0..7)
AND compute FULL 80-draw production Arm A (off) vs Arm C (member_check=True) endpoint
(remember: the 48/80 draws where A==C are pixel-identical!).
"""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

P1I = Path("/home/toor/semantic-expansion-runs/cycle5-eval/p1_images")
P1E = Path("/home/toor/semantic-expansion-runs/cycle5-eval/p1_encoder/p1_comparison.jsonl")
WIN = Path("/mnt/c/Users/marre/.gemini/antigravity/brain/3b41a441-36f9-4898-9617-be946cabab3a/scratch")
ART = Path("/mnt/c/Users/marre/.gemini/antigravity/brain/3b41a441-36f9-4898-9617-be946cabab3a")

key = json.loads((P1I / "blind_key.json").read_text("utf-8"))
la = json.loads((WIN / "c5_p1_img_pass1_a.json").read_text("utf-8"))
lb = json.loads((WIN / "c5_p1_img_pass1_b.json").read_text("utf-8"))
(P1I / "pass1_labels_a.json").write_text(json.dumps(la, indent=2), "utf-8")
(P1I / "pass1_labels_b.json").write_text(json.dumps(lb, indent=2), "utf-8")

for fld in ("valid_cat", "cond_ok"):
    ag = sum(la[r["blind_id"]][fld] == lb[r["blind_id"]][fld] for r in key)
    print(f"Inter-rater {fld} agreement: {ag}/{len(key)} ({ag/len(key):.3f})")

pairs = {}
for r in key:
    pairs.setdefault((r["pid"], r["seed"]), {})[r["arm"]] = r

for rname, lbl in [("Rater A", la), ("Rater B", lb)]:
    print(f"\n=== {rname} — ALL 32 ACTUAL PRODUCTION DIFFERING PAIRS (p0..p9, s=0..7) ===")
    for gname, pred in [("ALL 32", lambda k: True), ("OPEN 23 (p0..p7)", lambda k: k[0] < 8), ("REST 9 (p8..p9)", lambda k: k[0] >= 8)]:
        sub = [v for k, v in sorted(pairs.items()) if pred(k)]
        print(f"  {gname}:")
        for arm in ("A", "C"):
            vc = sum(bool(lbl[v[arm]["blind_id"]]["valid_cat"]) for v in sub)
            co = sum(bool(lbl[v[arm]["blind_id"]]["cond_ok"]) for v in sub)
            jt = sum(bool(lbl[v[arm]["blind_id"]]["valid_cat"]) and bool(lbl[v[arm]["blind_id"]]["cond_ok"]) for v in sub)
            ph = sum(lbl[v[arm]["blind_id"]]["style"] == "photo" for v in sub)
            ql = float(np.mean([lbl[v[arm]["blind_id"]]["quality"] for v in sub]))
            print(f"    {arm}: valid_cat={vc:2d}/{len(sub)} cond_ok={co:2d}/{len(sub)} joint={jt:2d}/{len(sub)} photo={ph:2d}/{len(sub)} qual={ql:.2f}")
        vc_wl = Counter(int(lbl[v["C"]["blind_id"]]["valid_cat"]) - int(lbl[v["A"]["blind_id"]]["valid_cat"]) for v in sub)
        jt_wl = Counter((int(lbl[v["C"]["blind_id"]]["valid_cat"] and lbl[v["C"]["blind_id"]]["cond_ok"]) - int(lbl[v["A"]["blind_id"]]["valid_cat"] and lbl[v["A"]["blind_id"]]["cond_ok"])) for v in sub)
        print(f"    delta(C-A): valid_cat +{vc_wl[1]}/-{vc_wl[-1]} (tie {vc_wl[0]}), joint +{jt_wl[1]}/-{jt_wl[-1]} (tie {jt_wl[0]})")

    # Distinct valid visual kinds satisfying ALL conditions per prompt (over the 32 differing pairs!)
    by_p = {}
    for (pid, s), v in pairs.items():
        by_p.setdefault(pid, []).append(v)
    dk_a = dk_c = dv_a = dv_c = 0
    for pid, plist in sorted(by_p.items()):
        ka = {lbl[v["A"]["blind_id"]]["seen_kind"] for v in plist if lbl[v["A"]["blind_id"]]["valid_cat"] and lbl[v["A"]["blind_id"]]["cond_ok"]}
        kc = {lbl[v["C"]["blind_id"]]["seen_kind"] for v in plist if lbl[v["C"]["blind_id"]]["valid_cat"] and lbl[v["C"]["blind_id"]]["cond_ok"]}
        va = {lbl[v["A"]["blind_id"]]["seen_kind"] for v in plist if lbl[v["A"]["blind_id"]]["valid_cat"]}
        vc_s = {lbl[v["C"]["blind_id"]]["seen_kind"] for v in plist if lbl[v["C"]["blind_id"]]["valid_cat"]}
        dk_a += len(ka); dk_c += len(kc); dv_a += len(va); dv_c += len(vc_s)
    print(f"  Differing-slice total distinct valid kinds: A={dv_a} C={dv_c} ({dv_c-dv_a:+d}) | joint(valid&cond_ok) kinds: A={dk_a} C={dk_c} ({dk_c-dk_a:+d})")

print("\n=== PAIR-BY-PAIR SUMMARY (Rater A / B) ===")
for (pid, s), v in sorted(pairs.items()):
    ra, rc = v["A"], v["C"]
    a1, c1 = la[ra["blind_id"]], la[rc["blind_id"]]
    a2, c2 = lb[ra["blind_id"]], lb[rc["blind_id"]]
    tag_re = "REUSE" if (ra["reused"] and rc["reused"]) else ("NEW_C" if ra["reused"] else "NEW_2")
    print(f"p{pid}s{s} [{tag_re}] A:{ra['answer'][:20]!r:22s} V{int(a1['valid_cat'])}{int(a2['valid_cat'])} C{int(a1['cond_ok'])}{int(a2['cond_ok'])} q{a1['quality']}/{a2['quality']} ({a1['seen_kind'][:16]}) -> C:{rc['answer'][:20]!r:22s} V{int(c1['valid_cat'])}{int(c2['valid_cat'])} C{int(c1['cond_ok'])}{int(c2['cond_ok'])} q{c1['quality']}/{c2['quality']} ({c1['seen_kind'][:16]})")

# Build comparison sheet (4 pairs per row x 8 rows = 32 pairs)
tw, pad = 256, 40
cols = 4
rows_n = (len(pairs) + cols - 1) // cols
sheet = Image.new("RGB", (cols * (2 * tw + 8), rows_n * (tw + pad) + 28), (20, 20, 20))
dr = ImageDraw.Draw(sheet)
dr.text((8, 6), "Cycle-5 P1: ALL 32 actual production differing pairs on p0..p9, s=0..7 (LEFT = Arm A off, RIGHT = Arm C PR #35 member_check=True)", fill=(245, 245, 245))
for idx, ((pid, s), v) in enumerate(sorted(pairs.items())):
    ox = (idx % cols) * (2 * tw + 8)
    oy = 28 + (idx // cols) * (tw + pad)
    for ai, arm in enumerate(("A", "C")):
        rec = v[arm]
        im = Image.open(P1I / "blind" / f"{rec['blind_id']}.png").resize((tw, tw), Image.Resampling.LANCZOS)
        x = ox + ai * tw
        sheet.paste(im, (x, oy + pad))
        a, b = la[rec["blind_id"]], lb[rec["blind_id"]]
        clr = (150, 255, 150) if (a["valid_cat"] and b["valid_cat"]) else ((255, 140, 140) if (not a["valid_cat"] and not b["valid_cat"]) else (255, 225, 130))
        dr.text((x + 3, oy + 4), f"p{pid}s{s} {arm}: {rec['answer'][:18]}", fill=(240, 240, 240))
        dr.text((x + 3, oy + 21), f"V{int(a['valid_cat'])}{int(b['valid_cat'])} C{int(a['cond_ok'])}{int(b['cond_ok'])} q{a['quality']}/{b['quality']} {a['seen_kind'][:12]}", fill=clr)
op = P1I / "c5_p1_compare_sheet.jpg"
sheet.save(op, quality=90)
sheet.save(ART / "c5_p1_compare_sheet.jpg", quality=90)
print("Saved", op)
