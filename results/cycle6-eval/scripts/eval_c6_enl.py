"""Evaluate Cycle-6 Batch 4 enlargement ablation and build 1:1 HARBOR + tower crop sheet."""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw
sys.path.insert(0, "/mnt/c/Users/marre/.gemini/antigravity/brain/3b41a441-36f9-4898-9617-be946cabab3a/scratch")
import eval_c6_4k as e

OUT = Path("/home/toor/semantic-expansion-runs/cycle6-eval/p1_enlargement")
P1 = Path("/home/toor/semantic-expansion-runs/cycle6-eval/p1_isolation")
ART = Path("/mnt/c/Users/marre/.gemini/antigravity/brain/3b41a441-36f9-4898-9617-be946cabab3a")

rows = [json.loads(l) for l in (OUT / "results.jsonl").read_text("utf-8").splitlines() if l.strip()]
# Add clean060_pre and A_060_3 for direct comparison
all_items = [
    ("clean060_pre(bilin)", P1 / "clean060_pre.png", {}),
    *[ (r["id"], Path(r["file"]), r) for r in rows ],
    ("A_060_3(bilin)", P1 / "A_060_3.png", {"sample_s": 150.1}),
]
print(f"{'ID':22s} {'up_s':>5s} {'samp':>6s} {'gt8':>6s} {'gt15':>6s} {'ex8(x,y)':>11s} {'g2k':>4s} | {'sg_s4':>6s} {'sg_s8':>6s} {'sg_pk':>9s} {'sg_ux8':>6s} | {'tw_s8':>6s}")
out_m = []
for nm, p, meta in all_items:
    m = e.analyze_image(p, None)
    s, t = m["sign"], m["tower"]
    up_s = f"{meta['upscale_s']:5.2f}" if "upscale_s" in meta else "  n/a"
    sa_s = f"{meta['sample_s']:6.1f}" if "sample_s" in meta else "   n/a"
    print(f"{nm:22s} {up_s} {sa_s} {m['grid_gt8']:6.4f} {m['grid_gt15']:6.4f} ({m['ex8_x']:4.2f},{m['ex8_y']:4.2f}) {m['grad_2k']:4.2f} | {s['s4']:6.3f} {s['s8']:6.3f} {s['sx_pk']:5.3f}@{s['sx_lag']:2d} {s['ux8']:6.3f} | {t['s8']:6.3f}")
    out_m.append({"id": nm, "file": str(p), **meta, "metrics": m})
(OUT / "metrics.json").write_text(json.dumps(out_m, indent=2), "utf-8")

# Sheet 1: Pre-refinement clean states (bilin, bicubic, nearest, sesqui, pixlanc)
pre_ids = ("clean060_pre(bilin)", "bicubic_pre", "nearest_pre", "sesqui_pre", "pixlanc_pre")
pre_items = [(x["id"], Path(x["file"]), None, f"gt8={x['metrics']['grid_gt8']} s8={x['metrics']['sign']['s8']} ux8={x['metrics']['sign']['ux8']}") for pid in pre_ids for x in out_m if x["id"] == pid]
e.make_sheet(pre_items, OUT / "c6_enl_pre.jpg", "c6_enl_pre.jpg", "Cycle-6 Enlargement pre-refinement clean states (0 DiT steps) — 1:1 HARBOR + tower/cables")

# Sheet 2: Final 3-step Euler at lock=0.60 (bilin vs pixlanc vs sesqui vs C_075_3)
p1m = json.loads((P1 / "metrics.json").read_text("utf-8"))
c75 = next(x for x in p1m if x["id"] == "C_075_3")
fin_items = [
    ("A_060_3(bilin)", P1 / "A_060_3.png", None, f"0.60/3stp gt8=0.0548 s8=0.256"),
    *[ (x["id"], Path(x["file"]), None, f"0.60/3stp up={x['upscale_s']:.1f}s gt8={x['metrics']['grid_gt8']} s8={x['metrics']['sign']['s8']}") for x in out_m if x["id"] in ("G_pixlanc_060_3", "H_sesqui_060_3") ],
    ("C_075_3(bilin)", Path(c75["file"]), None, f"0.75/3stp 64.6s gt8={c75['metrics']['grid_gt8']} s8={c75['metrics']['sign']['s8']}"),
]
e.make_sheet(fin_items, OUT / "c6_enl_final.jpg", "c6_enl_final.jpg", "Cycle-6 Enlargement final 3-step Euler (lock=0.60 bilin vs pixlanc vs sesqui vs lock=0.75 bilin)")
