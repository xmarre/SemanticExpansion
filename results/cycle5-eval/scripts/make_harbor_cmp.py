"""1:1 matched HARBOR sign + tower top crop comparing C_sa2048 (lock=0.60) vs C_sa2048_lock075 (lock=0.75)
and C_sa2048 vs B_indep on sP face/hair/mullions."""
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

ART = Path("/mnt/c/Users/marre/.gemini/antigravity/brain/3b41a441-36f9-4898-9617-be946cabab3a")
P3P = Path("/home/toor/semantic-expansion-runs/cycle5-eval/p3_4096_probe")
P3S = Path("/home/toor/semantic-expansion-runs/cycle5-eval/p3_4096_sP")

# Locate HARBOR sign in C_sa2048 (same planner geometry for lock=0.60 and lock=0.75)
c60 = Image.open(P3P / "sB4k_d5501_C_sa2048.png").convert("RGB")
c75 = Image.open(P3S / "sB4k_d5501_C_sa2048_lock075.png").convert("RGB")
# Blue sign detection restricted to pier band (y=2000..3000, x=300..1300)
a = np.asarray(c60, np.float32)
roi = a[2000:3000, 300:1300]
blue_mask = (roi[:, :, 2] - np.maximum(roi[:, :, 0], roi[:, :, 1])) > 35
ys, xs = np.where(blue_mask)
cx, cy = 300 + int(np.median(xs)), 2000 + int(np.median(ys))
sign_box = (max(0, cx - 256), max(0, cy - 256), min(4096, cx + 256), min(4096, cy + 256))
# Tower top arch edge + cables
tower_box = (1700, 750, 2212, 1262)

# Planner 2048 upscaled 2x LANCZOS for reference
pl_path = P3P / "planner_sB4k_d5501_C_sa2048.png"
cols = [
    ("2048->4096 planner (2x)", pl_path, True),
    ("C_sa2048 lock=0.60 (3 stp)", P3P / "sB4k_d5501_C_sa2048.png", False),
    ("C_sa2048 lock=0.75 (5 stp)", P3S / "sB4k_d5501_C_sa2048_lock075.png", False),
]
sheet = Image.new("RGB", (3 * 512, 28 + 2 * 540), (20, 20, 20))
dr = ImageDraw.Draw(sheet)
dr.text((8, 6), f"Matched 1:1 HARBOR sign {sign_box} & tower/cables {tower_box} — planner vs lock=0.60 (86.7s) vs lock=0.75 (149.7s)", fill=(245, 245, 245))
for ci, (lbl, path, is_pl) in enumerate(cols):
    if not path.exists():
        dr.text((ci * 512 + 10, 40), f"{lbl}: missing", fill=(255, 120, 120))
        continue
    im = Image.open(path).convert("RGB")
    if is_pl:
        im = im.resize((4096, 4096), Image.LANCZOS)
    dr.text((ci * 512 + 8, 32), lbl, fill=(240, 240, 240))
    sheet.paste(im.crop(sign_box), (ci * 512, 54))
    sheet.paste(im.crop(tower_box), (ci * 512, 54 + 520))
op = P3S / "c5_4k_sB_harbor_lock_cmp.jpg"
sheet.save(op, quality=92)
sheet.save(ART / "c5_4k_sB_harbor_lock_cmp.jpg", quality=92)
print("Saved", op, "sign_box=", sign_box)
