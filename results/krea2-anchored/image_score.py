"""Kinds seen in the pictures of each arm. Run: ``python image_score.py``."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "krea2-node-hardening"


def lines(path):
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()]


seen = {}
for folder in (OLD, HERE):
    files = {k["image"]: k["file"] for k in json.loads((folder / "image-labels-key.json").read_text("utf-8"))}
    for r in lines(folder / "image-labels.jsonl"):
        scene, diffusion, arm = files[r["image"]].removesuffix(".png").split("-", 2)
        seen.setdefault(arm, {})[scene, diffusion] = r

result = {}
for arm in ("plain", "expanded", "anchored0", "anchored1"):
    pictures = seen[arm]
    assert len(pictures) == 12
    row = {"kinds": {}}
    for level, allowed in (("confirmed", {"confirmed"}), ("confirmed or probable", {"confirmed", "probable"})):
        kinds = {(s, p): sorted({r[p]["kind"] for (scene, _), r in pictures.items() if scene == s and r[p]["sure"] in allowed
                                 and r[p]["kind"] not in ("generic", "absent")}) for s in ("s0", "s1", "s2") for p in "AB"}
        row[level] = sum(len(v) for v in kinds.values())
        row["kinds"][level] = {" ".join(k): v for k, v in kinds.items()}
    conditions = [v for r in pictures.values() for v in r["conditions"].values()]
    row["conditions met"] = [conditions.count("met"), len(conditions)]
    result["fixed_8" if arm == "expanded" else arm] = row
print(json.dumps(result, indent=1))
