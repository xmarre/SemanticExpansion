"""Why saved names fail. Classes of the invalid names were assigned by hand from the rater notes and the prompt.

Run: ``python failure_classes.py``. Unit: one draw. Names, labels and draws come from the three earlier checks.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1]
HARD = RESULTS / "krea2-node-hardening"
# invented: no such thing or a malformed name. category: a real thing that is no kind of the phrase.
# context: a kind that cannot stand in this scene. general: no single look. form: a sentence or a wrong grammatical number.
CLASSES = {
    "invented": """Music bow|Music chord trainer|Music clamp|Music eraser|Music needle|Music pedal|Obsidian spire|Saddle tower|
        Medical Alert Board|Crown of Lost Dreams|Cursed Rosebud|Golden Spoon of the Kitchen Witch|Bewick's coat|Saddle coat|
        Blue-capped Parrot|Blue-throated Paradise Flycatcher|Coconut King Parrot|Hawker Parrot|Regal American Flycatcher|Comb dryer|
        Hair irony|Hairstyle brush|Cranemaster|Festive ornament with gold star centerpiece|Star-shaped sleigh ornament|
        Loom wind-up doll|Vintage porcelain train set|Vintage leather-covered automaton|Windsor-era brass toy horse|Coin Return Machine|
        Coin slot dispenser|Coin-operated barber chair|Coin-operated laundry chute|Bewhiskered Overcoat|Hair Spacing Comb|
        Fairy Tale Ice Cream Sundae|Lavash pastry|Cedarwood Oven|Fossilized Tree Trunk Memorial|Windmill Memorial""",
    "category": """Harmonica|Harmonium|Music pencil case|Musical keyboard|Piano pedal|Barn|Bastion|Bottle|Calligraphy Paper|
        Fairy Tale Cabbage|Fairy Tale Clock|Fairy Tale Coin|Fairy Tale Compass|Fairy Tale Teacup|Fairy Tale Umbrella|Fairy Tale Toy Drum|
        Enchanted Chess Piece|Enchanted Pocket Watch|Enchanted Tea Cup|Silver Spoon|Tea kettle|Whimsical Teacup|Crewel|Gilet|
        Blue-throated Starthroat|Cockatiel|Golden-rumped Parakeet|Heraldic Parrot|Jardine's Parakeet|Javan Myna|Oil Platform|
        Old-fashioned brass alarm clock|Wind-up clock|Bottle washer|Coin washer|Newsstand|Public Address Machine|Boxwood|Eurasian Jay|
        Eurasian sparrowhawk|Madeira Cake|Strawberry shortcake|Cannoli Maker|Mixing Bowls|Pastry Brush|Pie Iron|Rolling Pin|Wind-up music box|Bench""",
    "context": "Wishing Well|Music stand|Nickelodeon",
    "general": """Tower|Hospital tray|Double Breasted Coat|Woolen Coat|Festive tree ornament|Festive garland cluster""",
    "form": "Bulk Carrier is excluded.|Bulkcarrier is excluded.|Magic Carpets of Aladdin",
}


def flat(name: str) -> str:
    """The earlier tests stored names without articles and plural endings, so compare without them."""
    words = "".join(c if c.isalnum() else " " for c in name.lower().replace("'s", "").replace("\u2019s", "")).split()
    return "".join(w.rstrip("s") for w in words if w not in ("the", "of", "a", "an"))


KIND = {flat(x.strip()): c for c, names in CLASSES.items() for x in names.split("|")}


def lines(path):
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()]


def draws():
    """(set, prompt, place, name, valid kind or None, phrase). Rater A decides in the two image tests."""
    for run in ("krea2-phrase-fresh", "krea2-phrase-isolation"):
        blind, a = lines(RESULTS / run / "blind-answers.jsonl"), lines(RESULTS / run / "answer-labels-a.jsonl")
        for (key, p), b, l in zip(json.loads((RESULTS / run / "choices.json").read_text())["prompts"].items(), blind, a, strict=True):
            lab = {flat(n): (x[1] if x[0] == "V" else None) for n, x in zip(b["answers"], l["labels"], strict=True)}
            for k, e in enumerate(p["pool"]):
                name = e["answer"]
                assert name == "<unfinished>" or flat(name) in lab or k and name in {x["answer"] for x in p["pool"][:k]}, name
                hit = lab.get(flat(name))
                yield "saved pool", f"{run}.{key}", k, name, hit, p["phrase"]
    names, labels = lines(HARD / "names.jsonl"), lines(HARD / "names-labels.jsonl")
    for a, n, l in zip(lines(HARD / "answers.jsonl"), names, labels):
        lab = {x: (y[1].lower() if y[0] == "V" else None) for x, y in zip(n["names"], l["labels"], strict=True)}
        key = f"{a['run']}.{a['key']}"
        for k, x in enumerate(a["pool"]):
            yield "node pool", key, k, x, lab.get(x), n["phrase"]
        for mode in ("anchored", "independent_blocks"):
            for e in a[mode]:
                yield mode, key, e["slot"], e["answer"], lab.get(e["answer"]), n["phrase"]


def main():
    rows = list(draws())
    count, unique, place = defaultdict(Counter), defaultdict(set), defaultdict(lambda: [0, 0])
    echo = defaultdict(lambda: [0, 0])
    for s, key, k, name, valid, phrase in rows:
        c = "valid" if valid else "unfinished" if name in ("", "<unfinished>") else KIND[flat(name)]
        count[s][c] += 1
        unique[c].add((key, flat(name)))
        place[s, min(k, 1) if s in ("anchored", "independent_blocks") else k][0] += bool(valid)
        place[s, min(k, 1) if s in ("anchored", "independent_blocks") else k][1] += 1
        first = {w[:4] for w in phrase.lower().replace("-", " ").split() if len(w) > 2}
        e = any(w[:4] in first for w in name.lower().replace("-", " ").split()[:-1])
        echo[e][0] += bool(valid)
        echo[e][1] += 1
    total = Counter()
    for s, c in count.items():
        print(s, dict(c))
        total.update(c)
    n = sum(total.values())
    print("all draws", n, {k: f"{v} ({v / n:.0%})" for k, v in total.most_common()})
    print("different names", {k: len(v) for k, v in unique.items()})
    print("place", {f"{k[0]} {k[1]}": v for k, v in place.items()})
    print("name repeats a word of the phrase", dict(echo))
    # Redundant: a valid kind that an earlier draw of the same eight already gave.
    seen, extra, valid = defaultdict(set), Counter(), Counter()
    for s, key, k, name, v, phrase in rows:
        if v:
            valid[s] += 1
            extra[s] += v in seen[s, key]
            seen[s, key].add(v)
    print("valid but redundant", {s: f"{extra[s]} of {valid[s]}" for s in valid})
    by = defaultdict(lambda: [0, 0])
    for s, key, k, name, v, phrase in rows:
        by[phrase][0] += bool(v)
        by[phrase][1] += 1
    print("by phrase", {k: v for k, v in sorted(by.items(), key=lambda x: x[1][0] / x[1][1])})


if __name__ == "__main__":
    main()
