"""Statistics, overlap checks and review files of the replacement training text.

    python -m semantic_expansion.slots.replacement_report --scored FOLDER --wordnet FOLDER --out FOLDER

``--scored`` holds the output of the commands ``lists`` and ``audit`` for the built text: entries.json, belongs.json,
fits.json and audit.json. Everything here is calculated from ``entries.json``, which is what the training reads, and not
from the larger built text. No model runs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from semantic_expansion.slots import inventory, replacement, supervision, teacher

WORDINGS = 3  # forms of each category phrase that the training reads
RELATIONS, LISTS, PEOPLE, RISKS = 150, 60, 30, 25
QUESTIONS = """For each row, answer from your own knowledge and from sources that you can open. Write "unsure" where you cannot decide.

1. **Member:** is the answer an established kind of the category?
2. **Fits:** does the answer also fit the request?
3. **Narrows:** is the request a real restriction of the category that separates its kinds?
4. **Leaks:** does the request name the answer, or describe only one kind?
5. **Real:** is the answer an established name of a kind, and not a free description or an invented name?
6. **Visual:** can a picture show this kind?
7. **Redundant:** how many of all answers of the request only repeat another answer under a second name?
"""


def spread(values: Sequence[float]) -> dict:
    v = sorted(values)
    at = lambda q: v[min(int(q * len(v)), len(v) - 1)]  # noqa: E731
    return {"mean": round(statistics.fmean(v), 2), "least": v[0], "lowest tenth": at(0.1), "median": at(0.5), "highest tenth": at(0.9), "most": v[-1]} if v else {}


def suffix(request: str, category: str) -> str:
    return request[len(category) :].strip()


def used(entries: Sequence[teacher.Entry]) -> list[tuple[teacher.Entry, str | None, list[str]]]:
    """All contexts of the training with the names that the training may draw. The category stands for its wordings."""
    out = []
    for e in entries:
        if e.split == "train":
            out += [(e, text, own) for text, names in ((None, e.names), *e.requests) if (own := [n for n in names if n not in e.withheld])]
    return out


def statistics_of(entries: Sequence[teacher.Entry], types: Mapping[str, str]) -> dict:
    train, contexts = [e for e in entries if e.split == "train"], used(entries)
    asked = [(e, t, n) for e, t, n in contexts if t]
    spelled = {teacher.key(n): n for e in train for n in e.names}
    draws: Counter = Counter()  # share of all draws, if every context is drawn equally often
    places: dict[str, set] = defaultdict(set)
    for e, text, names in contexts:
        for n in names:
            draws[teacher.key(n)] += (1 if text else WORDINGS) / len(names)
            places[teacher.key(n)].add((e.prompt, text))
    total = sum(draws.values())
    top = []  # how often the most frequent answer stands in the requests of its category
    alike, texts = 0, defaultdict(list)
    for e in train:
        sets = [{teacher.key(n) for n in names if n not in e.withheld} for _, names in e.requests]
        if len(sets) >= 3:
            top.append(max(Counter(k for s in sets for k in s).values()) / len(sets))
        alike += sum(bool(a | b) and len(a & b) / len(a | b) >= replacement.ALIKE for i, a in enumerate(sets) for b in sets[i + 1 :])
        for t, _ in e.requests:
            texts[suffix(t, e.prompt)].append(e.prompt)
    single = Counter(x for _, t, _ in asked for x in re.split(r"/|", types.get(t, "")) if x)
    named = lambda c: {replacement.TYPES[k]: v for k, v in c.most_common()}  # noqa: E731
    per_type = [len({x for t, _ in e.requests for x in types.get(t, "").replace("/", "")}) for e in train if e.requests]
    p = [v / total for v in draws.values()]
    return {
        "categories": dict(Counter(e.split for e in entries)),
        "different names": {s: len({teacher.key(n) for e in entries if e.split == s for n in e.names}) for s in ("train", "dev", "near", "far")},
        "different names that training draws": len(draws),
        "names for each category": spread([len(e.names) for e in train]),
        "narrower requests": len(asked),
        "contexts": len(asked) + WORDINGS * len(train),
        "requests for each category": spread([len(e.requests) for e in train]),
        "categories with three requests or more": round(sum(len(e.requests) >= 3 for e in train) / len(train), 4),
        "compatible names for each request": spread([len(n) for _, _, n in asked]),
        "properties in requests": named(single),
        "requests by number of properties": dict(Counter("one of two" if "/" in types.get(t, "") else "both of two" if len(types.get(t, "")) == 2 else "one" for _, t, _ in asked)),
        "different types of property for each category": spread(per_type),
        "contexts for each name": spread([len(v) for v in places.values()]),
        "names in one context only": sum(len(v) == 1 for v in places.values()),
        "effective number of names in the draws": round(math.exp(-sum(x * math.log(x) for x in p))),
        "share of the 20 most drawn names": round(sum(v for _, v in draws.most_common(20)) / total, 4),
        "most drawn names": {spelled[k]: round(v / total, 5) for k, v in draws.most_common(20)},
        "part of the requests of a category that hold its most frequent answer": spread([round(x, 3) for x in top]),
        "pairs of requests with nearly the same answers": alike,
        "different request texts after the category": len(texts),
        "request texts used in many categories": {t: len(c) for t, c in sorted(texts.items(), key=lambda x: -len(x[1]))[:20] if len(c) > 2},
    }


def compared(stats: Mapping, settings) -> dict:
    """The training text beside the artificial world in which the choice transferred to new categories."""
    contexts, kinds, draws = stats["contexts"], stats["different names that training draws"], settings.select_steps * settings.select_batch * settings.targets
    return {
        "this text": {"contexts": contexts, "kinds": kinds, "contexts for each kind": round(contexts / kinds, 2), "names for each request": stats["compatible names for each request"]["mean"], "draws for each kind in the planned training": round(draws / kinds)},
        "artificial world, 2,048 contexts": {"contexts": 2048, "kinds": 3277, "contexts for each kind": 0.62, "valid answers in new categories": 0.36},
        "artificial world, 16,384 contexts": {"contexts": 16384, "kinds": 3277, "contexts for each kind": 5.0, "valid answers in new categories": 0.70},
        "artificial world, 49,152 contexts": {"contexts": 49152, "kinds": 3277, "contexts for each kind": 15.0, "valid answers in new categories": 0.58},
        "note": "The kinds of the artificial world are the four fifths of 4,096 that train. Its numbers of valid answers say nothing about real states. They only order the amounts of data.",
    }  # fmt: skip


# Overlap


def overlap(entries: Sequence[teacher.Entry], wordnet: replacement.WordNet | None) -> dict:
    """Does the text that training reads give away an answer, or a name or a category of the evaluation?"""
    train, tests = [e for e in entries if e.split == "train"], [e for e in entries if e.split in ("near", "far", "dev")]
    known, seen = teacher.trained(entries), teacher.exposure(entries)
    held = {"withheld in training categories": {n for e in train for n in e.withheld}, **{s: {n for e in tests if e.split == s for n in e.names} for s in ("dev", "near", "far")}}
    out: dict = {"names of the evaluation": {}, "requests and their own answers": {}, "categories": {}}
    for s, names in held.items():
        level = {n: seen.level(teacher.key(n)) for n in names}
        second = [n for n in names if wordnet and level[n] == "absent" and {teacher.key(a) for a in wordnet.aliases(n, "")} & known]
        part = [n for n in names if level[n] == "absent" and _inside(teacher.key(n), known)]
        out["names of the evaluation"][s] = dict(Counter(level.values())) | {"absent, but WordNet gives a trained second name": sorted(second), "absent, but one word is part of a trained word or holds one": len(part)}
    repeats: dict[str, list] = {"a word": [], "a part of a word": [], "a synonym": []}
    few = []
    for e in train:
        for text, names in e.requests:
            said, own = suffix(text, e.prompt), [n for n in names if n not in e.withheld]
            synonyms = wordnet.synonyms(said) if wordnet else ()
            if len(own) < 2:
                few.append(text)
            for n in names:
                if found := replacement.echoes(said, e.prompt, (n, *(wordnet.aliases(n, e.prompt) if wordnet else ())), synonyms):
                    repeats[found].append([text, n])
    out["requests and their own answers"] = {"relations": sum(len(n) for e in train for _, n in e.requests), "the text repeats": repeats, "requests with fewer than two answers that train": few}
    phrases = {teacher.key(e.prompt): e.prompt for e in train}
    words = {frozenset(k.split()): p for k, p in phrases.items()}
    texts = {teacher.key(t) for e in train for t in (e.prompt, *(r for r, _ in e.requests))}
    keys = [{teacher.key(n) for n in e.names} for e in train]
    rows = []
    for e in tests:
        own, k = {teacher.key(n) for n in e.names}, teacher.key(e.prompt)
        share, nearest = max((len(own & t) / min(len(own), len(t)), x.prompt) for t, x in zip(keys, train))
        rows.append({"split": e.split, "category": e.prompt, "largest share of common names": round(share, 3), "with": nearest if share else None, "phrase in a training text": any(f" {k} " in f" {t} " for t in texts), "same words in another order": words.get(frozenset(k.split())), "last word is that of a training category": any(k.split()[-1] == p.split()[-1] for p in phrases)})
    out["categories"] = {"rows": rows} | {s: {"categories": len(part := [r for r in rows if r["split"] == s]), "largest share of common names": max((r["largest share of common names"] for r in part), default=0), "phrase in a training text": sum(r["phrase in a training text"] for r in part), "same words in another order": sum(bool(r["same words in another order"]) for r in part), "last word is that of a training category": sum(r["last word is that of a training category"] for r in part)} for s in ("dev", "near", "far")}
    return out


def _inside(key: str, known: set[str]) -> bool:
    words = {w for k in known for w in k.split() if len(w) > 4}
    return any(len(w) > 4 and any(w != x and (w in x or x in w) for x in words) for w in key.split())


def sources_of(entries: Sequence[teacher.Entry], belongs: Mapping[tuple[str, str], float], limit: float, listed: Mapping[str, Mapping[str, Sequence[str]]], pictured: set[str]) -> dict:
    """Where is the knowledge of a name visible: in the encoder's own lists, in its answer to a question, or only here?

    ``listed`` holds the lists that the encoder wrote without seeing any name of this text. ``pictured`` holds the keys
    of names with images from earlier experiments. A name can be missing in both and still be known to the image model.
    """
    alone = {teacher.key(n) for by in listed.values() for names in by.values() for n in names}
    accepted = {teacher.key(n) for (_, n), s in belongs.items() if s >= limit}
    known, out = teacher.trained(entries), {}
    names = {teacher.key(n): n for e in entries for n in e.names}
    group = lambda k: "enumerated" if k in alone else "recognized" if k in accepted else "only external"  # noqa: E731
    for title, keys in (("training", known), ("evaluation and withheld", names.keys() - known)):
        count = Counter(group(k) for k in keys)
        out[title] = {"names": len(keys), **{k: count[k] for k in ("enumerated", "recognized", "only external")}, "with images of earlier experiments": len(keys & pictured)}
    out["kinds of the encoder's lists that this text leaves out"] = len(alone - names.keys())
    out["meaning"] = {
        "enumerated": "The encoder wrote the name itself when it listed the kinds of any category.", "recognized": "It did not write the name, and it accepts the name as a member when it is asked.",
        "only external": "It neither wrote nor accepted the name. Only the replacement text supports it.",
        "with images of earlier experiments": "Names with demonstrated image capability are a separate reference for the evaluation, and the text must not hold them.",
    }  # fmt: skip
    out["names"] = {names[k]: group(k) for k in sorted(names)}
    return out


# Files for the review


def risks(entries: Sequence[teacher.Entry], evidence: Mapping[tuple[str, str], str], belongs: Mapping[tuple[str, str], float], limit: float | None, types: Mapping[str, str] | None = None) -> dict[str, list[dict]]:
    """Relations with a stated risk, for each risk the first ones in the order of a hash. No random sample takes part."""
    many = Counter(teacher.key(n) for e in entries for n in e.names)
    describing = set("red blue green black white yellow golden silver pink purple orange brown gray large small giant tiny mini wooden metal steel plastic paper glass leather wool cotton stone old ancient modern electric portable".split())
    rows = [{"category": e.prompt, "request": t, "name": n, "all_answers": names} for e in entries for t, names in (e.requests or [(e.prompt, e.names)]) for n in names]
    of = lambda r: evidence.get((r["category"], r["name"]), "written")  # noqa: E731
    tests = {
        "only the writer supports the name": lambda r: of(r) == "written",
        "the request has two answers only": lambda r: len(r["all_answers"]) == 2,
        "the name stands in three categories or more": lambda r: many[teacher.key(r["name"])] >= 3,
        "the name holds a word for a color, size, material or age": lambda r: bool(describing & set(teacher.key(r["name"]).split()[:-1])),
        "the request joins two properties": lambda r: len((types or {}).get(r["request"], "")) > 1,
    }  # fmt: skip
    if limit is not None and belongs:
        tests["the encoder rejects the name"] = lambda r: belongs.get((r["category"], r["name"]), math.inf) < limit
    out, taken = {}, set()
    for risk, test in tests.items():
        chosen = []
        for r in sorted((r for r in rows if test(r)), key=lambda r: teacher.share(f"risk/{risk}/{r['request']}/{r['name']}")):
            if len(chosen) < RISKS and (r["category"], r["name"]) not in taken and r["category"] not in {c["category"] for c in chosen}:
                taken.add((r["category"], r["name"]))
                chosen.append(r)
        out[risk] = chosen
    return out


def _table(rows: Sequence[Mapping]) -> str:
    return "| Id | Category | Request | Answer | All answers of the request |\n|---|---|---|---|---|\n" + "".join(f"| {r['id']} | {r['category']} | {r['request']} | **{r['name']}** | {', '.join(r['all_answers'])} |\n" for r in rows)


def review(entries: Sequence[teacher.Entry], evidence: Mapping[tuple[str, str], str], belongs: Mapping, limit: float | None, out: Path, types: Mapping[str, str] | None = None) -> dict:
    """The blind files and the separate key. The blind files hold no class, score, split or decision."""
    blind, key = out / "blind", out / "key"
    blind.mkdir(parents=True, exist_ok=True)
    key.mkdir(parents=True, exist_ok=True)
    random = [{**r, "id": f"R{r['id'] + 1:03}"} for r in supervision.sample(entries, teacher.share, RELATIONS)]
    lists = [{"id": f"L{i + 1:02}", "category": e.prompt, "names": e.names, "split": e.split} for i, e in enumerate(sorted(entries, key=lambda e: teacher.share("sample/" + e.prompt))[:LISTS])]
    person = sorted(sorted(random, key=lambda r: teacher.share(f"person/{r['request']}/{r['name']}"))[:PEOPLE], key=lambda r: r["id"])
    grouped = risks(entries, evidence, belongs, limit, types)
    mixed = sorted(({**r, "risk": k} for k, rows in grouped.items() for r in rows), key=lambda r: teacher.share(f"mixed/{r['request']}/{r['name']}"))
    mixed = [{**r, "id": f"H{i + 1:03}"} for i, r in enumerate(mixed)]
    plain = lambda rows: [{k: r[k] for k in ("id", "category", "request", "name", "all_answers")} for r in rows]  # noqa: E731
    files = {
        "relations": ("Random sample of relations", "Chosen by a hash of the texts, one relation from each category.", plain(random)),
        "selected-relations": ("Second sample of relations", "Chosen by fixed rules that the key names. **It is no random sample**, so its rates must not be mixed with the random sample.", plain(mixed)),
        "relations-for-a-person": ("Thirty relations for a person", "Part of the random sample, with the same ids.", plain(person)),
    }
    for name, (title, note, rows) in files.items():
        (blind / f"{name}.md").write_text(f"# {title}\n\n{note} {len(rows)} rows.\n\n{QUESTIONS}\n{_table(rows)}", "utf-8")
        (blind / f"{name}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", "utf-8")
    text = "# Random sample of inventories\n\nChosen by a hash of the category. For each list, write down every name that is no established kind of the category, every free description or invented name, and every pair of names for one kind.\n\n"
    (blind / "inventories.md").write_text(text + "| Id | Category | Names |\n|---|---|---|\n" + "".join(f"| {r['id']} | {r['category']} | {', '.join(r['names'])} |\n" for r in lists), "utf-8")
    (blind / "inventories.json").write_text(json.dumps([{k: r[k] for k in ("id", "category", "names")} for r in lists], indent=1, ensure_ascii=False) + "\n", "utf-8")
    split = {e.prompt: e.split for e in entries}
    facts = lambda c, n: {"evidence": evidence.get((c, n)), "encoder score": belongs.get((c, n)), "encoder accepts": None if limit is None or (c, n) not in belongs else belongs[c, n] >= limit}  # noqa: E731
    answers = {
        "encoder limit": limit,
        "relations": [{"id": r["id"], "split": split[r["category"]], **facts(r["category"], r["name"])} for r in random],
        "selected relations": [{"id": r["id"], "split": split[r["category"]], "risk": r["risk"], **facts(r["category"], r["name"])} for r in mixed],
        "inventories": [{"id": r["id"], "split": r["split"], "names": {n: facts(r["category"], n) for n in r["names"]}} for r in lists],
    }
    (key / "key.json").write_text(json.dumps(answers, indent=1, ensure_ascii=False) + "\n", "utf-8")
    return {"relations": len(random), "selected relations": {k: len(v) for k, v in grouped.items()}, "inventories": len(lists), "for a person": len(person)}


def main(argv: Sequence[str] | None = None) -> int:
    from semantic_expansion.slots import learned_feedback

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--built", type=Path, default=replacement.BUILT)
    parser.add_argument("--wordnet", type=Path)
    parser.add_argument("--listed", type=Path, help="raw.json with the lists that the encoder wrote itself")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    read = lambda name: json.loads((args.scored / name).read_text("utf-8")) if (args.scored / name).exists() else None  # noqa: E731
    entries, built = teacher.load(read("entries.json")), json.loads((args.built / "inventories.json").read_text("utf-8"))
    evidence = {(b["category"], n): v for b in built for n, v in b["evidence"].items()}
    types = {r["request"]: r["types"] for b in built for r in b["requests"]}
    belongs = {(p, n): s for p, n, s in read("belongs.json") or ()}
    limit = (read("audit.json") or {}).get("member check", {}).get("limit") if belongs else None
    stats = statistics_of(entries, types)
    found = {"statistics": stats, "comparison": compared(stats, learned_feedback.load_plan()[0])}
    args.out.mkdir(parents=True, exist_ok=True)
    save = lambda name, data: (args.out / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", "utf-8")  # noqa: E731
    save("statistics.json", found)
    save("overlap.json", overlap(entries, replacement.WordNet(args.wordnet) if args.wordnet else None))
    if belongs and args.listed:
        pictured = {" ".join(p) for p in replacement.protected()}
        save("identity-sources.json", sources_of(entries, belongs, limit, json.loads(args.listed.read_text("utf-8")), pictured))
    save("splits.json", {s: [e.prompt for e in entries if e.split == s] for s in ("train", "dev", "near", "far")})
    print(json.dumps(found | {"review": review(entries, evidence, belongs, limit, args.out / "review", types)}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
