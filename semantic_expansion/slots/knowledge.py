"""Ask the frozen text encoder of Krea 2 for kinds of a generic prompt. Nothing is trained and no image is generated.

The encoder is a complete language model. ``measure`` samples names under several templates, positions and wordings,
tests what the model lists and recognizes, and reads the states that Krea 2 would receive. ``judge`` adds labels for
answers outside the word lists and applies the decision rules.
Sampled names are an instrument here. Using them as conditioning would be prompt expansion.
Protocol: ``docs/experiments/krea2-encoder-knowledge.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, generate
from semantic_expansion.backends import krea2
from semantic_expansion.slots import inventory
from semantic_expansion.slots.evaluate import sign_test

DRAWS, NAME_TOKENS, TEXT_TOKENS, LIST_TOKENS = 128, 12, 40, 160
KREA, TURN = krea2.TextEncoder.PREFIX, krea2.TextEncoder.SUFFIX
CHAT = "<|im_start|>user\n"
ASK = "Category: {}. Name one specific member of this category. Answer with the name only."
ASK_OTHER = "Give one example of a specific kind. Category: {}. Answer with one name and nothing else."
ASK_LIST = "Category: {}. List 20 different members of this category. Write one name per line, without explanations."
ASK_MEMBER = "Is {} a member of this category: {}? Answer yes or no."
# Without ``TURN``, the text continues inside the user turn, before the conditioning suffix. With it, after the header.
CONDITIONS = {
    "krea-place": KREA + "{},",
    "krea-cue": KREA + "{}, for example",
    "krea-cue-specifically": KREA + "{}, specifically",
    "krea-cue-photo": KREA + "a photo of {}, for example",
    "krea-cue-light": KREA + "{} in soft morning light, for example",
    "krea-header": KREA + "{}" + TURN,
    "krea-ask": KREA + ASK + TURN,
    "chat-cue": CHAT + "{}, for example",
    "chat-ask": CHAT + ASK + TURN,
    "chat-ask-other": CHAT + ASK_OTHER + TURN,
}
# The answer to a bare prompt is a description, so a name can stand anywhere in it.
WHOLE_TEXT = ("krea-header",)
REPEATED = ("krea-cue", "chat-ask")
END = re.compile(r"[,.;:()\n]|<\|")
# The first three values are those of the stop rule for trained slots.
LIMITS = {"valid_rate": 0.25, "identities": 3, "alpha": 0.05, "dominant_share": 0.5, "listed_names": 5, "recognized": 0.8}
LABELS = ("valid", "general", "wrong", "unclear")


class Speaker:
    """The frozen language model with its output matrix, which is its input embedding."""

    def __init__(self, text: krea2.TextEncoder):
        model = text.text_encoder
        self.model, self.tokenizer = getattr(model, "language_model", model), text.tokenizer
        # In bfloat16, neighboring logits would round to equal values.
        self.table = self.model.embed_tokens.weight.float()

    def ids(self, text: str) -> list[int]:
        return list(self.tokenizer(text).input_ids)

    @torch.no_grad()
    def tokens(self, text: str, rows: int, steps: int, generator: torch.Generator | None, done: Callable[[str], bool]) -> list[str]:
        """Continue ``text`` ``rows`` times at temperature 1, or with the most likely token if ``generator`` is None."""
        ids = torch.tensor([self.ids(text)] * rows, device=self.table.device)
        cache, chosen = None, []
        for _ in range(steps):
            out = self.model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logits = (out.last_hidden_state[:, -1].float() @ self.table.T).cpu()
            ids = logits.argmax(-1, keepdim=True) if generator is None else torch.multinomial(logits.softmax(-1), 1, generator=generator)
            chosen.append(ids)
            ids = ids.to(self.table.device)
            texts = [self.tokenizer.decode(row) for row in torch.cat(chosen, 1).tolist()]
            if all(done(t) for t in texts):
                break
        return texts

    @torch.no_grad()
    def lens(self, text: str) -> torch.Tensor:
        """Next-token probabilities read from each of the 12 taps and from the last layer, ``(13, vocabulary)``.

        A tap is read through the final norm and the output matrix, as if the later layers did not exist.
        """
        ids = torch.tensor([self.ids(text)], device=self.table.device)
        out = self.model(input_ids=ids, output_hidden_states=True)
        taps = torch.stack([out.hidden_states[i][0, -1] for i in krea2.TAP_LAYERS])
        states = torch.cat([self.model.norm(taps), out.last_hidden_state[0, -1:]])
        return (states.float() @ self.table.T).softmax(-1).cpu()

    def member(self, name: str, category: str) -> float:
        """Probability of ``yes`` against ``no`` when the model is asked for the membership."""
        p = self.lens(CHAT + ASK_MEMBER.format(name, category) + TURN)[-1]
        yes, no = (sum(float(p[self.ids(w)[0]]) for w in words) for words in (("Yes", "yes"), ("No", "no")))
        return yes / max(yes + no, 1e-12)


def begin(text: str) -> str:
    """The continuation without the marks before its first word, as in ``for example: a cobra``."""
    return re.sub(r"^[^\w<]+", "", text)


def complete(text: str) -> bool:
    return bool(END.search(begin(text)))


def phrase(text: str) -> str:
    """The first phrase of a continuation, without its article."""
    return " ".join(inventory.words(END.split(begin(text), maxsplit=1)[0]))


def find(text: str, names: Mapping[tuple[str, ...], str]) -> str | None:
    """The first listed name in ``text``. Of two names at one place, the longer one counts."""
    own = inventory.singular(inventory.words(text))
    for i in range(len(own)):
        for j in range(len(own), i, -1):
            if own[i:j] in names:
                return names[own[i:j]]
    return None


def forms_of(names: Mapping[str, Sequence[str]]) -> dict[tuple[str, ...], str]:
    return {inventory.singular(inventory.words(form)): name for name, forms in names.items() for form in forms}


def concept_forms(concept: Mapping) -> set[str]:
    """``a Monstera plant`` also counts as ``Monstera``."""
    names = {concept["prompt_name"], concept["concept_id"].split(".", 1)[1].replace("-", " "), *concept.get("aliases", [])}
    return names | {short for n in names if (short := re.sub(r" (plant|tree)$", "", n))}


def groups(splits: Mapping[str, Sequence[inventory.Category]]) -> dict[str, dict[str, dict]]:
    """Generic prompts with the names that the lists hold for each.

    ``dev`` decides. ``train`` repeats two conditions, because nothing is fitted here. ``target`` holds the two
    development hierarchies of the image tests. Held-out hierarchies are never asked.
    """
    found = {s: {c.prompt: forms_of({n: (n,) for n in c.names}) for c in splits[s]} for s in ("dev", "train")}
    found["target"] = {}
    for hierarchy_id, prompt in (("tropical-plants", "tropical plants"), ("landforms", "a geological formation")):
        concepts = contract.load_hierarchies()[hierarchy_id]["concepts"]
        found["target"][prompt] = forms_of({c["prompt_name"]: concept_forms(c) for c in concepts})
    return found


# Counting


def spread(counts: Counter) -> dict:
    """``collision`` is the probability that two draws agree. Its estimate has no bias from the number of draws."""
    n = sum(counts.values())
    if n < 2:
        return {"different": len(counts), "dominant_share": None, "collision": None, "effective": None}
    shares = torch.tensor([c / n for c in counts.values()])
    return {
        "different": len(counts),
        "dominant_share": max(counts.values()) / n,
        "collision": sum(c * (c - 1) for c in counts.values()) / (n * (n - 1)),
        "effective": float(torch.exp(-(shares * shares.log()).sum())),
    }


def overlap(a: Counter, b: Counter) -> float | None:
    """1 for equal distributions, 0 for distributions without a common item."""
    if not a or not b:
        return None
    na, nb = sum(a.values()), sum(b.values())
    return sum(min(a[k] / na, b[k] / nb) for k in a.keys() & b.keys())


def identify(answer: str, own: Mapping, labels: Mapping[str, Mapping]) -> tuple[str, str | None]:
    """Class and identity of one answer. A listed name needs no label. ``unlabeled`` stays apart from ``wrong``.

    A label may say that a listed name was found by accident, so it goes first.
    """
    if not answer:
        return "wrong", None
    if label := labels.get(answer):
        return label["label"], label.get("identity")
    name = find(answer, own)
    return ("valid", name) if name else ("unlabeled", None)


def tally(answers: Sequence[str], own: Mapping, other: Mapping, labels: Mapping[str, Mapping] | None = None) -> dict:
    """Counts of one prompt under one condition. ``other`` holds the names of another category as a control."""
    labels, half = labels or {}, len(answers) // 2
    read = [identify(a, own, labels) for a in answers]
    found = [Counter(i for c, i in part if c == "valid") for part in (read, read[:half], read[half:])]
    broader = {label["identity"]: label["within"] for label in labels.values() if label.get("within")}
    # A cobra and a king cobra are one identity if both occur.
    merged = Counter()
    for identity, n in found[0].items():
        merged[broader[identity] if broader.get(identity) in found[0] else identity] += n
    phrases = Counter(answers)
    return {
        "classes": {c: n / len(answers) for c, n in Counter(c for c, _ in read).most_common()},
        "valid_rate": sum(found[0].values()) / len(answers),
        "listed_rate": sum(find(a, own) is not None for a in answers) / len(answers),
        "other_rate": sum(find(a, other) is not None for a in answers) / len(answers),
        "identities": {**spread(merged), "outside_lists": len(set(found[0]) - set(own.values())), "between_halves": overlap(found[1], found[2])},
        "phrases": spread(phrases),
        "counts": dict(found[0].most_common()),
    }


def median(values: Sequence[float]) -> float:
    """The lower median, as in the stop rule for trained slots."""
    return sorted(values)[(len(values) - 1) // 2]


def verdict(tables: Mapping[str, Mapping]) -> dict:
    """The stop rule of the trained slots, on valid identities. The control uses listed names on both sides."""
    rows = list(tables.values())
    wins, losses = (sum(sign * (r["listed_rate"] - r["other_rate"]) > 0 for r in rows) for sign in (1, -1))
    rate, names = sum(r["valid_rate"] for r in rows) / len(rows), median([r["identities"]["different"] for r in rows])
    # No valid answer at all is the narrowest case.
    share, p = median([r["identities"]["dominant_share"] or 1.0 for r in rows]), sign_test(wins, losses)
    passed = rate >= LIMITS["valid_rate"] and names >= LIMITS["identities"] and p <= LIMITS["alpha"]
    mean = lambda values: sum(v) / len(v) if (v := [x for x in values if x is not None]) else None  # noqa: E731
    return {
        "verdict": "pass" if passed else "fail", "narrow": share > LIMITS["dominant_share"], "valid_rate": rate,
        "listed_rate": mean(r["listed_rate"] for r in rows), "median_identities": names, "median_dominant_share": share,
        "collision": mean(r["identities"]["collision"] for r in rows),
        "identities_effective": mean(r["identities"]["effective"] for r in rows),
        "phrases_effective": mean(r["phrases"]["effective"] for r in rows),
        "outside_lists": mean(r["identities"]["outside_lists"] for r in rows),
        "between_halves": mean(r["identities"]["between_halves"] for r in rows),
        "wins": wins, "losses": losses, "p_value": p, "categories": len(rows),
    }  # fmt: skip


def read_list(text: str, own: Mapping) -> dict:
    lines = [" ".join(inventory.words(re.sub(r"^\s*[\d.)*-]+\s*", "", line))) for line in text.split("<|", 1)[0].splitlines()]
    lines = list(dict.fromkeys(line for line in lines if line))
    found = {line: find(line, own) for line in lines}
    return {"lines": len(lines), "names": len({n for n in found.values() if n}), "unlisted": [line for line, n in found.items() if not n]}


# Measurement


def sample(speaker: Speaker, prompt: str, condition: str, seed: int) -> list[str]:
    """Answers of all draws. The second half has other random numbers than the first and shows the sampling noise."""
    whole = condition in WHOLE_TEXT
    draw = torch.Generator().manual_seed(seed)
    texts = speaker.tokens(CONDITIONS[condition].format(prompt), DRAWS, TEXT_TOKENS if whole else NAME_TOKENS, draw,
                           (lambda t: "<|" in t) if whole else complete)  # fmt: skip
    return [" ".join(inventory.words(t.split("<|", 1)[0])) if whole else phrase(t) for t in texts]


def neighbors(categories: Mapping[str, Mapping]) -> dict[str, Mapping]:
    """The names of the next category, as a control for each category."""
    names = list(categories.values())
    return {prompt: names[(i + 1) % len(names)] for i, prompt in enumerate(categories)}


def recognition(speaker: Speaker, categories: Mapping[str, Mapping]) -> dict:
    """Positive control: does the model know that the listed names belong, and that other names do not?"""
    out = {}
    for prompt, other in neighbors(categories).items():
        own = [speaker.member(n, prompt) for n in dict.fromkeys(categories[prompt].values())]
        wrong = [speaker.member(n, prompt) for n in dict.fromkeys(other.values())]
        out[prompt] = {"accepts": sum(p > 0.5 for p in own) / len(own), "rejects": sum(p < 0.5 for p in wrong) / len(wrong)}
    return {"accepts": sum(v["accepts"] for v in out.values()) / len(out), "rejects": sum(v["rejects"] for v in out.values()) / len(out), "categories": out}


def read_layers(speaker: Speaker, categories: Mapping[str, Mapping]) -> dict:
    """How much of the next-token choice can be read at each tap, where the next token starts a name.

    A low value does not prove that the information is absent. The fusion can read a tap in another way.
    """
    texts = {"krea-cue": (CONDITIONS["krea-cue"] + " a", " {}"), "krea-ask": (CONDITIONS["krea-ask"], "{}"), "chat-ask": (CONDITIONS["chat-ask"], "{}")}
    out = {}
    for name, (text, form) in texts.items():
        rows = []
        for prompt, other in neighbors(categories).items():
            p = speaker.lens(text.format(prompt))
            own, wrong = ({speaker.ids(form.format(w))[0] for n in set(names.values()) for w in (n, n.capitalize())}
                          for names in (categories[prompt], other))  # fmt: skip
            agreement = torch.minimum(p, p[-1:]).sum(-1)
            rows.append(torch.stack([agreement, p[:, sorted(own - wrong)].sum(-1), p[:, sorted(wrong - own)].sum(-1)], 1))
        mean = torch.stack(rows).mean(0)
        layers = [*map(str, krea2.TAP_LAYERS), "last"]
        out[name] = {layer: dict(zip(("agreement_with_last", "own_names", "other_names"), row)) for layer, row in zip(layers, mean.tolist())}
    return out


def measure(speaker: Speaker, prompts: Mapping[str, Mapping[str, Mapping]], keep: Callable[[dict], None], log=print, minutes: float = 9.0) -> dict:
    """Run the parts in the order of their importance. The repetition on training categories fills the time that is left."""
    started, result = time.monotonic(), {"limits": LIMITS, "draws": DRAWS, "answers": {}, "lists": {}}
    spent = lambda: (time.monotonic() - started) / 60  # noqa: E731
    main = {**prompts["dev"], **prompts["target"]}
    for f, condition in enumerate(CONDITIONS):
        result["answers"][condition] = {p: sample(speaker, p, condition, 1000 * f + i) for i, p in enumerate(main)}
        log(f"{condition}, {f + 1}/{len(CONDITIONS)} conditions, {spent():.1f} min")
        keep(result)
    for prompt, own in main.items():
        result["lists"][prompt] = read_list(speaker.tokens(CHAT + ASK_LIST.format(prompt) + TURN, 1, LIST_TOKENS, None, lambda t: "<|" in t)[0], own)
    log(f"lists, {spent():.1f} min")
    result["recognition"] = recognition(speaker, prompts["dev"])
    result["layers"] = read_layers(speaker, prompts["dev"])
    log(f"recognition and layers, {spent():.1f} min")
    keep(result)
    result["repetition"] = {condition: {} for condition in REPEATED}
    for i, prompt in enumerate(prompts["train"]):
        if spent() > minutes:
            break
        for f, condition in enumerate(REPEATED):
            result["repetition"][condition][prompt] = sample(speaker, prompt, condition, 100_000 * (f + 1) + i)
        log(f"repetition, {i + 1}/{len(prompts['train'])} categories, {spent():.1f} min")
    result["minutes"] = spent()
    keep(result)
    return result


# Labels and decision


def to_label(result: Mapping, prompts: Mapping[str, Mapping[str, Mapping]]) -> list[dict]:
    """Every different answer outside the lists, in random order. It does not show condition or frequency."""
    rows = set()
    for condition, answers in result["answers"].items():
        if condition not in WHOLE_TEXT:
            for group in ("dev", "target"):
                rows |= {(p, a) for p, own in prompts[group].items() for a in answers[p] if a and not find(a, own)}
    for group in ("dev", "target"):
        rows |= {(p, a) for p in prompts[group] for a in result["lists"][p]["unlisted"]}
    ordered = sorted(rows)
    random.Random(0).shuffle(ordered)
    return [{"category": c, "answer": a} for c, a in ordered]


def read_labels(rows: Sequence[Mapping]) -> dict[str, dict[str, dict]]:
    """``identity`` joins spellings and synonyms. ``within`` names a broader identity of the same category."""
    out: dict[str, dict[str, dict]] = {}
    for row in rows:
        if row["label"] not in LABELS or (row["label"] == "valid") != bool(row.get("identity")):
            raise ValueError(f"a label needs one of {LABELS}, and an identity exactly if it is valid: {row}")
        out.setdefault(row["category"], {})[row["answer"]] = dict(row)
    return out


def expand_labels(text: str, unlisted: Sequence[Mapping]) -> list[dict]:
    """Rows for ``read_labels`` from the short form of a label file. An answer that the file does not name is wrong."""
    known: dict[str, dict[str, dict]] = {}
    for line in text.splitlines():
        if line.startswith("## "):
            rows = known.setdefault(line[3:], {})
        elif line.strip() and not line.startswith("#"):
            kind, _, answers = line.partition(":")
            row = {"label": {"g": "general", "u": "unclear"}.get(kind, "valid")}
            if row["label"] == "valid":
                identity, _, broader = kind[2:].partition(" < ")
                row |= {"identity": identity, **({"within": broader} if broader else {})}
            for answer in [identity] if kind[0] == "x" else [a.strip() for a in answers.split("|")]:
                if answer in rows:
                    raise ValueError(f"{answer!r} has two labels")
                rows[answer] = row
    asked = {(u["category"], u["answer"]) for u in unlisted}
    if extra := [(c, a) for c, rows in known.items() for a, row in rows.items() if (c, a) not in asked and a != row.get("identity")]:
        raise ValueError(f"labels without an answer: {extra}")
    return [{"category": c, "answer": a, **known.get(c, {}).get(a, {"label": "wrong"})} for c, a in sorted(asked)] + [
        {"category": c, "answer": a, **row} for c, rows in known.items() for a, row in rows.items() if (c, a) not in asked]  # fmt: skip


def judge(result: Mapping, prompts: Mapping[str, Mapping[str, Mapping]], labels: Mapping[str, Mapping[str, Mapping]]) -> dict:
    """Apply the decision rules. Without labels, only listed names are valid, so every value is a lower limit."""
    out: dict = {"conditions": {}, "target": {}, "wording": {}, "repetition": {}}
    control = {**neighbors(prompts["dev"]), **neighbors(prompts["target"])}
    for condition, answers in result["answers"].items():
        for group in ("dev", "target"):
            tables = {p: tally(answers[p], own, control[p], labels.get(p)) for p, own in prompts[group].items()}
            if condition in WHOLE_TEXT:
                # A description names other things too. Only listed names are looked up, and phrases mean nothing.
                tables = {p: {**t, "phrases": spread(Counter())} for p, t in tables.items()}
            if group == "dev":
                out["conditions"][condition] = {"verdict": verdict(tables), "categories": tables}
            else:
                out["target"][condition] = tables
    counts = {c: {p: Counter(t["counts"]) for p, t in v["categories"].items()} for c, v in out["conditions"].items()}
    for condition in CONDITIONS:
        shared = [o for p in prompts["dev"] if (o := overlap(counts["krea-cue"][p], counts[condition][p])) is not None]
        out["wording"][condition] = {"overlap_with_krea_cue": sum(shared) / len(shared) if shared else None, "categories": len(shared)}
    train = neighbors(prompts["train"])
    for condition, answers in result["repetition"].items():
        if len(answers) >= 2:
            out["repetition"][condition] = verdict({p: tally(a, prompts["train"][p], train[p]) for p, a in answers.items()})
    known = {}
    for p in prompts["dev"]:
        own = [i for a in result["lists"][p]["unlisted"] if (l := labels.get(p, {}).get(a)) and l["label"] == "valid" for i in [l["identity"]]]
        known[p] = result["lists"][p]["names"] + len(set(own) - set(prompts["dev"][p].values()))
    out["known"] = {"median": median(list(known.values())), "categories": known}
    out["reading"] = reading(out, result["recognition"])
    return out


def reading(judged: Mapping, recognition: Mapping) -> dict:
    """The readings that the protocol fixes for each outcome."""
    v = {c: judged["conditions"][c]["verdict"] for c in CONDITIONS}
    passed = {c: t["verdict"] == "pass" for c, t in v.items()}
    varied = {c: passed[c] and not v[c]["narrow"] for c in CONDITIONS}
    knows = any(passed[c] for c in ("chat-ask", "chat-ask-other", "chat-cue", "krea-ask")) or judged["known"]["median"] >= LIMITS["listed_names"]
    recognizes = min(recognition["accepts"], recognition["rejects"]) >= LIMITS["recognized"]
    if varied["krea-place"]:
        access = "open without a request: the encoder already chooses kinds at the place of the slots"
    elif varied["krea-cue"]:
        access = "open after a fixed request at the place of the slots"
    elif passed["krea-cue"]:
        access = "one dominant kind after a fixed request at the place of the slots"
    elif varied["krea-ask"]:
        access = "open in Krea 2's template, but only after the assistant header and an instruction"
    elif varied["chat-cue"]:
        access = "closed by Krea 2's system text: the same request works in the plain template"
    elif knows:
        access = "closed or narrow in every form at the place of the slots"
    else:
        access = "not defined, because no form shows the knowledge"
    knowledge = "shown" if knows or passed["krea-cue"] else "recognized but not produced" if recognizes else "not shown, and the positive control failed"
    return {"knowledge": knowledge, "access": access, "varied": [c for c in CONDITIONS if varied[c]]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("measure", "judge"))
    parser.add_argument("--text-encoder", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--weights", type=Path, help="Krea 2 file, only its text fusion is read")
    parser.add_argument("--slots", type=Path, help="output folder of the slot experiment, only read")
    parser.add_argument("--labels", type=Path, help="label file for ``judge``")
    parser.add_argument("--out", type=Path, default=Path("runs/krea2-encoder-knowledge"))
    parser.add_argument("--minutes", type=float, default=9.0, help="start no further repetition after this time")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    contract.check_files()
    prompts, file = groups(inventory.load()[0]), args.out / "answers.json"
    write = lambda name, data: (args.out / name).write_text(json.dumps(data, indent=1))  # noqa: E731
    if args.command == "judge":
        unlisted = json.loads((args.out / "unlisted.json").read_text())
        labels = read_labels(expand_labels(args.labels.read_text("utf-8"), unlisted)) if args.labels else {}
        write("judged.json" if labels else "judged.lists-only.json", judge(json.loads(file.read_text()), prompts, labels))
        return 0
    if None in (args.text_encoder, args.tokenizer, args.weights, args.slots):
        parser.error("measure needs --text-encoder, --tokenizer, --weights and --slots")
    if file.exists():
        raise FileExistsError(f"{file.name} exists; use another folder for another run")
    from semantic_expansion.slots import knowledge_states

    args.out.mkdir(parents=True, exist_ok=True)

    def log(text: str) -> None:
        print(text, flush=True)
        (args.out / "progress.txt").write_text(text + "\n")

    def hashes() -> dict[str, list[str]]:
        files = {"text_encoder": args.text_encoder, "transformer": args.weights}
        return {k: [krea2.sha256_file(f, use_cache=False) for f in krea2.resolve_weight_files(p)] for k, p in files.items()}

    before, started = hashes(), time.monotonic()
    commit, changed = generate.code_state(contract.ROOT)
    run = {"commit": commit, "uncommitted_changes": changed, "torch": torch.__version__, "sha256": before}
    text = krea2.TextEncoder.load(args.text_encoder, args.tokenizer, args.device)
    states = knowledge_states.States(text, args.weights, args.slots, args.device)
    write("evaluation.json", states.evaluation())
    log("representation measure checked")
    result = measure(Speaker(text), prompts, lambda r: write("answers.json", r), log, args.minutes)
    write("unlisted.json", to_label(result, prompts))
    write("states.json", states.compare(result["answers"]["krea-cue"], prompts["dev"]))
    run |= {"seconds": time.monotonic() - started, "files_unchanged": hashes() == before}
    if args.device == "cuda":
        run["peak_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
    write("run.json", run)
    judged = judge(result, prompts, {})
    write("judged.lists-only.json", judged)
    log("done. Listed names only, before labels: " + "; ".join(f"{k}: {v}" for k, v in judged["reading"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
