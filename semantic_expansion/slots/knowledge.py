"""Ask the frozen text encoder of Krea 2 for kinds of a generic prompt. Nothing is trained and no image is generated.

The encoder is a complete language model. Learned slots can only select kinds that it can supply, so this command
measures the supply: which names it samples after a generic prompt, how varied they are, and which names it can list.
Sampled names are an instrument here. Using them as conditioning would be prompt expansion.
Protocol: ``docs/experiments/krea2-encoder-knowledge.md``.
"""

from __future__ import annotations

import argparse
import json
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

DRAWS, NAME_TOKENS, LIST_TOKENS = 64, 12, 160
CHAT = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
# ``place`` and ``cue`` continue the prompt where the slots stand. ``answer`` and ``list`` ask outside Krea 2's template.
SAMPLED = {
    "cue": krea2.TextEncoder.PREFIX + "{}, for example",
    "place": krea2.TextEncoder.PREFIX + "{},",
    "answer": CHAT.format("Category: {}. Name one specific member of this category. Answer with the name only."),
}
LISTED = CHAT.format("Category: {}. List 20 different members of this category. Write one name per line, without explanations.")
END = re.compile(r"[,.;:()\n]|<\|")
# The first three values are those of the stop rule for trained slots.
LIMITS = {"hit_rate": 0.25, "names": 3, "alpha": 0.05, "largest_share": 0.5, "listed_names": 5}


class Speaker:
    """The frozen language model with its output matrix, which is its input embedding."""

    def __init__(self, text: krea2.TextEncoder):
        model = text.text_encoder
        self.model, self.tokenizer = getattr(model, "language_model", model), text.tokenizer
        # In bfloat16, neighboring logits would round to equal values.
        self.table = self.model.embed_tokens.weight.float()

    @torch.no_grad()
    def tokens(self, text: str, rows: int, steps: int, generator: torch.Generator | None, done: Callable[[str], bool]) -> list[str]:
        """Continue ``text`` ``rows`` times at temperature 1, or with the most likely token if ``generator`` is None."""
        ids = torch.tensor([list(self.tokenizer(text).input_ids)] * rows, device=self.table.device)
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


def effective(counts: Counter) -> float:
    """Exponential of the entropy: the number of equally frequent items with the same spread."""
    shares = torch.tensor([float(n) for n in counts.values()])
    shares = shares / shares.sum()
    return float(torch.exp(-(shares * shares.log()).sum()))


def summarize(texts: Sequence[str], own: Mapping, other: Mapping) -> dict:
    """``other`` holds the names of another category. Its hits show how often a match is an accident."""
    phrases = Counter(phrase(t) for t in texts)
    hits = Counter(name for t in texts if (name := find(phrase(t), own)))
    top = phrases.most_common(1)[0][1]
    return {
        "hit_rate": sum(hits.values()) / len(texts),
        "names": len(hits),
        "other_rate": sum(find(phrase(t), other) is not None for t in texts) / len(texts),
        "phrases_effective": effective(phrases),
        "largest_share": top / len(texts),
        "hits": dict(hits.most_common()),
        "unlisted": dict(Counter(p for t in texts if not find(p := phrase(t), own)).most_common()),
    }


def median(values: Sequence[float]) -> float:
    """The lower median, as in the stop rule for trained slots."""
    return sorted(values)[(len(values) - 1) // 2]


def verdict(tables: Mapping[str, dict]) -> dict:
    """Apply the stop rule of the trained slots to listed names. Unlisted answers never count as valid here."""
    rows = list(tables.values())
    wins, losses = (sum(sign * (r["hit_rate"] - r["other_rate"]) > 0 for r in rows) for sign in (1, -1))
    rate, names = sum(r["hit_rate"] for r in rows) / len(rows), median([r["names"] for r in rows])
    share, p = median([r["largest_share"] for r in rows]), sign_test(wins, losses)
    passed = rate >= LIMITS["hit_rate"] and names >= LIMITS["names"] and p <= LIMITS["alpha"]
    return {"verdict": "pass" if passed else "fail", "narrow": share > LIMITS["largest_share"], "hit_rate": rate, "median_names": names,
            "median_largest_share": share, "median_phrases_effective": median([r["phrases_effective"] for r in rows]),
            "wins": wins, "losses": losses, "p_value": p, "categories": len(rows)}  # fmt: skip


def read_list(text: str, own: Mapping) -> dict:
    lines = [" ".join(inventory.words(re.sub(r"^\s*[\d.)*-]+\s*", "", line))) for line in text.split("<|", 1)[0].splitlines()]
    lines = list(dict.fromkeys(line for line in lines if line))
    found = {line: find(line, own) for line in lines}
    return {"lines": len(lines), "names": len({n for n in found.values() if n}), "unlisted": [line for line, n in found.items() if not n]}


def groups(splits: Mapping[str, Sequence[inventory.Category]]) -> dict[str, dict[str, dict]]:
    """Generic prompts with the names that count for each.

    ``dev`` decides. ``train`` repeats it on more categories, because nothing is fitted here. ``target`` holds the two
    development hierarchies of the image tests. The test categories of the slots and held-out hierarchies are not read.
    """
    found = {s: {c.prompt: forms_of({n: (n,) for n in c.names}) for c in splits[s]} for s in ("dev", "train")}
    found["target"] = {}
    for hierarchy_id, prompt in (("tropical-plants", "tropical plants"), ("landforms", "a geological formation")):
        concepts = contract.load_hierarchies()[hierarchy_id]["concepts"]
        found["target"][prompt] = forms_of({c["prompt_name"]: concept_forms(c) for c in concepts})
    return found


def concept_forms(concept: Mapping) -> set[str]:
    """``a Monstera plant`` also counts as ``Monstera``."""
    names = {concept["prompt_name"], concept["concept_id"].split(".", 1)[1].replace("-", " "), *concept.get("aliases", [])}
    return names | {short for n in names if (short := re.sub(r" (plant|tree)$", "", n))}


def measure(speaker: Speaker, prompts: Mapping[str, Mapping[str, dict]], log: Callable[[str], None] = print) -> dict:
    result: dict = {"limits": LIMITS, "draws": DRAWS, "forms": {}, "lists": {}}
    todo, done, started = sum(len(p) for p in prompts.values()) * len(SAMPLED), 0, time.monotonic()
    for f, (form, text) in enumerate(SAMPLED.items()):
        result["forms"][form] = {}
        for group, categories in prompts.items():
            names, tables = list(categories.values()), {}
            for i, (prompt, own) in enumerate(categories.items()):
                draw = torch.Generator().manual_seed(1000 * f + i)
                texts = speaker.tokens(text.format(prompt), DRAWS, NAME_TOKENS, draw, complete)
                tables[prompt] = summarize(texts, own, names[(i + 1) % len(names)])
                done += 1
                log(f"{form}, {done}/{todo} prompts, {(time.monotonic() - started) / done * (todo - done):.0f} s left before the lists")
            # Two target prompts are no sample of categories.
            result["forms"][form][group] = {**({} if group == "target" else {"verdict": verdict(tables)}), "categories": tables}
    for group in ("dev", "target"):
        tables = {p: read_list(speaker.tokens(LISTED.format(p), 1, LIST_TOKENS, None, lambda t: "<|" in t)[0], own)
                  for p, own in prompts[group].items()}  # fmt: skip
        result["lists"][group] = {"median_names": median([t["names"] for t in tables.values()]), "categories": tables}
    result["reading"] = reading(result)
    return result


def reading(result: Mapping) -> str:
    """The reading that the protocol fixes for each outcome on the development categories."""
    cue, answer = (result["forms"][form]["dev"]["verdict"] for form in ("cue", "answer"))
    if cue["verdict"] == "pass" and not cue["narrow"]:
        return "varied choice after a cue"
    knows = result["lists"]["dev"]["median_names"] >= LIMITS["listed_names"]
    if cue["verdict"] == "pass" or answer["verdict"] == "pass" or knows:
        return "kinds are known, but the choice after the cue is narrow or missing"
    return "no evidence that the encoder supplies kinds; read the unlisted answers before a conclusion"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text-encoder", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/krea2-encoder-knowledge"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    contract.check_files()
    file = args.out / "knowledge.json"
    if file.exists():
        raise FileExistsError(f"{file.name} exists; use another folder for another run")
    args.out.mkdir(parents=True, exist_ok=True)

    def log(text: str) -> None:
        print(text, flush=True)
        (args.out / "progress.txt").write_text(text + "\n")

    def hashes() -> list[str]:
        return [krea2.sha256_file(f, use_cache=False) for f in krea2.resolve_weight_files(args.text_encoder)]

    before, started = hashes(), time.monotonic()
    speaker = Speaker(krea2.TextEncoder.load(args.text_encoder, args.tokenizer, args.device))
    result = measure(speaker, groups(inventory.load()[0]), log)
    result["seconds"] = time.monotonic() - started
    if args.device == "cuda":
        result["peak_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
    commit, changed = generate.code_state(contract.ROOT)
    result["run"] = {"commit": commit, "uncommitted_changes": changed, "torch": torch.__version__,
                     "text_encoder_sha256": before, "file_unchanged": hashes() == before}  # fmt: skip
    file.write_text(json.dumps(result, indent=1))
    log(f"done: {result['reading']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
