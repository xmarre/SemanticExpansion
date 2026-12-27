"""Remove confirmed wrong relations from the frozen training text, without a new audit and without a new split.

``python -m semantic_expansion.slots.amendment --out FOLDER`` writes the complete input of ``learned_feedback run``: the
amended relations, the audit with the member check of the scored text, the sample and the reading that accepts it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from semantic_expansion import contract
from semantic_expansion.slots import learned_feedback, supervision, teacher

FROZEN = contract.ROOT / "training" / "replacement" / "frozen" / "entries.json"
CHANGES = contract.ROOT / "training" / "replacement" / "amendment-1" / "changes.json"
RESULTS = contract.ROOT / "results" / "krea2-replacement-text"
LEAST_ANSWERS = 2


def apply(entries: Sequence[teacher.Entry], changes: Sequence[Mapping]) -> tuple[list[teacher.Entry], list[dict]]:
    """Removals only. Evaluation categories cannot change. The second value lists everything that is gone."""
    out, gone = {e.prompt: e for e in entries}, []
    for change in changes:
        e, names = out[change["category"]], set(change["remove"])
        if e.split != "train":
            raise ValueError(f"only training relations can change: {e.prompt}")
        if missing := names - set(e.names):
            raise ValueError(f"{e.prompt} has no {sorted(missing)}")
        only = change.get("request")
        if only and only not in {t for t, _ in e.requests}:
            raise ValueError(f"{e.prompt} has no request {only!r}")
        requests = []
        for text, answers in e.requests:
            left = [n for n in answers if n not in names] if only in (None, text) else list(answers)
            if len(left) == len(answers) or sum(n not in e.withheld for n in left) >= LEAST_ANSWERS:
                requests.append((text, left))
            else:
                gone.append({"category": e.prompt, "request": text, "left": left})
        if not only:
            e = dataclasses.replace(e, names=type(e.names)(n for n in e.names if n not in names), withheld=type(e.withheld)(n for n in e.withheld if n not in names))
            if len(e.names) < teacher.LEAST:
                raise ValueError(f"{e.prompt} would keep fewer than {teacher.LEAST} names")
        out[e.prompt] = dataclasses.replace(e, requests=type(e.requests)(requests))
        gone += [{"category": e.prompt, "name": n, "only from": only} for n in change["remove"]]
    return list(out.values()), gone


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    read = lambda file: json.loads(file.read_text("utf-8"))  # noqa: E731
    frozen = teacher.load(read(FROZEN))
    entries, gone = apply(frozen, read(CHANGES)["changes"])
    scores = {(p, n): s for p, n, s in read(RESULTS / "first-scores" / "controls.json")}
    checked = supervision.member_check(scores, supervision.pairs())
    checked["harder groups"] = supervision.group_check(scores, checked["limit"])
    report = teacher.report(entries, {}) | {"member check": checked, "removed by the amendment": gone}
    size, needed = {k: v["categories"] for k, v in report["splits"].items()}, learned_feedback.NEEDED
    report["ready"] = {"training categories": size["train"] >= needed["train"], "near categories": size["near"] >= needed["test"], "far categories": size["far"] >= needed["test"], "member check": checked["passed"]}
    # The reading judges the frozen text, so its sample is the sample of that text.
    sample, reading = supervision.sample(frozen, teacher.share), read(RESULTS / "audit" / "independent-reading.json")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in {"entries": teacher.dump(entries), "audit": report, "sample": sample, "read": reading, "accepted": supervision.accept(sample, reading["relations"], reading["lists"])}.items():
        (args.out / f"{name}.json").write_text(json.dumps(value, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps({"splits": report["splits"], "ready": report["ready"], "removed": gone}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
