"""Neutral references on an artificial world."""

import json
from types import SimpleNamespace

import torch

from semantic_expansion.slots import choice, learned_feedback, loop, neutral, relations, residual, teacher
from tests.test_slot_choice import SMALL, world


class Fake:
    """Answers as the encoder would: states of a kind, without any shift by a neutral prompt."""

    def __init__(self, s):
        self.s, self.asked = s, []

    def names(self, prompts, names):
        self.asked += list(zip(prompts, names))
        rows = []
        for p, n in zip(prompts, names):
            own = [i for i, k in enumerate(self.s.names) if k == n]
            rows.append(next((i for i in own if f"{self.s.entries[int(self.s.category[i])].prompt}," == p), None))
            if rows[-1] is None:
                rows[-1] = own[0]
        rows = torch.tensor(rows)
        return self.s.states[rows].float(), self.s.counts[rows], None


def prepared(trace=0.2):
    s, bank, relative, _ = world(3.0, trace)
    pooled = loop.Codes.pool(s.states, s.counts)
    x = loop.Codes.fit(pooled[s.used], s.category[s.used], 16, 16)(pooled)
    return s, bank, relative, x


def test_the_compression_is_rebuilt_even_if_directions_turned():
    s, bank, relative, x = prepared()
    turn = torch.linalg.qr(torch.randn(x.shape[1], x.shape[1], generator=torch.Generator().manual_seed(1)))[0]
    d = choice.Data(s, bank, relative, x @ turn, torch.device("cpu"))
    way = neutral.Compression(d, (16, 16))
    assert way.error < 1e-3 and torch.allclose(way(way.pool(s.states, s.counts)), d.x, atol=1e-3)


def test_recovery_never_uses_the_tested_code():
    s, bank, relative, x = prepared()
    d = choice.Data(s, bank, relative, x, torch.device("cpu"))
    hidden = {d.of("far", 0)[0]}
    kinds, names = neutral.eligible(d, hidden)
    only = {k for k in d.number.unique().tolist() if set(d.category[d.number == k].tolist()) <= hidden}
    assert not only & set(kinds.tolist()) and [teacher.key(n) for n in names] == [d.key[k] for k in kinds.tolist()]
    codes = torch.nn.functional.normalize(torch.randn(len(kinds), x.shape[1], generator=torch.Generator().manual_seed(2)), dim=1)
    refs = neutral.References(d, kinds, codes)
    got = refs.recover(codes[:5], kinds[:5])
    assert got["right"].all() and (got["distance to the own kind"] < 1e-3).all()
    assert not refs.recover(codes[:5], kinds[5:10])["right"].any() and float(refs.answers(codes[:5])["ratio"].max()) < 0.01


def test_complete_run_and_reading(tmp_path, monkeypatch):
    s, bank, relative, x = prepared()
    d = choice.Data(s, bank, relative, x, torch.device("cpu"))
    learned_feedback.save_states(s, tmp_path / "states.pt")
    torch.save({"mean": relative.mean, "std": relative.std, "basis": relative.basis}, tmp_path / "relative.pt")
    torch.save({"512": x}, tmp_path / "inputs.pt")
    monkeypatch.setattr(choice.widths, "bank_of", lambda *a: bank)
    pair = residual.Pair(d, SMALL, 5)
    pair.step()
    pair.keep(0)
    torch.save({"best": pair.kept[0], "last": pair.kept[0]}, tmp_path / "flows.pt")
    hidden = set(d.of("far", 0)[:2])
    places = set(d.of("near", 0) + d.of("far", 0)) - hidden
    control = [{"category": c, "split": s.entries[c].split, "intended": n, "kind": n} for c in sorted(places) for n in s.entries[c].names[:5]]
    (tmp_path / "exact.json").write_text(json.dumps(control))
    old = residual.Inventory(d, hidden)
    earlier = []
    for c in sorted(places):
        got = old.answers(pair.codes(residual.FLOW, 0, torch.tensor([c]))[0, :5], torch.full((5,), c))["kind"]
        earlier += [{"source": residual.READ[residual.FLOW], "category": c, "kind": d.key[k]} for k in got.tolist()]
    (tmp_path / "answers.json").write_text(json.dumps(earlier))
    fake = Fake(s)
    args = SimpleNamespace(command="encode", base=tmp_path, widths=tmp_path, flows=tmp_path / "flows.pt", control=tmp_path / "exact.json", earlier=tmp_path / "answers.json", out=tmp_path / "out", minutes=5, template="something,", second="an example,", device="cpu", hidden=hidden, sizes=(16, 16), reader=lambda a: fake)
    args.out.mkdir()
    assert neutral.run(args, SMALL) == 0
    result = json.loads((args.out / "encode.json").read_text())
    assert result["stopped"] is None and result["stored readings repeated"]["passed"] and result["gate"]["right"] > 0.5 and result["earlier answers repeated"][0] == result["earlier answers repeated"][1] == 5 * len(places)
    assert not {(f"{s.entries[c].prompt},", n) for c in hidden for n in s.entries[c].names} & set(fake.asked)
    args.command = "evaluate"
    assert neutral.run(args, SMALL) == 0 and json.loads((args.out / "evaluate.json").read_text())["recovery"] == result["recovery"]
    entries = [{"prompt": e.prompt, "split": e.split, "names": e.names} for e in s.entries]
    answers = json.loads((args.out / "answers.json").read_text())
    assert not {r["category"] for r in answers} & hidden and {r["source"] for r in answers} == set(neutral.SOURCES)
    rows, lists = neutral.draw(answers, places, entries, {}, hidden)
    assert not any(w in " ".join(lists["kinds"]) for w in ("flow", "exact")) and len(lists["missed"]) == len(lists["key of missed"])
    label = {(r["category"], teacher.key(r[f])): "V" if d.is_listed[r["category"], d.key.index(teacher.key(r[f]))] else "S" for r in rows for f in ("kind", "before") if r[f]}
    missed = {tuple(json.loads(k)): "Y" for k in lists["key of missed"]}
    found = neutral.judge(rows, label, missed, {tuple(json.loads(k)): "P" for k in lists["key of senses"]})
    exact = found["exact codes"]["all"]
    assert abs(exact.get("same kind", 0) + exact.get("synonym or alias", 0) - 1) < 1e-3 and set(found["ranking"]["all"]["valid"]) == set(neutral.SOURCES)


def test_verdicts():
    c = neutral.conclude
    assert "miss" in c(0.79, {"a": (1, True)}, 0.9) and "between" in c(0.8, {"a": (0.1, True)}, 0.9)
    assert c(0.9, {"a": (0.6, True)}, 0.9).endswith("chooses better than draws around the point") and "not better" in c(0.9, {"a": (0.6, False)}, 0.9)


def test_the_wordings_and_the_reserved_kinds():
    entries = relations.load(relations.ENTRIES)
    hidden = residual.reserved(entries)
    kinds = {teacher.key(n) for i, e in enumerate(entries) if i not in hidden for n in (*e["names"], *(e["drawn"] if e["split"] == "train" else ()))}
    assert len(kinds) == 13754 and neutral.TEMPLATE.endswith(",") and neutral.SECOND.endswith(",")
