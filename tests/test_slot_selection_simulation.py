"""The artificial world must hold what the study claims about it."""

import torch

from semantic_expansion.slots import selection_simulation as sim


def test_stored_contexts_keep_their_own_kinds():
    w = sim.world(0, 60)
    for groups in (None, 5):
        source = sim.Choices(w, 200, 0, groups)
        pairs = {tuple(c.tolist()): k.tolist() for c, k in zip(*source.stored)}
        context, kinds = source.batch(64)
        assert all(pairs[tuple(c.tolist())] == k.tolist() for c, k in zip(context, kinds)) and len(pairs) == 200
    assert not (sim.unit(source.pool[:, None]) @ w.pool[::5].T > 0.9999).any()


def test_the_context_holds_the_kinds_and_withheld_kinds_are_in_no_list():
    w = sim.world(0, 200)
    listed = w.identity[:, : sim.KINDS // 2]
    assert (listed % 5 == 0).float().mean() < 0.01 and (w.identity[:, sim.KINDS // 2 :] % 5 == 0).float().mean() > 0.3
    assert sim.reference(w, range(20))["valid"] > 0.7
    other = sim.World(w.codes, w.identity, w.context.roll(1, 0), w.pattern, w.pool)
    assert sim.reference(other, range(20))["valid"] < 0.05


def test_every_study_runs_on_few_steps(monkeypatch, tmp_path):
    monkeypatch.setattr(sim, "JOBS", {"contexts": [(64, 8, "set", 3), (64, 8, "set", 3, 4096, True), (64, None, "list", 3), (None, None, "draws", 3)], "objectives": [(40, o, 3) for o in ("assignment", "energy+critic", "codes")], "blind": [(40, "codes", 3)]})
    for study in sim.JOBS:
        assert sim.main([study, "--seeds", "1", "--out", str(tmp_path / study)]) == 0
