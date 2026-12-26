import numpy as np
import pytest

from semantic_expansion import metrics as m, records
from semantic_expansion.judge import decision as d
from semantic_expansion.judge.calibrate import load_hierarchies


def noisy(k, error):
    """Confusion matrix that spreads errors evenly. The last row and column are 'other'."""
    return np.full((k, k), error / (k - 1)) + np.eye(k) * (1 - error - error / (k - 1))


def test_correction_removes_false_coverage():
    k = 11
    matrix = noisy(k, 0.3)
    truth = np.zeros(k)
    truth[0] = 1.0
    raw = truth @ matrix
    assert m.effective_concepts(raw) > 3
    assert m.effective_concepts(m.estimate_distribution(raw * 1000, matrix)) == pytest.approx(1, abs=0.05)


def test_correction_keeps_true_coverage():
    k = 11
    truth = np.r_[np.full(5, 0.2), np.zeros(6)]
    p = m.estimate_distribution(truth @ noisy(k, 0.3) * 1000, noisy(k, 0.3))
    assert m.effective_concepts(p) == pytest.approx(5, abs=0.1)


def test_undetectable_concept_cannot_create_coverage():
    counts = np.array([[9, 0, 0, 1], [0, 9, 0, 1], [0, 1, 0, 9], [0, 0, 1, 9]])
    reduced, index = m.merge_undetectable(counts)
    assert reduced.tolist() == [[9, 0, 1], [0, 9, 1], [0, 0, 10]]
    assert index.tolist() == [0, 1, 2, 2]
    unnamed = np.full(40, 3)
    out = m.compare_arms({"a": (np.r_[np.zeros(20, int), unnamed], np.arange(60))}, counts, draws=50)
    assert out["a"]["effective_concepts"]["estimate"] == pytest.approx(1, abs=0.1)


def test_expected_distinct():
    assert m.expected_distinct([0.5, 0.5, 0.0], 1) == pytest.approx(1)
    assert m.expected_distinct([1.0, 0.0, 0.0], 50) == pytest.approx(1)


def test_compare_needs_equal_samples_and_finds_a_large_gap():
    rng = np.random.default_rng(1)
    counts = (noisy(7, 0.2) * 100).round().astype(int)
    seeds = np.arange(120)
    narrow = np.array([rng.choice(7, p=noisy(7, 0.2)[0] / noisy(7, 0.2)[0].sum()) for _ in seeds])
    wide = np.array([rng.choice(7, p=noisy(7, 0.2)[i % 6] / noisy(7, 0.2)[i % 6].sum()) for i in seeds])
    out = m.compare_arms({"base": (narrow, seeds), "new": (wide, seeds)}, counts, draws=200)
    assert out["new"]["effective_concepts"]["difference"]["low"] > 1
    with pytest.raises(ValueError, match="equal image counts"):
        m.compare_arms({"base": (narrow, seeds), "new": (wide[:-1], seeds[:-1])}, counts, draws=10)


def test_rule_names_only_clear_matches():
    rule = d.Rule(temperature=1.0, min_probability=0.8, min_logit=0.0)
    logits = np.array([[5.0, 0, 0], [5.0, 4.9, 0], [-3.0, -9, -9]])
    assert d.named(logits, rule).tolist() == [0, -1, -1]
    assert d.leave_one_out(logits[:1], np.array([0]), rule).tolist() == [-1]


def test_concept_logits_take_best_name_of_mean_templates():
    h = {"concepts": [{"prompt_name": "x", "aliases": ["y"]}, {"prompt_name": "z"}]}
    texts, owner = d.concept_texts(h)
    assert len(texts) == 9
    values = np.array([[1, 1, 1, 2, 2, 5, 0, 0, 3.0]])
    assert d.concept_logits(values, owner).tolist() == [[3.0, 1.0]]


def test_uncalibrated_verdict_counts_as_other():
    c = d.confusion(np.array([0, 2, -1]), np.array([0, 0, 1]), calibrated=[0, 1])
    assert c.tolist() == [[1, 0, 1], [0, 0, 1], [0, 0, 0]]


def test_siglip_module_matches_flax_layout():
    torch = pytest.importorskip("torch")
    from semantic_expansion.judge import siglip2

    model = siglip2.Siglip2(dim=32, mlp=64, heads=4, depth=1, vocab=50)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.02)
    image = model.encode_image(torch.zeros(2, 3, siglip2.IMAGE_SIZE, siglip2.IMAGE_SIZE))
    text = model.encode_tokens(torch.ones(3, siglip2.TEXT_LEN, dtype=torch.long))
    assert model.logits(image, text).shape == (2, 3)
    assert torch.allclose(image.norm(dim=-1), torch.ones(2))


def test_two_close_concepts_give_an_ambiguous_verdict():
    hierarchy = load_hierarchies("concepts")["tropical-plants"]
    ids = [c["concept_id"].split(".")[1] for c in hierarchy["concepts"]]
    logits = np.full((2, len(ids)), -20.0)
    logits[0, [ids.index("banana"), ids.index("bird-of-paradise")]] = 2.0, 1.9
    logits[1, ids.index("banana")] = 2.0
    first, second = d.identity_verdicts(hierarchy, logits, d.Rule(1.0, 0.9, 0.0))
    entity = first["entities"][0]
    assert entity["resolution"] == "ambiguous" and entity["concept_id"] is None
    assert entity["candidates"] == ["tropical-plants.banana", "tropical-plants.bird-of-paradise"]
    assert entity["group_id"] == "ginger-relative"
    assert second["entities"][0]["resolution"] == "concept" and "candidates" not in second["entities"][0]
    for identity in (first, second):
        records.validate("judgment", {
            "schema_version": "1.0", "image_id": "x", "judge_id": "j", "judge_version": "1", "hierarchy_id": "tropical-plants",
            "blinded": True, "abstained": False, "identity": identity, "fidelity": None, "context": None, "hybrid": None, "quality": None})


def test_crops_add_concepts_that_the_whole_image_hides():
    hierarchy = load_hierarchies("concepts")["tropical-plants"]
    ids = [c["concept_id"].split(".")[1] for c in hierarchy["concepts"]]
    logits = np.full((5, len(ids)), -20.0)
    logits[1, ids.index("banana")] = logits[2, ids.index("banana")] = 2.0
    logits[3, ids.index("croton")] = 2.0
    entities = d.scene_identity(hierarchy, logits, d.Rule(1.0, 0.9, 0.0))["entities"]
    assert [(e["resolution"], e["prominence"]) for e in entities] == [("category_only", "primary"), ("concept", "secondary"), ("concept", "secondary")]
    assert {e["concept_id"] for e in entities[1:]} == {"tropical-plants.banana", "tropical-plants.croton"}


def test_arm_verdicts_keep_failed_samples_and_group_views_by_seed():
    judgments = [{"image_id": "a", "extra": {"views": ["x", None, "unknown"]}}]
    images = [{"image_id": "a", "status": "ok", "seed": 1}, {"image_id": "b", "status": "failed", "seed": 2}]
    assert m.arm_verdicts(judgments, images, ["x", "y", "other"]) == ([0, 2, 2, 2, 2, 2], [1, 1, 1, 2, 2, 2])
    with pytest.raises(ValueError):
        m.arm_verdicts(judgments, [{"image_id": "c", "status": "ok", "seed": 3}], ["x", "other"])


def test_coverage_without_named_images_is_marked_as_unsupported():
    counts = np.array([[9, 0, 1], [0, 9, 1], [0, 0, 10]])
    out = m.compare_arms({"blind": ([2] * 20, range(20)), "seen": ([0, 1] * 10, range(20))}, counts, draws=20)
    assert out["blind"]["support"] == {"units": 20, "named_units": 0, "sufficient": False}
    assert out["seen"]["support"]["sufficient"]
