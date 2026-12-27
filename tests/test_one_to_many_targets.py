import numpy as np

from semantic_expansion import one_to_many_targets as t


def test_schedule_matches_turbo():
    assert np.allclose(t.sigmas(8, 1.15)[:3], [1.0, 0.95672, 0.90453], atol=1e-5)


def test_random_teacher_on_own_states_reaches_no_concept():
    assert t.run([0.2] * 5, 5.0)["random"]["at_a_concept"] == 0


def test_teacher_states_keep_all_concepts_without_a_code():
    out = t.run([0.2] * 5, 5.0)["teacher"]
    assert out["at_a_concept"] > 0.99
    assert min(out["share_per_concept"]) > 0.15


def test_teacher_states_reproduce_a_skewed_prior():
    share = t.run([0.8] + [0.05] * 4, 5.0)["teacher"]["share_per_concept"]
    assert share[0] > 0.7 and max(share[1:]) < 0.1


def test_equal_noise_gives_equal_output():
    concepts, noise = np.eye(3) * 5, np.random.default_rng(0).normal(size=(4, 3))
    args = (concepts, noise, None, t.sigmas(8, 1.15), np.full(3, 1 / 3))
    assert np.array_equal(t.sample("teacher", *args), t.sample("teacher", *args))
