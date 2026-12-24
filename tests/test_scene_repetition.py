import numpy as np
import pytest

from semantic_expansion import scene_repetition as sr


def test_distance_uses_equal_positions():
    a = np.array([[[0.0, 0.0], [3.0, 4.0]]])
    d = sr.distances(np.concatenate([a, a[:, ::-1], a]))
    assert d[0, 2] == 0
    assert d[0, 1] == pytest.approx(5)  # the same content at swapped positions is not the same scene
    assert np.allclose(d, d.T)


def test_spread_is_the_mean_over_pairs():
    points = np.array([0.0, 1.0, 5.0, 9.0])
    d = np.abs(points[:, None] - points[None])
    mean, error = sr.spread(d, [0, 1, 2])
    assert mean == pytest.approx((1 + 5 + 4) / 3)
    leave_one_out = np.array([4.0, 5.0, 1.0])
    assert error == pytest.approx(np.sqrt(2 / 3 * ((leave_one_out - leave_one_out.mean()) ** 2).sum()))
    with pytest.raises(ValueError):
        sr.spread(d, [0, 1])


def test_reference_distance_skips_the_own_seed():
    d = np.array([[0.0, 1.0, 9.0], [1.0, 0.0, 5.0], [9.0, 5.0, 0.0]])
    assert sr.to_reference(d, [0], [1, 2], np.array([7, 7, 8])) == 9


def test_seed_effect_finds_shared_noise_only_when_it_exists():
    rng = np.random.default_rng(1)
    noise, other = rng.normal(size=(2, 8, 30))
    shift = 5 * np.ones(30)

    def matrix(second):
        x = np.concatenate([noise, second])
        return np.linalg.norm(x[:, None] - x[None], axis=-1)

    rows, reference = list(range(8, 16)), list(range(8))
    assert sr.seed_effect(matrix(noise + shift), rows, reference, draws=2000)["p"] < 0.01
    assert sr.seed_effect(matrix(other + shift), rows, reference, draws=2000)["p"] > 0.05


def test_co_occurrence_cannot_judge_a_constant_feature():
    assert sr.co_occurrence([True] * 4, [True, False, True, False])["p"] is None
    dependent = [True] * 5 + [False] * 5
    result = sr.co_occurrence(dependent, dependent)
    assert (result["both"], result["expected_both"]) == (5, 2.5)
    assert result["p"] == pytest.approx(2 / 252, abs=1e-3)


def test_an_identified_tall_plant_is_the_anchor():
    assert sr.has_anchor({"banana_like_plant": False, "clear": ["tropical-plants.banana"]})
    assert sr.has_anchor({"banana_like_plant": False, "clear": ["tropical-plants.travellers-palm"]})
    assert not sr.has_anchor({"banana_like_plant": False, "clear": ["tropical-plants.monstera"]})
