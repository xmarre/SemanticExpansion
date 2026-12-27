import numpy as np
import pytest

from semantic_expansion import selector_forms as forms


@pytest.fixture(scope="module")
def world():
    return forms.World(0, 256 + 8, kinds=1024)


def test_gradients_match_differences():
    g = np.random.default_rng(0)
    net = forms.Net([5, 7, 7, 3], g)
    net.w = [p.astype("f8") for p in net.w]
    x, goal = g.standard_normal((4, 5)), g.standard_normal((4, 3))
    keep: list = []
    grads, into = net.back(keep, net(x, keep) - goal)
    loss = lambda: ((net(x) - goal) ** 2).sum() / 2
    for value, grad in [*zip(net.w, grads), (x, into)]:
        at = tuple(0 for _ in value.shape)
        before = value[at]
        value[at] = before + 1e-5
        up = loss()
        value[at] = before - 1e-5
        down = loss()
        value[at] = before
        assert grad[at] == pytest.approx((up - down) / 2e-5, rel=1e-4, abs=1e-8)


def test_perfect_answers_pass_and_blends_fail(world):
    new = np.arange(256, 264)
    own = world.members[new]
    exact = world.states[own]
    blends = (exact + np.roll(exact, 1, 1)) / 2
    assert forms.score(exact, world.states, world, new)["valid"] == 1
    assert forms.score(blends, world.states, world, new)["valid"] == 0


def test_kinds_that_never_train_are_counted_apart(world):
    new = np.arange(256, 264)
    seen = forms.score(world.states[world.members[new]], world.states, world, new)
    assert seen["never trained"] == pytest.approx((~world.trains[world.members[new]]).mean(), abs=1e-3)


def test_code_with_more_levels_is_nearer(world):
    g = np.random.default_rng(1)
    code = forms.Levels(world.codes, 3, 16, g)
    left = [((world.codes - code.read(code.write(world.codes), n)) ** 2).sum(1).mean() for n in (1, 2, 3)]
    assert left[0] > left[1] > left[2]


@pytest.mark.parametrize("form", forms.FORMS)
def test_every_form_answers_by_seed(world, form):
    answer = forms.train(form, world, None, 256, 3, 0, width=16, batch=8, coarse=8)
    x, _ = world.contexts(np.arange(4), np.random.default_rng(2))
    one, two = (answer(world.standard(x), np.random.default_rng(3)) for _ in range(2))
    assert all(np.isfinite(v).all() and np.array_equal(v, two[k]) for k, v in one.items())
