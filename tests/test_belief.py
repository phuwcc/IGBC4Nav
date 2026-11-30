import numpy as np
import pytest

from clarify_nav.belief import bayes_update, entropy_bits, hard_filter, softmax


def test_softmax_sums_to_one_and_temperature():
    s = np.array([1.0, 0.5, 0.2])
    p = softmax(s, 0.1)
    assert p.sum() == pytest.approx(1.0)
    assert softmax(s, 0.01).max() > p.max() > softmax(s, 1.0).max()


def test_entropy():
    assert entropy_bits(np.array([1.0, 0.0])) == 0.0
    assert entropy_bits(np.ones(4) / 4) == pytest.approx(2.0)


def test_bayes_update_sums_to_one():
    rng = np.random.default_rng(0)
    for _ in range(100):
        p = rng.dirichlet(np.ones(5))
        post = bayes_update(p, rng.random(5) + 1e-3)
        assert post.sum() == pytest.approx(1.0)
        assert (post >= 0).all()


def test_bayes_zero_evidence_raises():
    with pytest.raises(ValueError):
        bayes_update(np.array([1.0, 0.0]), np.array([0.0, 1.0]))


def test_hard_filter():
    p = np.array([0.5, 0.3, 0.2])
    assert hard_filter(p, np.array([False, True, True])) == pytest.approx([0, 0.6, 0.4])
    assert hard_filter(p, np.zeros(3, bool)) == pytest.approx(p)
