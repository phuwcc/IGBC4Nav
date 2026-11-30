import itertools

import numpy as np
import pytest

from clarify_nav.belief import bayes_update, hard_filter
from clarify_nav.question import (
    answer_domain,
    expected_information_gain,
    likelihood_matrix,
    make_question,
    splits,
)


def brute_force_ig(p, L):
    """Mutual information I(target; answer) from the joint p(i, a) = p_i L[a, i]."""
    total = 0.0
    pa = L @ p
    for a, i in itertools.product(range(L.shape[0]), range(len(p))):
        j = p[i] * L[a, i]
        if j > 0:
            total += j * np.log2(j / (p[i] * pa[a]))
    return total


def test_ig_matches_brute_force(smap):
    rng = np.random.default_rng(1)
    places = [
        smap.get(i) for i in ("meeting_room_a", "meeting_room_b", "meeting_room_c", "robotics_lab")
    ]
    for _ in range(50):
        p = rng.dirichlet(np.ones(4))
        for attr in ("floor", "area", "landmark", "type"):
            opts = answer_domain(attr, places)
            for eps in (0.01, 0.1, 0.3):
                L = likelihood_matrix(attr, places, opts, eps)
                assert expected_information_gain(p, L) == pytest.approx(
                    brute_force_ig(p, L), abs=1e-9
                )


def test_proposal_worked_example(smap):
    """Proposal 4.4: p=(.45,.40,.15); area IG ~0.61 bit, landmark IG ~0.99 bit (eps -> 0)."""
    from clarify_nav.semantic_map import Place, Pose2D

    pose = Pose2D(0, 0, 0)
    a = Place("a", "A", (), "meeting_room", "1", "z1", "reception", pose)
    b = Place("b", "B", (), "meeting_room", "1", "z1", "elevator", pose)
    c = Place("c", "C", (), "meeting_room", "1", "z2", "elevator", pose)
    p = np.array([0.45, 0.40, 0.15])
    pl = [a, b, c]
    ig_area = expected_information_gain(p, likelihood_matrix("area", pl, ("z1", "z2"), 1e-9))
    ig_lm = expected_information_gain(
        p, likelihood_matrix("landmark", pl, ("elevator", "reception"), 1e-9)
    )
    assert ig_area == pytest.approx(0.61, abs=0.01)
    assert ig_lm == pytest.approx(0.99, abs=0.01)


def test_ig_zero_for_point_mass(smap):
    places = [smap.get("meeting_room_a"), smap.get("meeting_room_c")]
    L = likelihood_matrix("floor", places, ("1", "2"), 0.1)
    assert expected_information_gain(np.array([1.0, 0.0]), L) == pytest.approx(0.0, abs=1e-12)


def test_likelihood_columns_sum_to_one(smap):
    places = [smap.get(i) for i in ("meeting_room_a", "meeting_room_b", "meeting_room_c")]
    for attr in ("floor", "area", "landmark"):
        L = likelihood_matrix(attr, places, answer_domain(attr, places), 0.2)
        assert L.sum(axis=0) == pytest.approx(np.ones(3))


def test_eps_to_zero_approaches_hard_filter(smap):
    places = [smap.get(i) for i in ("meeting_room_a", "meeting_room_b", "meeting_room_c")]
    p = np.array([0.5, 0.3, 0.2])
    opts = answer_domain("landmark", places)
    a = opts.index("elevator")
    hard = hard_filter(p, np.array([pl.landmark == "elevator" for pl in places]))
    prev = None
    for eps in (1e-1, 1e-3, 1e-6, 1e-9):
        soft = bayes_update(p, likelihood_matrix("landmark", places, opts, eps)[a])
        err = np.abs(soft - hard).max()
        if prev is not None:
            assert err < prev
        prev = err
    assert prev < 1e-6


def test_splits_and_question_text(smap):
    places = [smap.get("vision_lab"), smap.get("robotics_lab")]
    p = np.array([0.5, 0.5])
    assert not splits("floor", places, p, 0.05)
    assert splits("landmark", places, p, 0.05)
    assert not splits("landmark", places, np.array([0.99, 0.01]), 0.05)
    q = make_question("landmark", ("elevator", "stairs"), smap)
    assert q.text == "What is it near: the elevator or the stairs?"
    assert "hay" in make_question("floor", ("1", "2"), smap, "vi").text


def test_parse_answer(smap):
    from clarify_nav.question import INVALID, parse_answer

    q = make_question("landmark", ("elevator", "reception"), smap)
    assert parse_answer("the lift", q, smap) == "elevator"
    assert parse_answer("near the reception I think", q, smap) == "reception"
    assert parse_answer("I don't know", q, smap) is None
    assert parse_answer("Tôi không biết", q, smap) is None
    assert parse_answer("thang máy", q, smap) == "elevator"
    assert parse_answer("banana", q, smap) == INVALID
    assert parse_answer("elevator or reception", q, smap) == INVALID
    qf = make_question("floor", ("1", "2"), smap)
    assert parse_answer("upstairs", qf, smap) == "2"
    assert parse_answer("2", qf, smap) == "2"
    qt = make_question("type", ("lab", "meeting_room"), smap)
    assert parse_answer("a conference room", qt, smap) == "meeting_room"
