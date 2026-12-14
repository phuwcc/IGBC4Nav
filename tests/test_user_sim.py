import numpy as np
import pytest

from clarify_nav.question import Question
from clarify_nav.user_sim import ScriptedUser, SimulatedUser


def q(attr="landmark", opts=("elevator", "reception", "stairs")):
    return Question(attr, opts, "?")


def test_error_rate_within_tolerance(smap):
    target = smap.get("meeting_room_a")  # landmark = reception
    for eps, pu in ((0.0, 0.0), (0.1, 0.0), (0.2, 0.1)):
        u = SimulatedUser(target, eps, pu, np.random.default_rng(42))
        ans = [u(q()) for _ in range(10_000)]
        n_unknown = sum(a is None for a in ans)
        answered = [a for a in ans if a is not None]
        err = sum(a != "reception" for a in answered) / len(answered)
        assert err == pytest.approx(eps, abs=0.015)
        assert n_unknown / 10_000 == pytest.approx(pu, abs=0.015)


def test_wrong_answers_uniform(smap):
    u = SimulatedUser(smap.get("meeting_room_a"), 1.0, 0.0, np.random.default_rng(0))
    ans = [u(q()) for _ in range(10_000)]
    assert set(ans) == {"elevator", "stairs"}
    assert sum(a == "elevator" for a in ans) / 10_000 == pytest.approx(0.5, abs=0.02)


def test_unknown_cases(smap):
    rng = np.random.default_rng(0)
    assert SimulatedUser(None, 0, 0, rng)(q()) is None
    assert SimulatedUser(smap.get("meeting_room_a"), 0, 0, rng, ["landmark"])(q()) is None
    assert SimulatedUser(smap.get("library"), 0, 0, rng)(q()) is None  # value not offered


def test_room_name_known_only_if_stated(smap):
    rng = np.random.default_rng(0)
    nq = q("name", ("Meeting Room A", "Meeting Room B"))
    t = smap.get("meeting_room_a")
    assert SimulatedUser(t, 0, 0, rng)(nq) is None
    assert SimulatedUser(t, 0, 0, rng, knows_name=True)(nq) == "Meeting Room A"


def test_deterministic(smap):
    a = SimulatedUser(smap.get("meeting_room_a"), 0.3, 0.2, np.random.default_rng(7))
    b = SimulatedUser(smap.get("meeting_room_a"), 0.3, 0.2, np.random.default_rng(7))
    assert [a(q()) for _ in range(100)] == [b(q()) for _ in range(100)]


def test_scripted_user():
    u = ScriptedUser(["x"])
    assert u(q()) == "x"
    with pytest.raises(IndexError):
        u(q())
