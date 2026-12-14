from dataclasses import replace

import numpy as np

from clarify_nav.grounding import GroundingResult
from clarify_nav.policy import (
    COND_A,
    COND_C,
    COND_D,
    condition_b,
    condition_by_name,
    run_dialogue,
)
from clarify_nav.user_sim import ScriptedUser


def fake_grounding(smap, ids, scores):
    s = np.zeros(len(smap.places))
    idx = tuple(smap.index(i) for i in ids)
    for i, v in zip(idx, scores, strict=True):
        s[i] = v
    return GroundingResult("ok", s, idx, tuple(ids), {})


MR = ("meeting_room_a", "meeting_room_b", "meeting_room_d")


def test_a_never_asks(smap, params):
    g = fake_grounding(smap, MR, [1.0, 1.0, 1.0])
    user = ScriptedUser([])
    r = run_dialogue(g, COND_A, params, smap, user)
    assert r.status == "goal" and r.turns == 0 and user.asked == []
    assert r.goal_id == "meeting_room_a"  # deterministic tie-break: first candidate


class TruthfulUser:
    """Answers from a target place; the first ``n_wrong`` answers are wrong (first other option)."""

    def __init__(self, target, n_wrong=0):
        self.target, self.n_wrong, self.asked = target, n_wrong, []

    def __call__(self, q):
        self.asked.append(q)
        v = self.target.attr(q.attr)
        if len(self.asked) <= self.n_wrong:
            return next(o for o in q.options if o != v)
        return v


def test_c_asks_and_resolves(smap, params):
    g = fake_grounding(smap, MR, [1.0, 1.0, 1.0])
    for target in MR:
        r = run_dialogue(g, COND_C, params, smap, TruthfulUser(smap.get(target)))
        assert r.status == "goal" and r.goal_id == target
        assert 1 <= r.turns <= params.max_turns


def test_clear_command_no_question(smap, params):
    g = fake_grounding(smap, ("library", "director_office"), [1.3, 0.8])
    user = ScriptedUser([])
    r = run_dialogue(g, COND_C, params, smap, user)
    assert r.turns == 0 and r.goal_id == "library"


def test_unknown_leaves_belief_unchanged_and_consumes_turn(smap, params):
    g = fake_grounding(smap, MR, [1.0, 1.0, 1.0])
    r = run_dialogue(g, COND_C, params, smap, ScriptedUser([None, None]))
    assert r.turns == 2 and r.n_unknown == 2
    assert r.p_max_final == r.p_max_initial
    assert all(s.p_max_after == s.p_max_before for s in r.steps)
    assert len({s.attr for s in r.steps}) == 2  # never repeats an attribute
    assert r.status == "unresolved"


def test_d_diverges_from_c_on_wrong_answer(smap, params):
    # Target meeting_room_b differs from restroom_1 in every attribute. The first answer is
    # wrong, the second correct: C (soft update) does not commit to the wrong goal, D does.
    g = fake_grounding(smap, ("meeting_room_b", "restroom_1"), [1.0, 0.95])
    p = replace(params, tau=0.93)
    target = smap.get("meeting_room_b")
    c = run_dialogue(g, COND_C, p, smap, TruthfulUser(target, n_wrong=1))
    d = run_dialogue(g, COND_D, p, smap, TruthfulUser(target, n_wrong=1))
    assert d.goal_id == "restroom_1" and d.turns == 1
    assert c.status == "unresolved" and c.turns == 2


def test_b_follows_order_and_skips_non_splitting(smap, params):
    g = fake_grounding(smap, ("vision_lab", "robotics_lab"), [1.0, 1.0])
    b = condition_b(("type", "landmark", "area"))
    user = ScriptedUser(["east"])
    r = run_dialogue(g, b, params, smap, user)
    assert user.asked[0].attr == "area"  # type and landmark do not split these two labs
    assert r.goal_id == "robotics_lab"


def test_b_and_c_share_stopping_rule(smap, params):
    g = fake_grounding(smap, ("library", "director_office"), [1.3, 0.8])
    for cond in (condition_b(("type", "area", "landmark")), COND_C, COND_D):
        assert run_dialogue(g, cond, params, smap, ScriptedUser([])).turns == 0


def test_no_match(smap, params):
    g = GroundingResult("no_match", np.zeros(len(smap.places)), (), (), {})
    assert run_dialogue(g, COND_C, params, smap, ScriptedUser([])).status == "no_match"


def test_condition_names():
    assert condition_by_name("B:area-type-landmark").order == ("area", "type", "landmark")
    assert condition_by_name("C") is COND_C
    assert condition_by_name("E").source == "llm"


def test_below_tau_is_unresolved(smap, params):
    """Proposal 4.3: out of questions and still below the threshold -> unresolved, no goal."""
    g = fake_grounding(smap, ("vision_lab", "robotics_lab"), [1.0, 0.9])
    r = run_dialogue(g, COND_C, params, smap, ScriptedUser([None]))
    assert 0.5 < r.p_max_final < params.tau
    assert r.status == "unresolved" and r.goal_id is None
