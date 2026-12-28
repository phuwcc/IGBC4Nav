"""Offline tests of the CLARA-style and Ask-to-Act-style baselines (stub LLM)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from clarify_nav import baselines as bl
from clarify_nav.cases import load_cases
from clarify_nav.config import load_config
from clarify_nav.grounding import result_from_scores
from clarify_nav.llm import LLMResponse
from clarify_nav.semantic_map import load_map
from clarify_nav.user_sim import ScriptedUser


@pytest.fixture(scope="module")
def smap():
    return load_map(load_config().map_path)


class Stub:
    """Plans alternate between ``goals`` until the user has answered, then return ``final``."""

    params = SimpleNamespace(max_regen=0)

    def __init__(self, goals, feasible="yes", final="meeting_room_b"):
        self.goals, self.feasible, self.final, self.n = goals, feasible, final, 0

    def complete(self, system, messages, schema):
        props = schema["properties"]
        if "place_id" in props:
            self.n += 1
            done = "user answer:" in messages[-1]["content"]
            out = {"place_id": self.final if done else self.goals[self.n % len(self.goals)]}
        elif "answer" in props:
            out = {"answer": self.feasible}
        else:
            opts = ["reception", "elevator"]
            out = {"reason": "r", "question": "q?", "attribute": "landmark", "options": opts}
        return LLMResponse(json.dumps(out), 1.0)


def test_disagreement():
    assert bl.disagreement(["a"] * 5) == 0
    assert bl.disagreement(["a", "b"]) == 1
    assert bl.disagreement(["a", "a", "b"]) == pytest.approx(2 / 3)


def test_contexts_are_not_evaluation_cases(smap):
    used = {c.command.lower() for s in ("dev", "test") for c in load_cases(f"data/{s}.json")}
    assert not used & {c.lower() for c, _ in bl.CONTEXTS}
    assert all(g in smap.ids for _, g in bl.CONTEXTS)


def test_clara_paths(smap):
    r = bl.run_clara("x", smap, Stub(["library"]), ScriptedUser([]), 0.0)
    assert (r.status, r.goal_id, r.turns) == ("goal", "library", 0)
    two = ["meeting_room_a", "meeting_room_b"]
    r = bl.run_clara("x", smap, Stub(two), ScriptedUser(["elevator"]), 0.0)
    assert (r.status, r.goal_id, r.turns) == ("goal", "meeting_room_b", 1)
    r = bl.run_clara("x", smap, Stub(two, feasible="no"), ScriptedUser([]), 0.0)
    assert (r.status, r.goal_id) == ("no_match", None)


def _tied(smap, ids):
    s = np.array([1.0 if i in ids else 0.0 for i in smap.ids])
    return result_from_scores(s, smap, load_config().llm_grounding)


def test_ask_to_act_prune(smap):
    g = _tied(smap, ("meeting_room_a", "meeting_room_b"))
    assert bl.run_ask_to_act("x", g, smap, ScriptedUser([]), 0.0).turns == 0  # margin < 0 never
    r = bl.run_ask_to_act("x", g, smap, ScriptedUser(["elevator"]), 0.5)
    assert (r.goal_id, r.turns) == ("meeting_room_b", 1)
    r = bl.run_ask_to_act("x", g, smap, ScriptedUser([None]), 0.5)  # "I don't know": still acts
    assert (r.status, r.goal_id, r.n_unknown) == ("goal", "meeting_room_a", 1)
    one = _tied(smap, ("library",))
    assert bl.run_ask_to_act("x", one, smap, ScriptedUser([]), 0.9).turns == 0
