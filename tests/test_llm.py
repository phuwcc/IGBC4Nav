import json

import pytest

from clarify_nav.config import LLMGroundingParams, LLMParams, load_llm_params
from clarify_nav.llm import CacheMiss, LLMClient, LLMError, LLMResponse
from clarify_nav.llm_direct import run_direct_dialogue
from clarify_nav.llm_grounding import LLMGrounder, check_scores, interpret_answer
from clarify_nav.question import INVALID, make_question
from clarify_nav.user_sim import ScriptedUser


class FakeBackend:
    """Returns scripted texts in order; an exception instance is raised instead."""

    def __init__(self, *texts):
        self.texts, self.requests = list(texts), []

    def complete(self, system, messages, schema):
        self.requests.append((system, messages))
        t = self.texts.pop(0)
        if isinstance(t, Exception):
            raise t
        return LLMResponse(t if isinstance(t, str) else json.dumps(t), 5.0)


def client(tmp_path, *texts, **kw):
    return LLMClient(LLMParams(model="fake"), FakeBackend(*texts), tmp_path / "c.jsonl", **kw)


def scores(smap, label="ambiguous", **nonzero):
    return {"label": label, "scores": [{"id": i, "score": nonzero.get(i, 0)} for i in smap.ids]}


def make(smap, grounder, c, **kw):
    return LLMGrounder(smap, c, LLMGroundingParams(), grounder, **kw)


def test_valid_output_becomes_scores(smap, grounder, tmp_path):
    c = client(tmp_path, scores(smap, restroom_1=9, restroom_2=9, library=1))
    r = make(smap, grounder, c).ground("toilet")
    assert set(r.candidate_ids) == {"restroom_1", "restroom_2"}
    assert r.candidate_scores.tolist() == [0.9, 0.9]
    assert r.info["source"] == "llm" and r.info["attempts"] == 1


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d["scores"].pop(), "missing ids"),
        (lambda d: d["scores"][0].update(id="atlantis"), "unknown id"),
        (lambda d: d["scores"][0].update(score=11), "not an integer from 0"),
        (lambda d: d["scores"][0].update(score=True), "not an integer from 0"),
        (lambda d: d["scores"].append(d["scores"][0]), "duplicate id"),
        (lambda d: d.update(label="maybe"), "unknown label"),
        (lambda d: d.pop("scores"), "not the required JSON"),
    ],
)
def test_validator_rejects(smap, change, message):
    d = scores(smap)
    change(d)
    assert any(message in e for e in check_scores(json.dumps(d), smap.ids, complete=True)[1])


def test_regeneration_shows_the_errors(smap, grounder, tmp_path):
    c = client(tmp_path, "not json", scores(smap, library=10))
    r = make(smap, grounder, c).ground("library")
    assert r.info["attempts"] == 2 and r.candidate_ids == ("library",)
    first, second = (m for _, m in c._backend.requests)
    assert len(first) == 1 and len(second) == 3 and "invalid" in second[-1]["content"]


def test_fallback_after_max_regenerations_and_on_error(smap, grounder, tmp_path):
    for k, texts in enumerate((["x", "y", "z"], [LLMError("server down")])):
        c = client(tmp_path / str(k), *texts)
        r = make(smap, grounder, c).ground("take me to the library")
        assert r.info["source"] == "tfidf_fallback"
        assert r.candidate_ids == grounder.ground("take me to the library").candidate_ids
        assert r.T == grounder.params.T


def test_without_check_bad_output_is_used_as_is(smap, grounder, tmp_path):
    raw = {"label": "clear", "scores": [{"id": "library", "score": 10}, {"id": "x", "score": 10}]}
    r = make(smap, grounder, client(tmp_path, raw), check=False).ground("library")
    assert r.candidate_ids == ("library",) and r.info["errors"]
    r = make(smap, grounder, client(tmp_path / "2", "broken"), check=False).ground("library")
    assert r.status == "no_match"


def test_place_list_only_when_enabled(smap, grounder, tmp_path):
    c = client(tmp_path)
    assert "meeting_room_a" in make(smap, grounder, c).system
    assert "meeting_room_a" not in make(smap, grounder, c, with_places=False).system


def test_cache_replays_and_cache_only_refuses(smap, grounder, tmp_path):
    c = client(tmp_path, scores(smap, library=10))
    a = make(smap, grounder, c).ground("library")
    replay = client(tmp_path, cache_only=True)
    b = make(smap, grounder, replay).ground("library")
    assert a.scores.tolist() == b.scores.tolist() and replay.n_live == 0
    with pytest.raises(CacheMiss):
        make(smap, grounder, replay).ground("something new")


def test_interpret_answer(smap, tmp_path):
    q = make_question("landmark", ("elevator", "reception"), smap)
    c = client(tmp_path, {"value": "elevator"}, {"value": "unknown"}, {"value": "roof"})
    assert interpret_answer("by the lift thing", q, smap, c) == "elevator"
    assert interpret_answer("no clue", q, smap, c) is None
    assert interpret_answer("on the roof", q, smap, c) == INVALID
    assert interpret_answer("reception", q, smap, c) == "reception"  # exact value: no call
    down = client(tmp_path / "d", LLMError("down"))
    assert interpret_answer("the lift", q, smap, down) == "elevator"  # dictionary fallback


def turn(label, goal="", question="", attribute="", options=()):
    d = {"label": label, "goal_id": goal, "question": question}
    return {**d, "attribute": attribute, "options": list(options)}


def test_direct_dialogue(smap, tmp_path):
    ask = turn("ambiguous", "", "Which wing?", "area", ["north", "east"])
    c = client(tmp_path, ask, turn("clear", "restroom_2"))
    user = ScriptedUser(["east"])
    r = run_direct_dialogue("toilet", smap, c, user, 2)
    assert (r.status, r.goal_id, r.turns) == ("goal", "restroom_2", 1)
    assert user.asked[0].text == "Which wing?"


def test_direct_turn_limit_and_failure(smap, tmp_path):
    ask = turn("ambiguous", "", "Which wing?", "area", ["north", "east"])
    c = client(tmp_path, ask, ask, ask)
    r = run_direct_dialogue("toilet", smap, c, ScriptedUser([None, None]), 2)
    assert r.status == "unresolved" and r.turns == 2
    bad = turn("clear", "atlantis")
    r = run_direct_dialogue("toilet", smap, client(tmp_path / "b", bad, "x", "y"), None, 2)
    assert r.status == "unresolved" and r.info["failed"] == 1


def test_openai_compat_sends_effort_and_retries_on_429(monkeypatch):
    import requests

    from clarify_nav import llm

    sent = []

    class Reply:
        def __init__(self, code):
            self.status_code = code

        def raise_for_status(self):
            if self.status_code != 200:
                raise requests.HTTPError(str(self.status_code))

        def json(self):
            return {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}

    def post(url, json, headers, timeout):
        sent.append((url, json, headers))
        return Reply(429 if len(sent) == 1 else 200)

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm.OpenAICompatBackend, "max_retries", 4)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    params = load_llm_params("config/llm_gemini.yaml")
    assert llm.make_backend(params).complete("s", [], {}).text == "{}"
    url, body, headers = sent[-1]
    assert len(sent) == 2
    assert url.endswith("/v1beta/openai/chat/completions")
    assert body["reasoning_effort"] == "low"
    assert "seed" not in body
    assert headers["Authorization"] == "Bearer k"
