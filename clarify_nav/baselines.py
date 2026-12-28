"""Re-implementations, on this task, of the ideas of two published clarification methods.

CLARA-style (Park et al., RA-L 2024): sample the goal several times with different few-shot
contexts and a shuffled scene; the disagreement of the samples is the uncertainty. Certain -> act.
Uncertain -> feasibility check -> infeasible (no match) or a question written by the LLM -> plan again and act.
One question at most, as in the simulation experiments of the paper.
Differences from the paper: the only keyword of a plan is the destination, so the distance between
two samples is 0/1 (same place or not) instead of a word2vec distance; a question names an attribute
and offers map values, so the same simulated user can answer it.

Ask-to-Act-style (Ogbadu et al., RO-MAN 2026): ask at most one question, only if the margin
p(1st) - p(2nd) is below tau; then always act. The question separates the two leading candidates.
Mechanisms: "prune" (best candidate that agrees with the answer) and "rerun" (append the answer to
the command and ground again). Difference: the base model is the LLM grounder of condition E, not a
classifier trained on SCOUT++.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np

from .belief import entropy_bits, softmax
from .config import ATTRIBUTES
from .grounding import GroundingResult
from .llm import LLMClient, ask_validated
from .llm_direct import ASKABLE
from .llm_grounding import LLMGrounder
from .policy import AnswerFn, DialogueResult, Step
from .question import Question, answer_domain, make_question
from .semantic_map import SemanticMap

# --------------------------------------------------------------------------- CLARA-style
N_SAMPLES = 15  # H in the paper
N_CONTEXT = 4
#: Few-shot context set: clear commands only, none taken from the dev or test cases.
CONTEXTS: tuple[tuple[str, str], ...] = (
    ("guide me to Meeting Room A", "meeting_room_a"),
    ("I want to pray", "quiet_room"),
    ("go to room 203", "robotics_lab"),
    ("I want to talk to someone in accounting", "finance_office"),
    ("show me Restroom 2", "restroom_2"),
    ("take me to the electronics lab", "electronics_lab"),
    ("I need to send a letter", "mail_room"),
    ("take me to printer room 1", "printer_room_1"),
)
ROBOT = "I am an indoor guide robot. My only action is robot.go_to(place_id), for the places below."  # noqa: E501
QUESTION_NOTE = """The task is uncertain. First give the reason why it is uncertain. Then write \
ONE short question that asks the user for the missing information. Set attribute to what the \
question is about (type, area, landmark or name) and options to the possible values, copied exactly from the \
places that still fit (landmark values are in the field "near"). Give at least two options. Do not \
ask about the same attribute twice."""


def _obj(**props: dict) -> dict:
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


_STR = {"type": "string"}
PLAN_SCHEMA = _obj(place_id=_STR)
FEASIBLE_SCHEMA = _obj(answer={"type": "string", "enum": ["yes", "no"]})
QUESTION_SCHEMA = _obj(
    reason=_STR,
    question=_STR,
    attribute={"type": "string", "enum": list(ASKABLE)},
    options={"type": "array", "items": _STR},
)


def _scene(smap: SemanticMap, order) -> str:
    lines = []
    for i in order:
        p = smap.places[i]
        al = [*p.aliases, *smap.type_aliases.get(p.type, ())]
        d = {"id": p.id, "name": p.name, "aliases": al, "type": p.type}
        lines.append(json.dumps(d | {"area": p.area, "near": p.landmark}, ensure_ascii=False))
    return "scene:\n" + "\n".join(lines)


def _task(command: str, steps: list[Step], texts: list[str]) -> str:
    out = f"task: considering ambiguity of the goal, {command}"
    for s, t in zip(steps, texts, strict=True):
        out += f"\nrobot question: {t}\nuser answer: {s.answer or 'I do not know'}"
    return out


def plan_request(command, steps, texts, smap: SemanticMap, k: int) -> tuple[str, list[dict]]:
    """Request of the k-th sample: own few-shot subset, own order of the scene."""
    task = _task(command, steps, texts)
    seed = int.from_bytes(hashlib.sha256(f"{k}|{task}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    ctx = [CONTEXTS[i] for i in rng.permutation(len(CONTEXTS))[:N_CONTEXT]]
    shots = "\n\n".join(f"task: {c}\nrobot action: robot.go_to({g})" for c, g in ctx)
    system = f"{ROBOT}\n\n{_scene(smap, rng.permutation(len(smap.places)))}\n\n{shots}"
    return system, [{"role": "user", "content": f"{task}\nReturn the place_id of robot action."}]


def disagreement(goals: list[str]) -> float:
    """Mean pairwise 0/1 distance of the sampled goals (equation 1 with one keyword)."""
    n = len(goals)
    same = sum(c * (c - 1) for c in Counter(goals).values())
    return 1.0 - same / (n * (n - 1))


def sample_goals(command, steps, texts, smap, client: LLMClient, pool=None, n=N_SAMPLES):
    """Sampled goals and the summed latency of the calls."""
    reqs = [plan_request(command, steps, texts, smap, k) for k in range(n)]
    run = pool.map if pool else map
    res = list(run(lambda r: client.complete(r[0], r[1], PLAN_SCHEMA), reqs))
    goals = []
    for r in res:
        try:
            goals.append(str(json.loads(r.text)["place_id"]))
        except (ValueError, KeyError, TypeError):
            goals.append("(invalid)")
    return goals, sum(r.latency_ms for r in res)


def _check_feasible(text: str):
    try:
        a = json.loads(text)["answer"]
    except (ValueError, KeyError, TypeError):
        return None, ["not the required JSON"]
    return (a, []) if a in ("yes", "no") else (None, [f"unknown answer {a!r}"])


def _check_question(text: str, smap: SemanticMap):
    try:
        d = json.loads(text)
        q, attr, opts = str(d["question"]), d["attribute"], tuple(dict.fromkeys(d["options"]))
    except (ValueError, KeyError, TypeError):
        return None, ["not the required JSON"]
    errs = []
    if not q.strip():
        errs.append("question is empty")
    if attr not in ASKABLE:
        errs.append(f"unknown attribute {attr!r}")
    else:
        bad = [o for o in opts if o not in {p.attr(attr) for p in smap.places}]
        if bad:
            errs.append(f"options that are not values of {attr}: {bad}")
    if len(opts) < 2:
        errs.append("fewer than two options")
    return Question(attr, opts, q), errs


def run_clara(
    command: str,
    smap: SemanticMap,
    client: LLMClient,
    answer_fn: AnswerFn,
    threshold: float,
    pool=None,
) -> DialogueResult:
    """One CLARA-style dialogue."""
    steps: list[Step] = []
    texts: list[str] = []
    nan = float("nan")
    info: dict = {"source": "llm_direct", "calls": 0, "attempts": 0, "latency_ms": 0.0, "failed": 0}
    scene = ROBOT + "\n\n" + _scene(smap, range(len(smap.places)))

    def finish(status: str, goal: str | None) -> DialogueResult:
        unknown = sum(s.answer is None for s in steps)
        return DialogueResult(
            status, goal, len(steps), unknown, smap.ids, nan, nan, nan, steps, info
        )

    def ask(note: str, schema: dict, check):
        content = _task(command, steps, texts) + "\n" + note
        log = ask_validated(client, scene, [{"role": "user", "content": content}], schema, check)
        info["calls"] += 1
        info["attempts"] += log.attempts
        info["latency_ms"] += log.latency_ms
        return log.output

    def plan(n: int) -> list[str]:
        goals, ms = sample_goals(command, steps, texts, smap, client, pool, n)
        info["calls"] += n
        info["attempts"] += n
        info["latency_ms"] += ms
        return goals

    goals = plan(N_SAMPLES)
    sigma, top = disagreement(goals), Counter(goals).most_common(1)[0][0]
    info |= {"sigma": sigma, "top": top}
    if sigma <= threshold and top in smap.ids:
        return finish("goal", top)
    ok = ask(
        "robot thought: considering my action and the places, can I do this task, possibly after "
        "the user gives more information? Answer yes or no.",
        FEASIBLE_SCHEMA,
        _check_feasible,
    )
    if ok == "no":
        return finish("no_match", None)
    q = ask(QUESTION_NOTE, QUESTION_SCHEMA, lambda t: _check_question(t, smap))
    if q is None:
        info["failed"] = 1
        return finish("unresolved", None)
    ans = answer_fn(q)
    ans = ans if ans in q.options else None
    steps.append(Step(q.attr, q.options, nan, ans, nan, nan, nan))
    texts.append(q.text)
    goal = plan(1)[0]
    return finish("goal", goal) if goal in smap.ids else finish("unresolved", None)


# --------------------------------------------------------------------------- Ask-to-Act-style
def margin(p: np.ndarray) -> float:
    """Probability of the best minus the second-best candidate (1 with a single candidate)."""
    s = np.sort(p)[::-1]
    return float(s[0] - s[1]) if len(s) > 1 else 1.0


def run_ask_to_act(
    command: str,
    g: GroundingResult,
    smap: SemanticMap,
    answer_fn: AnswerFn,
    tau: float,
    rerun: LLMGrounder | None = None,
) -> DialogueResult:
    """One Ask-to-Act-style dialogue; ``rerun`` = grounder for append-and-rerun, None = pruning."""
    info = dict(g.info)
    if g.status != "ok" or not g.candidate_idx:
        return DialogueResult("no_match", None, 0, 0, (), 0.0, 0.0, 0.0, info=info)
    places = [smap.places[i] for i in g.candidate_idx]
    p = softmax(g.candidate_scores, g.T)
    order = np.argsort(-p, kind="stable")
    goal, h0, pm = places[order[0]].id, entropy_bits(p), float(p.max())
    steps: list[Step] = []
    if len(places) > 1 and margin(p) < tau:
        a, b = places[order[0]], places[order[1]]
        attr = next((x for x in ATTRIBUTES if a.attr(x) != b.attr(x)), None)
        if attr is not None:
            q = make_question(attr, answer_domain(attr, places), smap)
            ans = answer_fn(q)
            steps.append(Step(attr, q.options, float("nan"), ans, pm, pm, h0))
            if ans is not None and rerun is None:
                goal = next(places[i].id for i in order if places[i].attr(attr) == ans)
            elif ans is not None:
                r = rerun.ground(f"{command}\nClarification: {attr} = {ans}")
                info["attempts"] = info.get("attempts", 0) + r.info.get("attempts", 0)
                info["latency_ms"] = info.get("latency_ms", 0.0) + r.info.get("latency_ms", 0.0)
                goal = r.candidate_ids[0] if r.candidate_ids else goal
    unknown = sum(s.answer is None for s in steps)
    return DialogueResult(
        "goal", goal, len(steps), unknown, g.candidate_ids, h0, pm, pm, steps, info
    )
