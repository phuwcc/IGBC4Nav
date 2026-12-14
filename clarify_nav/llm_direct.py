"""Condition F: the LLM runs the dialogue itself (a simple setup after the idea of CLARA).

In each turn the LLM labels the command (clear / ambiguous / no_match), names the goal if clear and
writes its own clarifying question if ambiguous. There is no explicit belief and no information
gain. This does NOT reproduce CLARA (no uncertainty estimate from sampled plans).

A question must name the attribute it asks about and offer values of that attribute, so the same
simulated user as in the other conditions can answer it. The wording is free.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from .llm import LLMClient, ask_validated
from .llm_grounding import LABELS, places_block
from .policy import DialogueResult, Step
from .question import Question
from .semantic_map import SemanticMap

ASKABLE = ("type", "area", "landmark", "name")

SYSTEM = """You are an indoor guide robot. Decide where the user wants to go.

label: "clear" if you know the one place the user means: give its id in goal_id.
"ambiguous" if several places still fit: ask ONE short clarifying question. Set attribute to what \
the question is about (type, area, landmark or name) and options to the possible values, copied \
exactly from the places that still fit (landmark values are in the field "near"). Give at least \
two options. Users often do not know the official name of a room.
"no_match" if no place fits the command.
Use empty strings and an empty list for fields that do not apply. The user may answer "I don't \
know"; do not ask about the same attribute twice. Answers can be mistaken.
"""
LAST = " You cannot ask any more questions."


def schema() -> dict:
    """Required output structure of one turn."""
    return {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": list(LABELS)},
            "goal_id": {"type": "string"},
            "question": {"type": "string"},
            "attribute": {"type": "string", "enum": ["", *ASKABLE]},
            "options": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["label", "goal_id", "question", "attribute", "options"],
        "additionalProperties": False,
    }


def check_turn(text: str, smap: SemanticMap, can_ask: bool) -> tuple[dict | None, list[str]]:
    """Validate one turn; returns ``(output, errors)``."""
    try:
        d = json.loads(text)
        label = d["label"]
        goal, question = d["goal_id"], d["question"]
        attr, options = d["attribute"], tuple(dict.fromkeys(d["options"]))
    except (ValueError, KeyError, TypeError) as e:
        return None, [f"not the required JSON ({type(e).__name__})"]
    errs = []
    if label not in LABELS:
        errs.append(f"unknown label {label!r}")
    if label == "clear" and goal not in smap.ids:
        errs.append(f"unknown goal_id {goal!r}")
    if label == "ambiguous" and can_ask:
        if not str(question).strip():
            errs.append("question is empty")
        if attr not in ASKABLE:
            errs.append(f"unknown attribute {attr!r}")
        else:
            known = {p.attr(attr) for p in smap.places}
            bad = [o for o in options if o not in known]
            if bad:
                errs.append(f"options that are not values of {attr}: {bad}")
        if len(options) < 2:
            errs.append("fewer than two options")
    return {**d, "options": options}, errs


def run_direct_dialogue(
    command: str,
    smap: SemanticMap,
    client: LLMClient,
    answer_fn: Callable[[Question], str | None],
    max_turns: int,
) -> DialogueResult:
    """Run one LLM-led dialogue. Invalid output after all regenerations ends it unresolved."""
    system = SYSTEM + "\n" + places_block(smap)
    msgs = [{"role": "user", "content": f"Command: {command}"}]
    steps: list[Step] = []
    nan = float("nan")
    info = {"source": "llm_direct", "calls": 0, "attempts": 0, "latency_ms": 0.0, "failed": 0}
    info["errors"] = []

    def finish(status: str, goal: str | None) -> DialogueResult:
        unknown = sum(s.answer is None for s in steps)
        return DialogueResult(
            status, goal, len(steps), unknown, smap.ids, nan, nan, nan, steps, info
        )

    while True:
        can_ask = len(steps) < max_turns
        log = ask_validated(
            client, system, msgs, schema(), lambda t, c=can_ask: check_turn(t, smap, c)
        )
        info["calls"] += 1
        info["attempts"] += log.attempts
        info["latency_ms"] += log.latency_ms
        info["errors"] += list(log.errors)
        out = log.output
        if out is None:
            info["failed"] = 1
            return finish("unresolved", None)
        if out["label"] == "clear":
            return finish("goal", out["goal_id"])
        if out["label"] == "no_match":
            return finish("no_match", None)
        if not can_ask:
            return finish("unresolved", None)
        q = Question(out["attribute"], out["options"], out["question"])
        ans = answer_fn(q)
        ans = ans if ans in q.options else None
        steps.append(Step(q.attr, q.options, nan, ans, nan, nan, nan))
        reply = f"Answer: {ans}" if ans is not None else "Answer: I don't know"
        msgs = [
            *msgs,
            {"role": "assistant", "content": json.dumps({**out, "options": list(q.options)})},
            {"role": "user", "content": reply + (LAST if len(steps) >= max_turns else "")},
        ]
