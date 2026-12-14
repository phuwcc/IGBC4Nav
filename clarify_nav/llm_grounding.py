"""LLM language understanding: command -> relevance scores, free-text answer -> option.

The LLM only fills a fixed JSON schema. Code checks the output (known ids, complete, scores in
range); invalid output is regenerated with the errors shown, then replaced by the TF-IDF result.
Choosing questions, updating the belief and acting stay in ``policy.py``.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from .config import LLMGroundingParams
from .grounding import Grounder, GroundingResult, result_from_scores
from .llm import LLMClient, LLMError, ask_validated
from .question import INVALID, Question, parse_answer
from .semantic_map import SemanticMap

SCORE_MAX = 10
LABELS = ("clear", "ambiguous", "no_match")

GROUND_SYSTEM = """You interpret navigation commands for an indoor robot. You do not choose the \
destination and you do not talk to the user; you only score places.

For the command, give every place an integer relevance score from 0 to 10:
10 = fully consistent with everything the command says; 0 = unrelated.
Score by what the user could mean, including indirect requests (a need that a place serves), \
synonyms, abbreviations and typos. Places that fit the command equally well must get equal scores. \
If the command names an attribute (wing, nearby landmark, name), places that contradict it score \
clearly lower. If no place can serve the request, score every place 0 to 2.

label: "clear" if exactly one place fits best, "ambiguous" if several places fit about equally, \
"no_match" if no place fits.
"""

NOLIST_NOTE = """You are not given the list of places. Return the ids of the places in the \
building that fit the command, as snake_case ids (for example "main_lobby"), with their scores.
"""

ANSWER_SYSTEM = """A robot asked the user a clarifying question with a fixed set of options. Map \
the user's free-text answer to exactly one option value, or to "unknown" if the user does not \
know, does not answer the question, or the answer fits several options.
"""


def places_block(smap: SemanticMap) -> str:
    """The places as JSON lines (id, name, aliases, type, area, landmark; no poses)."""
    lines = []
    for p in smap.places:
        al = [*p.aliases, *smap.type_aliases.get(p.type, ())]
        d = {"id": p.id, "name": p.name, "aliases": al, "type": p.type}
        d |= {"area": p.area, "near": p.landmark}
        lines.append(json.dumps(d, ensure_ascii=False))
    return "Places:\n" + "\n".join(lines)


def ground_schema() -> dict:
    """Required output structure. Ids are free strings: checking them is the validator's job."""
    item = {
        "type": "object",
        "properties": {"id": {"type": "string"}, "score": {"type": "integer"}},
        "required": ["id", "score"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": list(LABELS)},
            "scores": {"type": "array", "items": item},
        },
        "required": ["label", "scores"],
        "additionalProperties": False,
    }


def check_scores(text: str, ids: tuple[str, ...], complete: bool) -> tuple[dict | None, list[str]]:
    """Validate a grounding output; returns ``(output, errors)``."""
    try:
        d = json.loads(text)
        label, items = d["label"], d["scores"]
        pairs = [(it["id"], it["score"]) for it in items]
    except (ValueError, KeyError, TypeError) as e:
        return None, [f"not the required JSON ({type(e).__name__})"]
    errs = []
    if label not in LABELS:
        errs.append(f"unknown label {label!r}")
    seen: dict[str, int] = {}
    for pid, s in pairs:
        if pid not in ids:
            errs.append(f"unknown id {pid!r}")
        elif pid in seen:
            errs.append(f"duplicate id {pid!r}")
        elif isinstance(s, bool) or not isinstance(s, int) or not 0 <= s <= SCORE_MAX:
            errs.append(f"score of {pid!r} is not an integer from 0 to {SCORE_MAX}")
        else:
            seen[pid] = s
    missing = [i for i in ids if i not in {p for p, _ in pairs}]
    if complete and missing:
        errs.append("missing ids: " + ", ".join(missing))
    if not complete and not pairs and label != "no_match":
        errs.append("no places returned")
    return {"label": label, "scores": seen}, errs


def lenient_scores(text: str, ids: tuple[str, ...]) -> dict | None:
    """What a system WITHOUT the output check would use: whatever parses, as it is."""
    try:
        d = json.loads(text)
        s = {it["id"]: float(it["score"]) for it in d["scores"]}
    except (ValueError, KeyError, TypeError):
        return None
    return {"label": d.get("label"), "scores": {k: v for k, v in s.items() if k in ids}}


class LLMGrounder:
    """Scores places with an LLM; same output type as :class:`Grounder`.

    Args:
        fallback: TF-IDF grounder used when the LLM fails (with its own T and threshold).
        check: validate and regenerate (False = ablation "no output check").
        with_places: put the place list in the prompt (False = ablation "no place list").
    """

    def __init__(
        self,
        smap: SemanticMap,
        client: LLMClient,
        params: LLMGroundingParams,
        fallback: Grounder,
        check: bool = True,
        with_places: bool = True,
    ) -> None:
        self.smap, self.client, self.params, self.fallback = smap, client, params, fallback
        self.check, self.with_places = check, with_places
        self.system = GROUND_SYSTEM + "\n" + (places_block(smap) if with_places else NOLIST_NOTE)

    def ground(self, command: str) -> GroundingResult:
        """Score every place for ``command``."""
        msgs = [{"role": "user", "content": f"Command: {command}"}]
        ids = self.smap.ids
        if self.check:
            log = ask_validated(
                self.client,
                self.system,
                msgs,
                ground_schema(),
                lambda t: check_scores(t, ids, complete=self.with_places),
            )
            out = log.output
            info: dict[str, Any] = {
                "attempts": log.attempts,
                "errors": list(log.errors),
                "latency_ms": log.latency_ms,
            }
        else:
            r = self.client.complete(self.system, msgs, ground_schema())
            out = lenient_scores(r.text, ids)
            errs = check_scores(r.text, ids, complete=self.with_places)[1]
            info = {"attempts": 1, "errors": errs, "latency_ms": r.latency_ms}
            if out is None:  # unusable output and nothing to catch it
                out = {"label": None, "scores": {}}
        if out is None:
            g = self.fallback.ground(command)
            info |= {"source": "tfidf_fallback", "label": None}
            return GroundingResult(
                g.status, g.scores, g.candidate_idx, g.candidate_ids, g.mentions, g.T, info
            )
        scores = np.array([out["scores"].get(i, 0) for i in ids], dtype=float) / SCORE_MAX
        info |= {"source": "llm", "label": out["label"]}
        return result_from_scores(scores, self.smap, self.params, info=info)


def interpret_answer(text: str, q: Question, smap: SemanticMap, client: LLMClient) -> str | None:
    """Free-text answer -> option value, ``None`` ("I don't know") or ``INVALID`` (ask again).

    Exact option values skip the LLM. If the LLM fails, the alias dictionary decides.
    """
    if text.strip() in q.options:
        return text.strip()
    opts = "\n".join(f"- {o}: {smap.label(q.attr, o)}" for o in q.options)
    msg = f"Question: {q.text}\nOptions:\n{opts}\nUser's answer: {text}"
    schema = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    try:
        r = client.complete(ANSWER_SYSTEM, [{"role": "user", "content": msg}], schema)
    except LLMError:
        return parse_answer(text, q, smap)
    try:
        v = json.loads(r.text)["value"]
    except (ValueError, KeyError, TypeError):
        return INVALID
    if v == "unknown":
        return None
    return v if v in q.options else INVALID
