"""The dialogue loop shared by conditions A, B, C, D and E (F is in ``llm_direct.py``).

Decision rule (all conditions except A):
    p_max >= tau                                            -> send goal (argmax)
    elif turns < max_turns and some question has IG > delta -> ask it
    else                                                    -> "unresolved"

Conditions differ in where the scores come from, in question selection and in the belief update:
    A  Always Act: never asks; goal = argmax of the initial belief (TF-IDF).
    B  Fixed Question: first attribute of a fixed order that splits the candidates with IG > delta.
    C  Information Gain: attribute with maximal IG (> delta); Bayesian update with noise eps.
    D  Ablation: IG selection as C, but a hard filter instead of the Bayesian update.
    E  As C, with scores from the LLM instead of TF-IDF (main condition).
    E-nocheck, E-nolist  E without the output check / without the place list in the prompt.
    F, F-names  The LLM runs the dialogue; F-names assumes users know official room names.

The policy only sees the command (through its grounding) and the answers returned by
``answer_fn``; it never sees the target or the simulator's noise parameters.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .belief import bayes_update, entropy_bits, hard_filter, softmax
from .config import ATTRIBUTES, PolicyParams
from .grounding import GroundingResult
from .question import (
    Question,
    answer_domain,
    expected_information_gain,
    likelihood_matrix,
    make_question,
    splits,
)
from .semantic_map import Place, SemanticMap

AnswerFn = Callable[[Question], "str | None"]


@dataclass(frozen=True)
class Condition:
    """Experimental condition. ``source`` names the grounder that supplies the scores."""

    name: str
    selector: Literal["none", "fixed", "ig", "llm"]
    update: Literal["bayes", "hard"] = "bayes"
    order: tuple[str, ...] = ()
    source: Literal["tfidf", "llm", "llm-nocheck", "llm-nolist", "none"] = "tfidf"


COND_A = Condition("A", "none")
COND_C = Condition("C", "ig")
COND_D = Condition("D", "ig", "hard")
COND_E = Condition("E", "ig", source="llm")
COND_E_NOCHECK = Condition("E-nocheck", "ig", source="llm-nocheck")
COND_E_NOLIST = Condition("E-nolist", "ig", source="llm-nolist")
COND_F = Condition("F", "llm", source="none")
COND_F_NAMES = Condition("F-names", "llm", source="none")
_NAMED = {
    c.name: c
    for c in (COND_A, COND_C, COND_D, COND_E, COND_E_NOCHECK, COND_E_NOLIST, COND_F, COND_F_NAMES)
}


def condition_b(order: Sequence[str]) -> Condition:
    """Fixed-question baseline for one attribute order."""
    return Condition("B:" + "-".join(order), "fixed", order=tuple(order))


def condition_by_name(name: str) -> Condition:
    """Parse a condition name (``A``, ``C``, ``E-nolist``, ``B:attr-attr-...``)."""
    if name in _NAMED:
        return _NAMED[name]
    if name.startswith("B:"):
        return condition_b(name[2:].split("-"))
    raise ValueError(f"unknown condition {name}")


@dataclass
class Step:
    """One question/answer turn."""

    attr: str
    options: tuple[str, ...]
    ig: float
    answer: str | None
    p_max_before: float
    p_max_after: float
    entropy_after: float


@dataclass
class DialogueResult:
    """Outcome of one dialogue."""

    status: Literal["goal", "unresolved", "no_match"]
    goal_id: str | None
    turns: int
    n_unknown: int
    candidate_ids: tuple[str, ...]
    entropy_initial: float
    p_max_initial: float
    p_max_final: float
    steps: list[Step] = field(default_factory=list)
    info: dict = field(default_factory=dict)  # LLM bookkeeping (attempts, latency, ...)


def select_question(
    cond: Condition,
    p: np.ndarray,
    places: Sequence[Place],
    asked: set[str],
    params: PolicyParams,
    attributes: Sequence[str] = ATTRIBUTES,
) -> tuple[str, float] | None:
    """Pick the next attribute to ask about (or ``None``)."""
    if cond.selector == "none":
        return None
    pool = cond.order if cond.selector == "fixed" else tuple(attributes)
    best: tuple[str, float] | None = None
    for attr in pool:
        if attr in asked or not splits(attr, places, p, params.split_min):
            continue
        opts = answer_domain(attr, places)
        ig = expected_information_gain(p, likelihood_matrix(attr, places, opts, params.eps))
        if ig <= params.delta:
            continue
        if cond.selector == "fixed":
            return attr, ig
        if best is None or ig > best[1] + 1e-12:  # strict: ties keep canonical order
            best = (attr, ig)
    return best


def run_dialogue(
    grounding: GroundingResult,
    cond: Condition,
    params: PolicyParams,
    smap: SemanticMap,
    answer_fn: AnswerFn,
    attributes: Sequence[str] = ATTRIBUTES,
    lang: str = "en",
) -> DialogueResult:
    """Run the shared decision loop for one command."""
    if grounding.status != "ok" or not grounding.candidate_idx:
        return DialogueResult("no_match", None, 0, 0, (), 0.0, 0.0, 0.0, info=dict(grounding.info))
    places = [smap.places[i] for i in grounding.candidate_idx]
    ids = grounding.candidate_ids
    p = softmax(grounding.candidate_scores, grounding.T)
    h0, pmax0 = entropy_bits(p), float(p.max())
    steps: list[Step] = []
    asked: set[str] = set()
    n_unknown = 0

    def finish(status: str, goal: str | None) -> DialogueResult:
        return DialogueResult(
            status,
            goal,
            len(steps),
            n_unknown,
            ids,
            h0,
            pmax0,
            float(p.max()),
            steps,
            dict(grounding.info),
        )

    if cond.selector == "none":
        return finish("goal", ids[int(np.argmax(p))])

    while True:
        if p.max() >= params.tau:
            return finish("goal", ids[int(np.argmax(p))])
        if len(steps) >= params.max_turns:
            break
        sel = select_question(cond, p, places, asked, params, attributes)
        if sel is None:
            break
        attr, ig = sel
        opts = answer_domain(attr, places)
        q = make_question(attr, opts, smap, lang)
        pmax_before = float(p.max())
        ans = answer_fn(q)
        asked.add(attr)
        if ans is None or ans not in opts:  # "I don't know" (or unparseable): belief unchanged
            n_unknown += 1
            ans = None
        elif cond.update == "hard":
            p = hard_filter(p, np.array([pl.attr(attr) == ans for pl in places]))
        else:
            L = likelihood_matrix(attr, places, opts, params.eps)
            p = bayes_update(p, L[opts.index(ans)])
        steps.append(Step(attr, opts, ig, ans, pmax_before, float(p.max()), entropy_bits(p)))

    return finish("unresolved", None)
