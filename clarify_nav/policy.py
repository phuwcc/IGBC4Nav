"""The single dialogue loop shared by all conditions (A, B, C, D).

Decision rule (all conditions except A):
    p_max >= tau                              -> send goal (argmax)
    elif turns < max_turns and a question q is selected with IG(q) > delta -> ask q
    else                                      -> goal if p_max >= tau_floor, otherwise "unresolved"

Conditions differ only in question selection and belief update:
    A  Always Act: never asks; goal = argmax of the initial belief.
    B  Fixed Question: first attribute in a fixed order that splits the candidates with IG > delta.
    C  Information Gain: attribute with maximal IG (> delta); Bayesian update with noise model eps.
    D  Ablation: IG selection as C, but candidates contradicting the answer are removed
       (hard filter).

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
    """Experimental condition."""

    name: str
    selector: Literal["none", "fixed", "ig"]
    update: Literal["bayes", "hard"] = "bayes"
    order: tuple[str, ...] = ()


COND_A = Condition("A", "none")
COND_C = Condition("C", "ig", "bayes")
COND_D = Condition("D", "ig", "hard")


def condition_b(order: Sequence[str]) -> Condition:
    """Fixed-question baseline for one attribute order."""
    return Condition("B:" + "-".join(order), "fixed", "bayes", tuple(order))


def condition_by_name(name: str) -> Condition:
    """Parse ``A``, ``C``, ``D`` or ``B:attr-attr-...``."""
    if name == "A":
        return COND_A
    if name == "C":
        return COND_C
    if name == "D":
        return COND_D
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
        return DialogueResult("no_match", None, 0, 0, (), 0.0, 0.0, 0.0)
    places = [smap.places[i] for i in grounding.candidate_idx]
    ids = grounding.candidate_ids
    p = softmax(grounding.candidate_scores, params.T)
    h0, pmax0 = entropy_bits(p), float(p.max())
    steps: list[Step] = []
    asked: set[str] = set()
    n_unknown = 0

    def finish(status: str, goal: str | None) -> DialogueResult:
        return DialogueResult(
            status, goal, len(steps), n_unknown, ids, h0, pmax0, float(p.max()), steps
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

    if p.max() >= params.tau_floor:
        return finish("goal", ids[int(np.argmax(p))])
    return finish("unresolved", None)
