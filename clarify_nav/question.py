"""Templated attribute questions, the noisy answer model and Expected Information Gain."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .belief import bayes_update, entropy_bits
from .semantic_map import Place, SemanticMap

TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "type": "What kind of place do you mean: {opts}?",
        "floor": "Which floor is it on: {opts}?",
        "area": "Which part of the building is it in: {opts}?",
        "landmark": "What is it near: {opts}?",
    },
    "vi": {
        "type": "Bạn muốn đến loại địa điểm nào: {opts}?",
        "floor": "Địa điểm đó ở tầng nào: {opts}?",
        "area": "Địa điểm đó ở khu vực nào: {opts}?",
        "landmark": "Địa điểm đó ở gần đâu: {opts}?",
    },
}
UNKNOWN_LABEL: dict[str, str] = {"en": "I don't know", "vi": "Tôi không biết"}


@dataclass(frozen=True)
class Question:
    """A clarifying question about one attribute with a finite answer set.

    ``options`` are attribute values; "I don't know" is always allowed and encoded as ``None``.
    """

    attr: str
    options: tuple[str, ...]
    text: str


def answer_domain(attr: str, places: Sequence[Place]) -> tuple[str, ...]:
    """A_q: sorted distinct values of ``attr`` over the candidate places."""
    return tuple(sorted({p.attr(attr) for p in places}))


def splits(attr: str, places: Sequence[Place], p: np.ndarray, split_min: float) -> bool:
    """True if ``attr`` takes >= 2 values among candidates with belief >= split_min."""
    live = {pl.attr(attr) for pl, pi in zip(places, p, strict=True) if pi >= split_min}
    return len(live) >= 2


def likelihood_matrix(
    attr: str, places: Sequence[Place], options: Sequence[str], eps: float
) -> np.ndarray:
    """L[a, i] = P(a | i, q) = 1 - eps if attr_q(i) == a else eps / (|A_q| - 1).

    Requires every candidate's value to be in ``options`` (true when options = A_q).
    """
    k = len(options)
    if k < 2:
        raise ValueError("question needs at least two options")
    vals = np.array([pl.attr(attr) for pl in places])
    match = vals[None, :] == np.asarray(options)[:, None]
    return np.where(match, 1.0 - eps, eps / (k - 1))


def expected_information_gain(p: np.ndarray, L: np.ndarray) -> float:
    """IG(q) = H(p) - sum_a p(a|q) H(p(.|a,q)), p(a|q) = sum_i p_i P(a|i,q)."""
    p = np.asarray(p, dtype=float)
    pa = L @ p
    h_post = 0.0
    for a in range(L.shape[0]):
        if pa[a] > 0:
            h_post += pa[a] * entropy_bits(bayes_update(p, L[a]))
    return max(0.0, entropy_bits(p) - h_post)


def make_question(
    attr: str, options: Sequence[str], smap: SemanticMap, lang: str = "en"
) -> Question:
    """Render a templated question."""
    labels = [smap.label(attr, o, lang) for o in options]
    joiner = " hay " if lang == "vi" else " or "
    opts = ", ".join(labels[:-1]) + joiner + labels[-1] if len(labels) > 1 else labels[0]
    return Question(attr, tuple(options), TEMPLATES[lang][attr].format(opts=opts))
