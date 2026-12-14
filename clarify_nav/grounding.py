"""Grounding: command text -> similarity score s_i for every place.

Pipeline: normalisation -> filler removal -> char n-gram TF-IDF cosine against each place's name,
aliases and generic type aliases (max over strings) -> exact alias bonus -> attribute-mention bonus.
If max s_i < ``min_match`` the status is ``no_match``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import GroundingParams, LLMGroundingParams
from .semantic_map import SemanticMap

#: Words that carry no place information in navigation commands.
FILLER: frozenset[str] = frozenset(
    """an the to me us take bring go get head lead walk drive guide show please pls can could
    would you u i we want wanna need needs like let lets let's s where is are it its of for my our
    your this that there here now right away quickly ok okay hey robot so just over towards toward
    into in at on find way some somewhere one place spot area which with by near next close
    beside behind around up down do does am be gotta got gonna again kindly then and or
    dua toi den hay di muon cho can gan o tai lam on""".split()
)

_RE_NONWORD = re.compile(r"[^a-z0-9]+")


def normalize(text: str) -> str:
    """Lower-case, strip accents and punctuation, collapse whitespace."""
    t = unicodedata.normalize("NFKD", text.replace("đ", "d").replace("Đ", "D"))
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    t = t.replace("'", "")
    t = _RE_NONWORD.sub(" ", t)
    return " ".join(t.split())


def strip_filler(norm: str) -> str:
    """Remove filler words from a normalised string.

    The article "a" is removed unless it is the last remaining word ("meeting room a").
    """
    words = [w for w in norm.split() if w not in FILLER]
    return " ".join(w for k, w in enumerate(words) if w != "a" or k == len(words) - 1)


def contains_phrase(norm_text: str, phrase: str) -> bool:
    """Whole-word phrase containment on normalised strings."""
    return bool(phrase) and f" {phrase} " in f" {norm_text} "


def remove_phrase(norm_text: str, phrase: str) -> str:
    """Remove all whole-word occurrences of ``phrase``."""
    out = f" {norm_text} ".replace(f" {phrase} ", " ")
    return " ".join(out.split())


@dataclass(frozen=True)
class GroundingResult:
    """Output of :meth:`Grounder.ground`.

    Attributes:
        status: ``"ok"`` or ``"no_match"``.
        scores: s_i for every place (map order).
        candidate_idx: indices of candidate places, sorted by score desc (ties: map order).
        candidate_ids: ids of candidate places (same order).
        mentions: attribute values mentioned in the command, e.g. ``{"landmark": ("elevator",)}``.
        T: softmax temperature that belongs to the source of these scores.
        info: provenance (source, LLM label, attempts, ...) for logging only.
    """

    status: str
    scores: np.ndarray
    candidate_idx: tuple[int, ...]
    candidate_ids: tuple[str, ...]
    mentions: dict[str, tuple[str, ...]]
    T: float = 0.1
    info: dict = field(default_factory=dict)

    @property
    def candidate_scores(self) -> np.ndarray:
        """Scores of the candidates (same order as ``candidate_ids``)."""
        return self.scores[list(self.candidate_idx)]

    @property
    def max_score(self) -> float:
        """Best score over all places."""
        return float(self.scores.max())


def result_from_scores(
    scores: np.ndarray,
    smap: SemanticMap,
    params: GroundingParams | LLMGroundingParams,
    mentions: dict[str, tuple[str, ...]] | None = None,
    info: dict | None = None,
) -> GroundingResult:
    """Candidate set from scores; the same rule for TF-IDF and LLM scores.

    Candidates score at least ``min_match`` and lie within ``cand_margin`` of the best score.
    """
    mentions, info = mentions or {}, info or {}
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    smax = float(scores[order[0]])
    if smax < params.min_match:
        return GroundingResult("no_match", scores, (), (), mentions, params.T, info)
    # 1e-9: LLM scores are multiples of 0.1, so the bounds must not depend on float rounding
    low = max(params.min_match, smax - params.cand_margin) - 1e-9
    cands = [i for i in order if scores[i] >= low][: params.max_candidates]
    ids = tuple(smap.ids[i] for i in cands)
    return GroundingResult("ok", scores, tuple(cands), ids, mentions, params.T, info)


class Grounder:
    """TF-IDF + alias-dictionary grounder over a :class:`SemanticMap`."""

    def __init__(self, smap: SemanticMap, params: GroundingParams | None = None) -> None:
        self.smap = smap
        self.params = params or GroundingParams()
        self._attr_phrases: list[tuple[str, str, str]] = sorted(
            (
                (attr, value, normalize(al))
                for attr, vals in smap.attribute_aliases.items()
                for value, als in vals.items()
                for al in als
            ),
            key=lambda t: -len(t[2]),
        )
        # TF-IDF index: place strings with attribute phrases removed ("upstairs toilets" ->
        # "toilets"), so attribute words in a command do not match aliases that contain them;
        # attribute mentions are scored separately by the attribute bonus.
        strings: list[str] = []
        owner: list[int] = []
        for i, place in enumerate(smap.places):
            for s in smap.place_strings(place):
                n = normalize(s)
                stripped = self.mentions(n)[1]
                n = stripped or n
                if n:
                    strings.append(n)
                    owner.append(i)
        self._strings = strings
        self._owner = np.asarray(owner)
        self._vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(self.params.ngram_min, self.params.ngram_max),
            sublinear_tf=True,
        )
        self._mat = self._vec.fit_transform(strings)
        # Specific aliases (name + aliases, not generic type words) for the exact-alias bonus.
        self._specific: list[tuple[int, str]] = [
            (i, normalize(s)) for i, p in enumerate(smap.places) for s in (p.name, *p.aliases)
        ]
        self._generic: list[tuple[int, str]] = [
            (i, normalize(s))
            for i, p in enumerate(smap.places)
            for s in smap.type_aliases.get(p.type, ())
        ]

    # ------------------------------------------------------------------ helpers
    def _tfidf_sim(self, phrase: str) -> np.ndarray:
        n = len(self.smap.places)
        if not phrase:
            return np.zeros(n)
        q = self._vec.transform([phrase])
        sims = (self._mat @ q.T).toarray().ravel()
        best = np.zeros(n)
        np.maximum.at(best, self._owner, sims)
        return best

    def mentions(self, norm: str) -> tuple[dict[str, tuple[str, ...]], str]:
        """Attribute values mentioned in a normalised command, and the residual text."""
        found: dict[str, list[str]] = {}
        residual = norm
        for attr, value, phrase in self._attr_phrases:
            if contains_phrase(residual, phrase):
                found.setdefault(attr, [])
                if value not in found[attr]:
                    found[attr].append(value)
                residual = remove_phrase(residual, phrase)
        return {k: tuple(v) for k, v in found.items()}, residual

    def _alias_bonus(self, norm: str) -> np.ndarray:
        """Exact alias bonus; an alias that is a sub-phrase of another matched alias is dropped."""
        n = len(self.smap.places)
        matched = [(i, a) for i, a in self._specific + self._generic if contains_phrase(norm, a)]
        bonus = np.zeros(n)
        for i, a in matched:
            dominated = any(a != b and contains_phrase(b, a) for _, b in matched)
            if not dominated:
                bonus[i] = self.params.alias_bonus
        return bonus

    # ------------------------------------------------------------------ public
    def ground(self, command: str) -> GroundingResult:
        """Score every place for ``command`` and build the candidate set."""
        p = self.params
        norm = normalize(command)
        mentions, residual = self.mentions(norm)
        full = strip_filler(norm)
        resid = strip_filler(residual)
        sim = self._tfidf_sim(full)
        if resid and resid != full:
            sim = np.maximum(sim, self._tfidf_sim(resid))
        scores = sim + self._alias_bonus(norm)
        for attr, values in mentions.items():
            has = np.array([pl.attr(attr) in values for pl in self.smap.places], dtype=float)
            scores = scores + p.attr_bonus * has
        return result_from_scores(scores, self.smap, p, mentions, {"source": "tfidf"})
