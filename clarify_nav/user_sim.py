"""Simulated user. It knows the target; the policy sees it only through its answers.

World noise (``eps_true``, ``p_unknown``) is independent of the model's ``eps``.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np

from .question import Question
from .semantic_map import Place


class SimulatedUser:
    """Answers clarifying questions about a target place with noise.

    For each question three uniform draws are consumed in fixed order (so streams stay aligned):
    ``u_unknown`` (answer "I don't know" with prob ``p_unknown``), ``u_err`` (wrong answer with
    prob ``eps_true``) and ``u_pick`` (which wrong option, uniform).
    If the target is ``None`` (no-match command), the attribute is listed in ``unknown_attrs``,
    or the true value is not among the options, the user answers "I don't know". A question about
    the official room name (only the LLM of condition F asks one) is unknown unless
    ``knows_name``: a user who knew the name would have said it.
    """

    def __init__(
        self,
        target: Place | None,
        eps_true: float,
        p_unknown: float,
        rng: np.random.Generator,
        unknown_attrs: Collection[str] = (),
        knows_name: bool = False,
    ) -> None:
        if not 0 <= eps_true <= 1 or not 0 <= p_unknown <= 1:
            raise ValueError("probabilities must be in [0, 1]")
        self._target = target
        self._eps = eps_true
        self._p_unknown = p_unknown
        self._rng = rng
        self._unknown_attrs = frozenset(unknown_attrs) | (frozenset() if knows_name else {"name"})

    def __call__(self, q: Question) -> str | None:
        """Answer ``q`` with an option value or ``None`` ("I don't know")."""
        u_unknown, u_err, u_pick = self._rng.random(3)
        if self._target is None or q.attr in self._unknown_attrs:
            return None
        true_v = self._target.attr(q.attr)
        if true_v not in q.options:
            return None
        if u_unknown < self._p_unknown:
            return None
        if u_err < self._eps:
            others = [o for o in q.options if o != true_v]
            return others[min(int(u_pick * len(others)), len(others) - 1)]
        return true_v


class ScriptedUser:
    """Replays a fixed answer sequence (used to enumerate study decision trees)."""

    def __init__(self, answers: list[str | None]) -> None:
        self.answers = list(answers)
        self.asked: list[Question] = []

    def __call__(self, q: Question) -> str | None:
        """Return the next scripted answer; raise IndexError when the script is exhausted."""
        self.asked.append(q)
        if len(self.asked) > len(self.answers):
            raise IndexError("script exhausted")
        return self.answers[len(self.asked) - 1]
