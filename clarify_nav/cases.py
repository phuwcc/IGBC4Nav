"""Evaluation cases (dev / test). Only experiment drivers read these; the policy never does."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import resolve

CASE_TYPES = ("ambiguous", "clear", "no_match")


@dataclass(frozen=True)
class Case:
    """One annotated command.

    Attributes:
        id: unique case id.
        command: the user's English command.
        type: ambiguous | clear | no_match.
        target: intended place id (``None`` for no_match).
        candidates: annotator's set of places the command is consistent with (ambiguous: 2-4).
        unknown_attrs: attributes the (simulated) user does not know.
        note: free-text annotation.
    """

    id: str
    command: str
    type: str
    target: str | None
    candidates: tuple[str, ...] = ()
    unknown_attrs: tuple[str, ...] = ()
    note: str = ""
    extra: dict = field(default_factory=dict, compare=False)


def load_cases(path: str | Path) -> list[Case]:
    """Load a case file (``{"split": ..., "cases": [...]}``)."""
    raw = json.loads(resolve(path).read_text())
    out = []
    for d in raw["cases"]:
        if d["type"] not in CASE_TYPES:
            raise ValueError(f"bad case type in {d['id']}")
        out.append(
            Case(
                id=d["id"],
                command=d["command"],
                type=d["type"],
                target=d.get("target"),
                candidates=tuple(d.get("candidates", ())),
                unknown_attrs=tuple(d.get("unknown_attrs", ())),
                note=d.get("note", ""),
            )
        )
    return out
