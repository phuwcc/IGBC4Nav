"""Experiment harness: runs cases x conditions with simulated users (deterministic from seeds).

This is the only place where targets meet the policy, and only through ``SimulatedUser``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from .cases import Case
from .config import Config
from .grounding import Grounder, GroundingResult
from .llm import LLMClient
from .llm_direct import run_direct_dialogue
from .llm_grounding import LLMGrounder
from .metrics import outcome
from .policy import AnswerFn, Condition, DialogueResult, run_dialogue
from .semantic_map import SemanticMap
from .user_sim import SimulatedUser


def case_rng(root_entropy: int, spawn_key: tuple[int, ...], case_idx: int) -> np.random.Generator:
    """Generator for one (job, case); identical for every condition (common random numbers)."""
    ss = np.random.SeedSequence(entropy=root_entropy, spawn_key=(*spawn_key, case_idx))
    return np.random.default_rng(ss)


class Grounders:
    """The score sources of all conditions, plus the LLM client used by F."""

    def __init__(self, smap: SemanticMap, cfg: Config, client: LLMClient | None = None) -> None:
        self.client = client
        tfidf = Grounder(smap, cfg.grounding)
        self._by_source: dict[str, Any] = {"tfidf": tfidf}
        if client is not None:
            mk = lambda **k: LLMGrounder(smap, client, cfg.llm_grounding, tfidf, **k)  # noqa: E731
            self._by_source |= {
                "llm": mk(),
                "llm-nocheck": mk(check=False),
                "llm-nolist": mk(with_places=False),
            }
        self._memo: dict[tuple[str, str], GroundingResult] = {}

    def ground(self, source: str, command: str) -> GroundingResult:
        """Ground a command with one source (memoised: grounding is deterministic)."""
        k = (source, command)
        if k not in self._memo:
            self._memo[k] = self._by_source[source].ground(command)
        return self._memo[k]


def run_case(
    command: str,
    cond: Condition,
    cfg: Config,
    smap: SemanticMap,
    grounders: Grounders,
    answer_fn: AnswerFn,
) -> DialogueResult:
    """One dialogue under any condition."""
    if cond.selector == "llm":
        return run_direct_dialogue(command, smap, grounders.client, answer_fn, cfg.policy.max_turns)
    g = grounders.ground(cond.source, command)
    return run_dialogue(g, cond, cfg.policy, smap, answer_fn, cfg.attributes)


def run_cell(
    cases: Sequence[Case],
    grounders: Grounders,
    conditions: Sequence[Condition],
    cfg: Config,
    smap: SemanticMap,
    eps_true: float,
    p_unknown: float,
    root_entropy: int,
    spawn_key: tuple[int, ...],
) -> list[dict[str, object]]:
    """Run all conditions on all cases for one (noise cell, seed) job."""
    rows: list[dict[str, object]] = []
    for cond in conditions:
        for k, case in enumerate(cases):
            target = smap.get(case.target) if case.target else None
            user = SimulatedUser(
                target,
                eps_true,
                p_unknown,
                case_rng(root_entropy, spawn_key, k),
                case.unknown_attrs,
                knows_name=cond.name == "F-names",
            )
            res = run_case(case.command, cond, cfg, smap, grounders, user)
            rows.append({"condition": cond.name, **outcome(case, res)})
    return rows


def measure_latency(
    cases: Sequence[Case],
    conditions: Sequence[Condition],
    cfg: Config,
    smap: SemanticMap,
    client: LLMClient | None,
    repeats: int = 3,
) -> list[dict[str, object]]:
    """Processing time per command with a noise-free user who answers instantly.

    ``code_ms`` is measured here (best of ``repeats``); ``llm_ms`` is the recorded latency of the
    LLM calls when they were made. Wall clock, so it is written to a separate file.
    """
    out = []
    for cond in conditions:
        grounders = Grounders(smap, cfg, client)
        for case in cases:
            target = smap.get(case.target) if case.target else None
            best, llm_ms = float("inf"), 0.0
            for _ in range(repeats):
                grounders._memo.clear()
                user = SimulatedUser(target, 0.0, 0.0, np.random.default_rng(0), case.unknown_attrs)
                t0 = time.perf_counter()
                res = run_case(case.command, cond, cfg, smap, grounders, user)
                best = min(best, time.perf_counter() - t0)
                llm_ms = float(res.info.get("latency_ms", 0.0))
            row = {"condition": cond.name, "case_id": case.id, "code_ms": best * 1e3}
            out.append({**row, "llm_ms": llm_ms, "latency_ms": best * 1e3 + llm_ms})
    return out
