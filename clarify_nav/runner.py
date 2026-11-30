"""Experiment harness: runs cases x conditions with simulated users (deterministic from seeds).

This is the only place where targets meet the policy, and only through ``SimulatedUser``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from .cases import Case
from .config import Config, PolicyParams
from .grounding import Grounder, GroundingResult
from .metrics import outcome
from .policy import Condition, run_dialogue
from .semantic_map import SemanticMap
from .user_sim import SimulatedUser


def case_rng(root_entropy: int, spawn_key: tuple[int, ...], case_idx: int) -> np.random.Generator:
    """Generator for one (job, case); identical for every condition (common random numbers)."""
    ss = np.random.SeedSequence(entropy=root_entropy, spawn_key=(*spawn_key, case_idx))
    return np.random.default_rng(ss)


def ground_all(cases: Sequence[Case], grounder: Grounder) -> list[GroundingResult]:
    """Ground every case command once (grounding is deterministic)."""
    return [grounder.ground(c.command) for c in cases]


def run_cell(
    cases: Sequence[Case],
    grounded: Sequence[GroundingResult],
    conditions: Sequence[Condition],
    params: PolicyParams,
    smap: SemanticMap,
    attributes: Sequence[str],
    eps_true: float,
    p_unknown: float,
    root_entropy: int,
    spawn_key: tuple[int, ...],
) -> list[dict[str, object]]:
    """Run all conditions on all cases for one (noise cell, seed) job."""
    rows: list[dict[str, object]] = []
    for cond in conditions:
        for k, (case, g) in enumerate(zip(cases, grounded, strict=True)):
            target = smap.get(case.target) if case.target else None
            rng = case_rng(root_entropy, spawn_key, k)
            user = SimulatedUser(target, eps_true, p_unknown, rng, case.unknown_attrs)
            res = run_dialogue(g, cond, params, smap, user, attributes)
            rows.append({"condition": cond.name, **outcome(case, res)})
    return rows


def measure_latency(
    cases: Sequence[Case],
    conditions: Sequence[Condition],
    cfg: Config,
    smap: SemanticMap,
    grounder: Grounder,
    repeats: int = 3,
) -> list[dict[str, object]]:
    """Wall-clock processing time per command (grounding + policy, user answers instant).

    Non-deterministic; written to a separate file so runs.csv stays byte-identical.
    """
    out = []
    for cond in conditions:
        for k, case in enumerate(cases):
            target = smap.get(case.target) if case.target else None
            best = float("inf")
            for _ in range(repeats):
                user = SimulatedUser(target, 0.0, 0.0, np.random.default_rng(k))
                t0 = time.perf_counter()
                g = grounder.ground(case.command)
                run_dialogue(g, cond, cfg.policy, smap, user, cfg.attributes)
                best = min(best, time.perf_counter() - t0)
            out.append({"condition": cond.name, "case_id": case.id, "latency_ms": best * 1e3})
    return out


def with_tau(params: PolicyParams, tau: float) -> PolicyParams:
    """Copy of params with a different tau."""
    return replace(params, tau=tau)
