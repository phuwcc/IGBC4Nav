"""Per-dialogue outcomes, aggregate metrics and the statistics used in the analysis.

Metric definitions (all computed per condition):
    goal_accuracy       correct goals / cases with a target (ambiguous + clear)
    wrong_goal_rate     wrong goals / cases with a target
    unresolved_rate     no goal sent / cases with a target
    false_act_rate      a goal sent on a no_match case / no_match cases
    turns               mean clarification questions over all cases
    first_turn_res      ambiguous cases correct with <= 1 question / ambiguous cases
    candidate_recall    target in initial candidate set / cases with a target
    redundant_ask_rate  clear cases with >= 1 question / clear cases
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .cases import Case
from .policy import DialogueResult

METRICS = (
    "goal_accuracy",
    "wrong_goal_rate",
    "unresolved_rate",
    "false_act_rate",
    "turns",
    "first_turn_res",
    "candidate_recall",
    "redundant_ask_rate",
)


def _llm_columns(info: dict) -> dict[str, int]:
    """LLM requests in the dialogue, API calls incl. regenerations, and whether the LLM failed
    (E: TF-IDF fallback; F: dialogue given up)."""
    failed = info.get("failed", int(info.get("source") == "tfidf_fallback"))
    attempts = info.get("attempts", 0)
    calls = info.get("calls", min(attempts, 1))
    return {"llm_requests": calls, "llm_calls": attempts, "llm_failed": failed}


def outcome(case: Case, res: DialogueResult) -> dict[str, object]:
    """Flatten a dialogue result into one CSV row (deterministic fields only)."""
    has_t = case.target is not None
    acted = res.status == "goal"
    correct = has_t and acted and res.goal_id == case.target
    return {
        "case_id": case.id,
        "case_type": case.type,
        "target": case.target or "",
        "status": res.status,
        "goal_id": res.goal_id or "",
        "correct": int(correct),
        "wrong": int(acted and not correct),
        "acted": int(acted),
        "turns": res.turns,
        "n_unknown": res.n_unknown,
        "first_turn": int(correct and res.turns <= 1),
        "asked": int(res.turns > 0),
        # F has no candidate set (selector "llm"): recall is not defined there
        "cand_recall": float("nan")
        if res.info.get("source") == "llm_direct"
        else int(has_t and case.target in res.candidate_ids),
        "n_candidates": len(res.candidate_ids),
        "questions": "|".join(s.attr for s in res.steps),
        "answers": "|".join(s.answer or "?" for s in res.steps),
        "p_max_initial": round(res.p_max_initial, 6),
        "p_max_final": round(res.p_max_final, 6),
        "entropy_initial": round(res.entropy_initial, 6),
        **_llm_columns(res.info),
    }


def summarize(df: pd.DataFrame) -> dict[str, float]:
    """Aggregate metrics for one condition (rows = dialogues)."""
    t = df[df.case_type != "no_match"]
    amb = df[df.case_type == "ambiguous"]
    clr = df[df.case_type == "clear"]
    nm = df[df.case_type == "no_match"]

    def m(x: pd.Series) -> float:
        return float(x.mean()) if len(x) else float("nan")

    return {
        "goal_accuracy": m(t.correct),
        "wrong_goal_rate": m(t.wrong),
        "unresolved_rate": m(1 - t.acted),
        "false_act_rate": m(nm.acted),
        "turns": m(df.turns),
        "first_turn_res": m(amb.first_turn),
        "candidate_recall": m(t.cand_recall),
        "redundant_ask_rate": m(clr.asked),
        "n": float(len(df)),
    }


# ----------------------------------------------------------------------------- statistics
def bootstrap_ci(
    values: Sequence[float], n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap CI of i.i.d. values."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = v[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of (a - b) and percentile CI, resampling paired units (here: cases) with replacement."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_ci(d, n_boot, alpha, seed)


def mcnemar_exact(x: Sequence[int], y: Sequence[int]) -> tuple[int, int, float]:
    """Exact (binomial) McNemar test on paired binary outcomes.

    Returns (b, c, p) where b = #(x=1, y=0), c = #(x=0, y=1), p two-sided.
    """
    x = np.asarray(x, dtype=int)
    y = np.asarray(y, dtype=int)
    b = int(((x == 1) & (y == 0)).sum())
    c = int(((x == 0) & (y == 1)).sum())
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(stats.binomtest(b, b + c, 0.5).pvalue)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    den = 1 + z**2 / n
    c = (ph + z**2 / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / den
    return float(c - h), float(c + h)


# ----------------------------------------------------------------------------- calibration
def expected_calibration_error(
    confidence: Sequence[float], correct: Sequence[int], n_bins: int = 15
) -> float:
    """ECE with equal-width bins on [0, 1]: sum_b |B|/n * |acc(B) - conf(B)|."""
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(ece)


def reliability_bins(
    confidence: Sequence[float], correct: Sequence[int], n_bins: int = 15
) -> pd.DataFrame:
    """Per-bin mean confidence, accuracy and count (for reliability diagrams)."""
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rows.append(
                {"bin": b, "conf": conf[m].mean(), "acc": corr[m].mean(), "n": int(m.sum())}
            )
    return pd.DataFrame(rows)
