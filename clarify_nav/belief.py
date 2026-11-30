"""Belief over candidate goals: softmax initialisation, entropy, Bayes update, hard filter."""

from __future__ import annotations

import numpy as np


def softmax(scores: np.ndarray, T: float) -> np.ndarray:
    """p_i = exp(s_i / T) / sum_j exp(s_j / T) (numerically stable)."""
    s = np.asarray(scores, dtype=float) / T
    s = s - s.max()
    e = np.exp(s)
    return e / e.sum()


def entropy_bits(p: np.ndarray) -> float:
    """Shannon entropy H(p) in bits (0 log 0 := 0)."""
    p = np.asarray(p, dtype=float)
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum())


def bayes_update(p: np.ndarray, likelihood: np.ndarray) -> np.ndarray:
    """p_i' = L_i p_i / sum_j L_j p_j.

    Raises:
        ValueError: if the evidence has zero probability under the belief.
    """
    post = np.asarray(p, dtype=float) * np.asarray(likelihood, dtype=float)
    z = post.sum()
    if z <= 0:
        raise ValueError("zero-probability evidence")
    return post / z


def hard_filter(p: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Zero out candidates with ``keep == False`` and renormalise.

    If nothing survives, the belief is returned unchanged (the answer is ignored).
    """
    post = np.where(np.asarray(keep, dtype=bool), np.asarray(p, dtype=float), 0.0)
    z = post.sum()
    return np.asarray(p, dtype=float).copy() if z <= 0 else post / z
