"""Tune every free parameter on the DEV split only and freeze it.

1. Per score source (TF-IDF for A-D, LLM for E): the no-match threshold ``min_match`` (balanced
   accuracy of "has a target" vs "no match"; middle of the tied values), then the softmax
   temperature T (log-loss of the annotated target over the candidate set).
2. Report log-loss and ECE (15 bins, confidence = p_max) at T = 1, the default T and the fitted T.
3. Sweep model eps x tau x delta for condition C with a DEV pilot user (eps 0.05, p_unknown 0.05,
   10 seeds; not one of the evaluated noise levels). E uses the same values as C.
   Objective per case: 1 if the decision is right (correct goal, or no goal for a no-match
   command), minus 0.5 for a wrong goal, minus 0.05 per question.
4. Pick the best fixed attribute order for B (B-dev) with the same objective.
5. Write results/calibration/* and data/frozen_params.yaml with hashes of the inputs.

LLM outputs come from the response cache (``python -m experiments.fill_llm_cache --split dev``).
Without recorded outputs only the TF-IDF side is tuned, ``llm_recorded`` is false in the frozen
file and the grid runs A-D only.
Never reads the held-out split or the world-noise grid of the experiments.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize_scalar

from clarify_nav.belief import softmax
from clarify_nav.cases import Case, load_cases
from clarify_nav.config import FROZEN_PARAMS, config_hash, load_config, resolve
from clarify_nav.grounding import GroundingResult, result_from_scores
from clarify_nav.llm import CacheMiss, LLMClient
from clarify_nav.metrics import expected_calibration_error, reliability_bins, summarize
from clarify_nav.policy import COND_C, condition_b
from clarify_nav.runner import Grounders, run_cell
from clarify_nav.semantic_map import load_map
from experiments.prompts import prompt_sha256

EPS_GRID = (0.03, 0.05, 0.08, 0.15, 0.3)  # none equals a world-noise test level (0, .1, .2)
TAU_GRID = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
DELTA_GRID = (0.01, 0.05, 0.1, 0.2)
MIN_MATCH_GRID = {
    "tfidf": tuple(np.round(np.arange(0.2, 1.21, 0.05), 2).tolist()),
    "llm": tuple(np.round(np.arange(0.15, 1.0, 0.1), 2).tolist()),  # between integer scores
}
T_BOUNDS = (0.02, 5.0)
DEV_USER_EPS = 0.05
DEV_USER_PUNK = 0.05
DEV_SEEDS = 10
DEV_SEED = 777


def objective(df: pd.DataFrame) -> float:
    """Mean per-case utility (see the module docstring)."""
    right = np.where(df.case_type == "no_match", 1 - df.acted, df.correct)
    return float((right - 0.5 * df.wrong - 0.05 * df.turns).mean())


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pick_min_match(cases: list[Case], raw: list[GroundingResult], grid) -> tuple[float, list]:
    """Threshold with the best balanced accuracy; the middle one if several tie."""
    has = np.array([c.target is not None for c in cases])
    smax = np.array([g.max_score for g in raw])
    table = [
        {
            "min_match": m,
            "accept_target": float((smax[has] >= m).mean()),
            "reject_no_match": float((smax[~has] < m).mean()),
        }
        for m in grid
    ]
    bal = np.round([(r["accept_target"] + r["reject_no_match"]) / 2 for r in table], 9)
    best = np.flatnonzero(bal == bal.max())
    return float(grid[best[(len(best) - 1) // 2]]), table


def calib_stats(cands: list[GroundingResult], cases: list[Case], T: float):
    """Log-loss over cases whose target is a candidate; ECE over all cases with a target."""
    ll, conf, corr = [], [], []
    for g, c in zip(cands, cases, strict=True):
        if c.target is None:
            continue
        p = softmax(g.candidate_scores, T) if g.candidate_ids else np.array([0.0])
        conf.append(float(p.max()))
        corr.append(int(bool(g.candidate_ids) and g.candidate_ids[int(np.argmax(p))] == c.target))
        if c.target in g.candidate_ids:
            ll.append(-np.log(max(p[g.candidate_ids.index(c.target)], 1e-12)))
    return float(np.mean(ll)), expected_calibration_error(conf, corr, 15), conf, corr, len(ll)


def fit_source(name: str, raw: list[GroundingResult], cases, smap, gparams, out: Path) -> dict:
    """min_match and T for one score source."""
    mm, table = pick_min_match(cases, raw, MIN_MATCH_GRID[name])
    gp = replace(gparams, min_match=mm)
    cands = [result_from_scores(g.scores, smap, gp) for g in raw]
    fit = minimize_scalar(
        lambda lt: calib_stats(cands, cases, float(np.exp(lt)))[0],
        bounds=tuple(np.log(T_BOUNDS)),
        method="bounded",
        options={"xatol": 1e-6},
    )
    T_fit = float(round(np.exp(fit.x), 4))
    res: dict = {"min_match": mm, "T": T_fit, "min_match_table": table}
    res["T_at_bound"] = bool(T_fit <= T_BOUNDS[0] * 1.01 or T_fit >= T_BOUNDS[1] * 0.99)
    for label, T in (("raw_T1", 1.0), ("default_T", gparams.T), ("fitted_T", T_fit)):
        ll, ece, conf, corr, n = calib_stats(cands, cases, T)
        res[label] = {"T": T, "log_loss": ll, "ece15": ece}
        reliability_bins(conf, corr, 15).assign(setting=label).to_csv(
            out / f"reliability_{name}_{label}.csv", index=False
        )
    res["n_cases_logloss"], res["n_cases_ece"] = n, len(conf)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dev", default="data/dev.json")
    ap.add_argument("--out", default="results/calibration")
    ap.add_argument("--frozen", default=str(FROZEN_PARAMS))
    args = ap.parse_args()
    if "test" in Path(args.dev).name:
        raise SystemExit("calibrate.py must only be run on the dev split")
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base = load_config()
    smap = load_map(base.map_path)
    client = LLMClient(base.llm, cache_only=True)
    cases = load_cases(args.dev)

    # ---- 1-2: threshold and temperature per score source
    g0 = Grounders(smap, base, client)
    raw_t = [g0.ground("tfidf", c.command) for c in cases]
    cal: dict = {"llm_model": base.llm.model}
    cal["tfidf"] = fit_source("tfidf", raw_t, cases, smap, base.grounding, out)
    try:
        raw_l = [g0.ground("llm", c.command) for c in cases]
        # cases where the LLM failed carry TF-IDF scores; they must not shape the LLM parameters
        ok = [k for k, g in enumerate(raw_l) if g.info["source"] == "llm"]
        cal["n_llm_fallback_dev"] = len(cases) - len(ok)
        cal["llm"] = fit_source(
            "llm", [raw_l[k] for k in ok], [cases[k] for k in ok], smap, base.llm_grounding, out
        )
    except CacheMiss as e:
        print(f"[calibrate] LLM side NOT tuned: {e}")
    cal["llm_recorded"] = "llm" in cal
    plot_reliability(out, cal)
    src = {
        k: {"min_match": cal[k]["min_match"], "T": cal[k]["T"]}
        for k in ("tfidf", "llm")
        if k in cal
    }
    cfg = replace(
        base,
        grounding=replace(base.grounding, **src["tfidf"]),
        llm_grounding=replace(base.llm_grounding, **src.get("llm", {})),
    )
    grounders = Grounders(smap, cfg, client)

    def evaluate(cond, policy) -> dict:
        c = replace(cfg, policy=policy)
        rows = []
        for s in range(DEV_SEEDS):
            rows += run_cell(
                cases, grounders, [cond], c, smap, DEV_USER_EPS, DEV_USER_PUNK, DEV_SEED, (s,)
            )
        df = pd.DataFrame(rows)
        return {**summarize(df), "U": objective(df)}

    # ---- 3: sweep eps x tau x delta for C
    rows = []
    for eps, tau, delta in itertools.product(EPS_GRID, TAU_GRID, DELTA_GRID):
        r = evaluate(COND_C, replace(cfg.policy, eps=eps, tau=tau, delta=delta))
        rows.append({"eps": eps, "tau": tau, "delta": delta, **r})
    sweep = pd.DataFrame(rows).round(10)
    sweep.to_csv(out / "dev_sweep.csv", index=False, float_format="%.10g")
    # ties: fewer turns, fewer wrong goals, then the more conservative (higher) tau, smaller delta
    best = sweep.sort_values(
        ["U", "turns", "wrong_goal_rate", "tau", "delta", "eps"],
        ascending=[False, True, True, False, True, True],
    ).iloc[0]
    sel = {"eps": float(best.eps), "tau": float(best.tau), "delta": float(best.delta)}

    # ---- 4: B order
    policy = replace(cfg.policy, **sel)
    brows = []
    for order in itertools.permutations(cfg.attributes):
        cond = condition_b(order)
        brows.append({"condition": cond.name, **evaluate(cond, policy)})
    bdf = pd.DataFrame(brows).round(10)
    bdf.to_csv(out / "dev_b_orders.csv", index=False, float_format="%.10g")
    b_dev = bdf.sort_values(["U", "turns", "condition"], ascending=[False, True, True]).iloc[0]

    cal["selected"] = sel
    cal["selected_dev_summary"] = {
        k: float(best[k]) for k in ("goal_accuracy", "wrong_goal_rate", "turns", "U")
    }
    cal["b_dev_order"] = b_dev.condition
    cal["dev_user"] = {"eps": DEV_USER_EPS, "p_unknown": DEV_USER_PUNK, "seeds": DEV_SEEDS}
    (out / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n")

    files = ("dev_sweep.csv", "dev_b_orders.csv")
    dev_hash = hashlib.sha256(b"".join((out / f).read_bytes() for f in files)).hexdigest()
    frozen = {
        "grounding": src["tfidf"],
        "llm_grounding": src.get("llm", {}),
        "policy": sel,
        "b_dev_order": b_dev.condition,
        "llm_recorded": cal["llm_recorded"],
        "llm_model": base.llm.model,
        "llm_prompt_sha256": prompt_sha256(smap),
        "dev_results_sha256": dev_hash,
        "dev_results_files": [f"{args.out}/{f}" for f in files],
        "dev_cases_sha256": sha256_file(resolve(args.dev)),
        "map_sha256": sha256_file(resolve(base.map_path)),
        "base_config_hash": config_hash(base),
        "note": "Tuned on dev only by experiments/calibrate.py. Do not edit by hand.",
    }
    resolve(args.frozen).write_text(yaml.safe_dump(frozen, sort_keys=False))
    show = {k: {m: v for m, v in cal[k].items() if m != "min_match_table"} for k in src}
    print(json.dumps({**show, "selected": sel, **cal["selected_dev_summary"]}, indent=1))
    print("B-dev:", b_dev.condition)


def plot_reliability(out: Path, cal: dict) -> None:
    from experiments import plotstyle

    plotstyle.setup()
    plt = plotstyle.plt
    sources = [(k, t) for k, t in (("tfidf", "TF-IDF"), ("llm", "LLM")) if k in cal]
    fig, axes = plt.subplots(1, len(sources), figsize=(3.4 * len(sources), 3.4), squeeze=False)
    axes = axes[0]
    for ax, (name, title) in zip(axes, sources, strict=True):
        ax.plot([0, 1], [0, 1], color=plotstyle.COLORS["ref"], lw=1, ls="--", label="perfect")
        for label, col in (("raw_T1", plotstyle.COLORS["B"]), ("fitted_T", plotstyle.COLORS["C"])):
            df = pd.read_csv(out / f"reliability_{name}_{label}.csv")
            c = cal[name][label]
            text = f"T={c['T']:.3g} (ECE {c['ece15']:.3f})"
            ax.plot(df.conf, df.acc, marker="o", ms=5, color=col, label=text)
        ax.set_xlabel("confidence (p_max)")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{title}: reliability on dev", loc="left", fontsize=9)
        ax.legend(loc="upper left", fontsize=7)
    axes[0].set_ylabel("accuracy (argmax = target)")
    plotstyle.save(fig, out / "reliability")


if __name__ == "__main__":
    main()
