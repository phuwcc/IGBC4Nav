"""Calibrate T and select (eps, tau, delta) and the dev B order on the DEV split only.

1. Fit the softmax temperature T by minimising the log-loss of the annotated target over the
   grounder's candidate set (dev cases whose target is in the candidate set).
2. Report ECE (15 equal-width bins, confidence = p_max, correct = argmax == target) and log-loss
   before (T = 1, raw scores; and the a-priori default T) and after; draw a reliability diagram.
3. Sweep model eps x tau x delta for condition C on dev with a DEV pilot user
   (eps_user = 0.05, p_unknown = 0.05, 10 seeds; deliberately not one of the test noise levels),
   objective U = goal_accuracy - 0.5 * wrong_goal_rate - 0.05 * turns.
4. With the selected parameters, pick the best fixed attribute order for B on dev (B-dev).
5. Write results/calibration/* and data/frozen_params.yaml (with SHA-256 hashes of the dev
   results and of data/dev.json).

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
from clarify_nav.cases import load_cases
from clarify_nav.config import config_hash, load_config, resolve
from clarify_nav.grounding import Grounder
from clarify_nav.metrics import expected_calibration_error, reliability_bins, summarize
from clarify_nav.policy import COND_C, condition_b
from clarify_nav.runner import ground_all, run_cell
from clarify_nav.semantic_map import load_map

EPS_GRID = (0.03, 0.05, 0.08, 0.15, 0.3)  # none equals a world-noise test level (0, .1, .2)
TAU_GRID = (0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
DELTA_GRID = (0.01, 0.05, 0.1, 0.2)
DEV_USER_EPS = 0.05
DEV_USER_PUNK = 0.05
DEV_SEEDS = 10
DEV_SEED = 777


def objective(s: dict[str, float]) -> float:
    """Selection objective on dev."""
    return s["goal_accuracy"] - 0.5 * s["wrong_goal_rate"] - 0.05 * s["turns"]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calib_stats(scores_list, target_pos, T):
    """Log-loss over cases with target in candidates; ECE/argmax over all target cases."""
    ll, conf, corr = [], [], []
    for s, t in zip(scores_list, target_pos, strict=True):
        p = softmax(s, T) if len(s) else np.array([1.0])
        conf.append(float(p.max()) if len(s) else 0.0)
        corr.append(int(t is not None and len(s) > 0 and int(np.argmax(p)) == t))
        if t is not None:
            ll.append(-np.log(max(p[t], 1e-12)))
    return float(np.mean(ll)), expected_calibration_error(conf, corr, 15), conf, corr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev", default="data/dev.json")
    ap.add_argument("--out", default="results/calibration")
    ap.add_argument("--frozen", default="data/frozen_params.yaml")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if "test" in Path(args.dev).name:
        raise SystemExit("calibrate.py must only be run on the dev split")
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    smap = load_map(cfg.map_path)
    grounder = Grounder(smap, cfg.grounding)
    cases = load_cases(args.dev)
    grounded = ground_all(cases, grounder)

    # ---- 1-2: temperature
    tc = [(g, c) for g, c in zip(grounded, cases, strict=True) if c.target is not None]
    scores = [g.candidate_scores if g.status == "ok" else np.array([]) for g, _ in tc]
    tpos = [g.candidate_ids.index(c.target) if c.target in g.candidate_ids else None for g, c in tc]
    fit = minimize_scalar(
        lambda lt: calib_stats(scores, tpos, float(np.exp(lt)))[0],
        bounds=(np.log(0.005), np.log(5.0)),
        method="bounded",
        options={"xatol": 1e-6},
    )
    T_fit = float(round(np.exp(fit.x), 4))
    calib = {}
    for label, T in (("raw_T1", 1.0), ("default_T", cfg.policy.T), ("fitted_T", T_fit)):
        ll, ece, conf, corr = calib_stats(scores, tpos, T)
        calib[label] = {"T": T, "log_loss": ll, "ece15": ece}
        reliability_bins(conf, corr, 15).assign(setting=label).to_csv(
            out / f"reliability_{label}.csv", index=False
        )
    calib["n_cases_logloss"] = int(sum(t is not None for t in tpos))
    calib["n_cases_ece"] = len(tpos)
    plot_reliability(out, calib)

    # ---- 3: sweep eps x tau x delta for C on dev
    root = DEV_SEED
    rows = []
    for eps, tau, delta in itertools.product(EPS_GRID, TAU_GRID, DELTA_GRID):
        params = replace(cfg.policy, T=T_fit, eps=eps, tau=tau, delta=delta)
        cell = []
        for s in range(DEV_SEEDS):
            cell += run_cell(
                cases,
                grounded,
                [COND_C],
                params,
                smap,
                cfg.attributes,
                DEV_USER_EPS,
                DEV_USER_PUNK,
                root,
                (s,),
            )
        summ = summarize(pd.DataFrame(cell))
        rows.append({"eps": eps, "tau": tau, "delta": delta, **summ, "U": objective(summ)})
    sweep = pd.DataFrame(rows)
    sweep = sweep.round(10)
    sweep.to_csv(out / "dev_sweep.csv", index=False, float_format="%.10g")
    # ties: fewer turns, fewer wrong goals, then the more conservative (higher) tau, smaller delta
    best = sweep.sort_values(
        ["U", "turns", "wrong_goal_rate", "tau", "delta", "eps"],
        ascending=[False, True, True, False, True, True],
    ).iloc[0]
    sel = {"T": T_fit, "eps": float(best.eps), "tau": float(best.tau), "delta": float(best.delta)}

    # ---- 4: B order on dev
    params = replace(cfg.policy, **sel)
    brows = []
    for order in itertools.permutations(cfg.attributes):
        cond = condition_b(order)
        cell = []
        for s in range(DEV_SEEDS):
            cell += run_cell(
                cases,
                grounded,
                [cond],
                params,
                smap,
                cfg.attributes,
                DEV_USER_EPS,
                DEV_USER_PUNK,
                root,
                (s,),
            )
        summ = summarize(pd.DataFrame(cell))
        brows.append({"condition": cond.name, **summ, "U": objective(summ)})
    bdf = pd.DataFrame(brows).round(10)
    bdf.to_csv(out / "dev_b_orders.csv", index=False, float_format="%.10g")
    b_dev = bdf.sort_values(["U", "turns", "condition"], ascending=[False, True, True]).iloc[0]

    calib["selected"] = sel
    calib["selected_dev_summary"] = {
        k: float(best[k]) for k in ("goal_accuracy", "wrong_goal_rate", "turns", "U")
    }
    calib["b_dev_order"] = b_dev.condition
    calib["dev_user"] = {"eps": DEV_USER_EPS, "p_unknown": DEV_USER_PUNK, "seeds": DEV_SEEDS}
    calib["objective"] = "U = goal_accuracy - 0.5*wrong_goal_rate - 0.05*turns"
    (out / "calibration.json").write_text(json.dumps(calib, indent=2) + "\n")

    dev_hash = hashlib.sha256(
        b"".join((out / f).read_bytes() for f in ("dev_sweep.csv", "dev_b_orders.csv"))
    ).hexdigest()
    frozen = {
        "policy": sel,
        "b_dev_order": b_dev.condition,
        "dev_results_sha256": dev_hash,
        "dev_results_files": [f"{args.out}/dev_sweep.csv", f"{args.out}/dev_b_orders.csv"],
        "dev_cases_sha256": sha256_file(resolve(args.dev)),
        "base_config_hash": config_hash(cfg),
        "note": "Tuned on dev only by experiments/calibrate.py. Do not edit by hand.",
    }
    resolve(args.frozen).write_text(yaml.safe_dump(frozen, sort_keys=False))
    print(
        json.dumps(
            {
                k: calib[k]
                for k in (
                    "raw_T1",
                    "default_T",
                    "fitted_T",
                    "selected",
                    "selected_dev_summary",
                    "b_dev_order",
                )
            },
            indent=1,
        )
    )


def plot_reliability(out: Path, calib: dict) -> None:
    from experiments import plotstyle

    plotstyle.setup()
    plt = plotstyle.plt
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], color=plotstyle.COLORS["ref"], lw=1, ls="--", label="perfect")
    for label, col in (("raw_T1", plotstyle.COLORS["B"]), ("fitted_T", plotstyle.COLORS["C"])):
        df = pd.read_csv(out / f"reliability_{label}.csv")
        c = calib[label]
        ax.plot(
            df.conf,
            df.acc,
            marker="o",
            ms=5,
            color=col,
            label=f"T={c['T']:.3g} (ECE {c['ece15']:.3f})",
        )
    ax.set_xlabel("confidence (p_max)")
    ax.set_ylabel("accuracy (argmax = target)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Reliability on dev (15 bins)", loc="left", fontsize=9)
    ax.legend(loc="upper left", fontsize=7)
    plotstyle.save(fig, out / "reliability")


if __name__ == "__main__":
    main()
