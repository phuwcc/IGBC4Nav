"""EXPLORATORY post-hoc sensitivity (NOT used for any selection; frozen params stay unchanged).

Re-runs C and D on a split with model eps in {0.03 (frozen), 0.1, 0.2, 0.3} and tau_floor in
{0.5 (frozen), 0.55}, over the same world-noise grid and seeds as run_grid. Purpose: show how the
H2 comparison (soft Bayes vs hard filter) depends on the model eps and on the tau_floor tie rule.
Writes results/<run_id>/analysis/sensitivity.csv (+ .tex).
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from clarify_nav.cases import load_cases
from clarify_nav.config import load_config, resolve
from clarify_nav.grounding import Grounder
from clarify_nav.metrics import summarize
from clarify_nav.policy import COND_C, COND_D
from clarify_nav.runner import ground_all, run_cell
from clarify_nav.semantic_map import load_map
from experiments.analyze import latest_run, write_table
from experiments.run_grid import verify_frozen

EPS = (0.03, 0.1, 0.2, 0.3)
TAU_FLOOR = (0.5, 0.55)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", nargs="?", default=None)
    args = ap.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else latest_run()
    man = json.loads((run_dir / "manifest.json").read_text())
    split = man["split"]
    fz = verify_frozen(resolve("data/frozen_params.yaml"), split)
    exp = yaml.safe_load(resolve("config/experiment.yaml").read_text())
    cfg = load_config()
    base = replace(cfg.policy, **fz["policy"])
    smap = load_map(cfg.map_path)
    cases = load_cases(f"data/{split}.json")
    grounded = ground_all(cases, Grounder(smap, cfg.grounding))
    root = np.random.SeedSequence(exp["base_seed"])
    cells = list(
        itertools.product(exp["eps_true"].items(), exp["p_unknown"], range(man["n_seeds"]))
    )
    children = root.spawn(len(cells))  # identical user streams to run_grid
    rows = []
    for eps, tf in itertools.product(EPS, TAU_FLOOR):
        params = replace(base, eps=eps, tau_floor=tf)
        for ((lvl, e), pu, _s), ch in zip(cells, children, strict=True):
            for r in run_cell(
                cases,
                grounded,
                [COND_C, COND_D],
                params,
                smap,
                cfg.attributes,
                e,
                pu,
                root.entropy,
                ch.spawn_key,
            ):
                rows.append({"model_eps": eps, "tau_floor": tf, "eps_true": lvl, **r})
    df = pd.DataFrame(rows)
    out = []
    for (eps, tf, lvl, cond), d in df.groupby(["model_eps", "tau_floor", "eps_true", "condition"]):
        s = summarize(d)
        out.append(
            {
                "model_eps": eps,
                "tau_floor": tf,
                "eps_true": lvl,
                "condition": cond,
                "Acc.": s["goal_accuracy"],
                "Wrong": s["wrong_goal_rate"],
                "Unres.": s["unresolved_rate"],
                "Turns": s["turns"],
            }
        )
    t = pd.DataFrame(out).set_index(["eps_true", "model_eps", "tau_floor", "condition"])
    t = t.sort_index()
    write_table(
        t,
        run_dir / "analysis",
        "table_sensitivity_exploratory",
        "EXPLORATORY post-hoc sensitivity of C and D to model eps and tau\\_floor "
        "(not used for selection).",
    )
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
