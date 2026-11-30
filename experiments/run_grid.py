"""Run the experiment grid: conditions x eps_true x p_unknown x seeds over a case split.

Conditions: A, B over all 24 attribute orders, C, D (one shared dialogue loop).
Outputs results/<run_id>/{runs.csv, sweep.csv, latency.csv, manifest.json}.
runs.csv and sweep.csv are byte-identical for the same seed regardless of --workers
(latency.csv is wall-clock and therefore kept separate).

``--split test`` is refused unless data/frozen_params.yaml exists, its dev-results hash matches the
files on disk, data/dev.json and the base config are unchanged, and data/test.json matches
data/test.sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import subprocess
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from clarify_nav.cases import load_cases
from clarify_nav.config import config_hash, load_config, resolve
from clarify_nav.grounding import Grounder
from clarify_nav.policy import COND_A, COND_C, COND_D, condition_b, condition_by_name
from clarify_nav.runner import ground_all, measure_latency, run_cell
from clarify_nav.semantic_map import load_map

FLOAT_FMT = "%.6f"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_frozen(frozen_path: Path, split: str) -> dict:
    """Return frozen params; raise SystemExit if anything does not match."""
    if not frozen_path.exists():
        raise SystemExit(f"refusing --split {split}: {frozen_path} missing (run calibrate.py)")
    fz = yaml.safe_load(frozen_path.read_text())
    blob = b"".join(resolve(f).read_bytes() for f in fz["dev_results_files"])
    if hashlib.sha256(blob).hexdigest() != fz["dev_results_sha256"]:
        raise SystemExit("refusing: dev results do not match the hash in frozen_params.yaml")
    if sha256(resolve("data/dev.json")) != fz["dev_cases_sha256"]:
        raise SystemExit("refusing: data/dev.json changed after freezing")
    if config_hash(load_config()) != fz["base_config_hash"]:
        raise SystemExit("refusing: config/default.yaml changed after freezing")
    if split == "test":
        expected = resolve("data/test.sha256").read_text().split()[0]
        if sha256(resolve("data/test.json")) != expected:
            raise SystemExit("refusing: data/test.json does not match data/test.sha256")
    return fz


def git_commit() -> str:
    try:
        c = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        # untracked or modified files in code/config/data make the run "dirty"
        dirty = bool(
            subprocess.check_output(
                [
                    "git",
                    "status",
                    "--porcelain",
                    "--",
                    "clarify_nav",
                    "experiments",
                    "config",
                    "data",
                ],
                text=True,
            ).strip()
        )
        return c + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


# --------------------------------------------------------------------------- worker state
_W: dict = {}


def _init(split: str, frozen_policy: dict) -> None:
    cfg = load_config()
    cfg = replace(cfg, policy=replace(cfg.policy, **frozen_policy))
    smap = load_map(cfg.map_path)
    cases = load_cases(f"data/{split}.json")
    _W.update(
        cfg=cfg, smap=smap, cases=cases, grounded=ground_all(cases, Grounder(smap, cfg.grounding))
    )


def _job(job: dict) -> list[dict]:
    cfg, smap = _W["cfg"], _W["smap"]
    params = cfg.policy if job.get("tau") is None else replace(cfg.policy, tau=job["tau"])
    conds = [condition_by_name(n) for n in job["conditions"]]
    rows = run_cell(
        _W["cases"],
        _W["grounded"],
        conds,
        params,
        smap,
        cfg.attributes,
        job["eps_true"],
        job["p_unknown"],
        job["entropy"],
        tuple(job["spawn_key"]),
    )
    extra = {k: job[k] for k in ("eps_level", "eps_true", "p_unknown", "seed")}
    if job.get("tau") is not None:
        extra["tau"] = job["tau"]
    return [{**extra, **r} for r in rows]


def run_jobs(jobs: list[dict], split: str, policy: dict, workers: int) -> pd.DataFrame:
    if workers > 1:
        with Pool(workers, initializer=_init, initargs=(split, policy)) as pool:
            parts = pool.map(_job, jobs, chunksize=1)
    else:
        _init(split, policy)
        parts = [_job(j) for j in jobs]
    return pd.DataFrame([r for p in parts for r in p])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=None, help="override n_seeds")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--experiment", default="config/experiment.yaml")
    args = ap.parse_args()

    fz = verify_frozen(resolve("data/frozen_params.yaml"), args.split)
    exp = yaml.safe_load(resolve(args.experiment).read_text())
    n_seeds = args.seeds or exp["n_seeds"]
    base_cfg = load_config()
    cfg = replace(base_cfg, policy=replace(base_cfg.policy, **fz["policy"]))
    chash = config_hash(cfg)
    run_id = args.run_id or f"{args.split}_{chash}_s{exp['base_seed']}_n{n_seeds}"
    out = resolve("results") / run_id
    out.mkdir(parents=True, exist_ok=True)

    orders = list(itertools.permutations(cfg.attributes))
    conds = [COND_A.name, *(condition_b(o).name for o in orders), COND_C.name, COND_D.name]

    root = np.random.SeedSequence(exp["base_seed"])
    cells = [
        (lvl, e, pu, s)
        for (lvl, e), pu, s in itertools.product(
            exp["eps_true"].items(), exp["p_unknown"], range(n_seeds)
        )
    ]
    children = root.spawn(len(cells))
    jobs = [
        {
            "eps_level": lvl,
            "eps_true": e,
            "p_unknown": pu,
            "seed": s,
            "conditions": conds,
            "entropy": root.entropy,
            "spawn_key": list(ch.spawn_key),
        }
        for (lvl, e, pu, s), ch in zip(cells, children, strict=True)
    ]
    print(f"[run_grid] {run_id}: {len(jobs)} jobs x {len(conds)} conditions", flush=True)
    df = run_jobs(jobs, args.split, fz["policy"], args.workers)
    df.to_csv(out / "runs.csv", index=False, float_format=FLOAT_FMT)

    files = {"runs.csv": sha256(out / "runs.csv")}
    sweep_info = None
    if not args.no_sweep:
        sw = exp["sweep"]
        sroot = np.random.SeedSequence([exp["base_seed"], 1])
        scells = list(itertools.product(sw["taus"], range(n_seeds)))
        sch = sroot.spawn(len(scells))
        sconds = [*(condition_b(o).name for o in orders), COND_C.name, COND_D.name]
        # same user stream for every tau of a seed: spawn key depends on the seed only
        sjobs = [
            {
                "eps_level": "sweep",
                "eps_true": sw["eps_true"],
                "p_unknown": sw["p_unknown"],
                "seed": s,
                "tau": tau,
                "conditions": sconds,
                "entropy": sroot.entropy,
                "spawn_key": list(sch[s].spawn_key),
            }
            for tau, s in scells
        ]
        sdf = run_jobs(sjobs, args.split, fz["policy"], args.workers)
        sdf.to_csv(out / "sweep.csv", index=False, float_format=FLOAT_FMT)
        files["sweep.csv"] = sha256(out / "sweep.csv")
        sweep_info = {**sw, "conditions": len(sconds)}

    smap = load_map(cfg.map_path)
    cases = load_cases(f"data/{args.split}.json")
    lat = measure_latency(
        cases,
        [COND_A, condition_by_name(fz["b_dev_order"]), COND_C, COND_D],
        cfg,
        smap,
        Grounder(smap, cfg.grounding),
    )
    pd.DataFrame(lat).to_csv(out / "latency.csv", index=False, float_format=FLOAT_FMT)

    manifest = {
        "run_id": run_id,
        "split": args.split,
        "config_hash": chash,
        "config": cfg.to_dict(),
        "frozen_params": fz,
        "experiment": exp,
        "n_seeds": n_seeds,
        "base_seed": exp["base_seed"],
        "seed_method": "numpy SeedSequence(base_seed).spawn(n_cells); per case "
        "SeedSequence(entropy, spawn_key + (case_idx,)); same stream for all "
        "conditions (common random numbers)",
        "spawn_keys": {
            f"{j['eps_level']}|{j['p_unknown']}|{j['seed']}": j["spawn_key"] for j in jobs
        },
        "conditions": conds,
        "sweep": sweep_info,
        "git_commit": git_commit(),
        "test_sha256": sha256(resolve("data/test.json")) if args.split == "test" else None,
        "files_sha256": files,
        "n_rows": len(df),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "command": " ".join(sys.argv),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"[run_grid] wrote {out} ({len(df)} rows); runs.csv sha256 {files['runs.csv'][:16]}")


if __name__ == "__main__":
    main()
