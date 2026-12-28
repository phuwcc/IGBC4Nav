"""Fill REPORT_TEMPLATE.md with numbers read from results/ artifacts -> REPORT_DRAFT.md.

Placeholders: {{key}} or {{key:.3f}} (format spec) and {{table:NAME}} (markdown table).
Every number in the report therefore comes from a file under results/ (listed in the report).
Unknown keys make the script fail, so no placeholder can silently stay unfilled.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import yaml

from clarify_nav.config import resolve
from experiments.analyze import latest_run


def md_table(df: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    df = df.reset_index()
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for v in r.values:
            if isinstance(v, float):
                cells.append("–" if pd.isna(v) else fmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def build(run_dir: Path) -> tuple[dict, dict]:
    an = run_dir / "analysis"
    s = json.loads((an / "summary.json").read_text())
    cal = json.loads(resolve("results/calibration/calibration.json").read_text())
    man = json.loads((run_dir / "manifest.json").read_text())
    v: dict = {
        "run_id": run_dir.name,
        "git_commit": man["git_commit"],
        "n_rows": man["n_rows"],
        "n_seeds": man["n_seeds"],
        "runs_sha": man["files_sha256"]["runs.csv"][:16],
        "test_sha": (man["test_sha256"] or "")[:16],
        "ci_method": s["ci_method"],
        "b_dev": s["b_dev"],
    }
    for src in ("tfidf", "llm"):
        if src not in cal:
            continue
        for k in ("raw_T1", "default_T", "fitted_T"):
            for m in ("T", "log_loss", "ece15"):
                v[f"cal.{src}.{k}.{m}"] = cal[src][k][m]
        for m in ("T", "min_match", "n_cases_logloss", "n_cases_ece", "T_at_bound"):
            v[f"cal.{src}.{m}"] = cal[src][m]
    for k, val in cal["selected"].items():
        v[f"sel.{k}"] = val
    v["llm_model"] = cal["llm_model"]
    runs = pd.read_csv(
        run_dir / "runs.csv",
        usecols=["condition", "case_id", "case_type", "cand_recall"],
        keep_default_na=False,
    )
    c = runs[(runs.condition == "C") & (runs.case_type != "no_match")]
    # keep_default_na=False reads cand_recall as text: "0.000000" == 0 is False
    per_case = c.cand_recall.astype(float).groupby(c.case_id).max()
    v["n_target_cases"] = len(per_case)
    v["n_recall_miss"] = int((per_case == 0).sum())
    for key, row in s["main"].items():
        lvl, cond = key.split("|")
        for m, x in row.items():
            v[f"main.{lvl}.{cond}.{m}"] = x
    for key, row in s["paired"].items():
        lvl, comp, metric = key.split("|")
        comp = comp.replace(" ", "")
        for m, x in row.items():
            v[f"paired.{lvl}.{comp}.{metric}.{m}"] = x
    for key, row in s["by_case_type"].items():
        lvl, ct, cond = key.split("|")
        for m, x in row.items():
            v[f"ct.{lvl}.{ct}.{cond}.{m}"] = x
    for key, row in s["h2"].items():
        lvl, cond = key.split("|")
        for m, x in row.items():
            v[f"h2.{lvl}.{cond}.{m}"] = x
    for lvl, d in s["b_best_worst"].items():
        v[f"bbest.{lvl}"] = d["best"]
        v[f"bworst.{lvl}"] = d["worst"]
    for cond, d in s["latency_ms"].items():
        c = "B-dev" if cond.startswith("B:") else cond
        for m, x in d.items():
            v[f"lat.{c}.{m}"] = x
    sens = pd.read_csv(an / "table_sensitivity_exploratory.csv")
    for _, r in sens.iterrows():
        for m in ("Acc.", "Wrong", "Unres.", "Turns"):
            v[f"sens.{r.eps_true}.{r.model_eps}.{r.tau}.{r.condition}.{m}"] = r[m]
    sim = resolve("results/sim/manifest_runs_sim.json")
    if sim.exists():
        sm = json.loads(sim.read_text())
        v["sim.status"] = "run in this environment (TurtleBot 4 Ignition simulator)"
        for k, x in sm["summary"].items():
            v[f"sim.{k}"] = x
        v["sim.condition"], v["sim.repeats"] = sm["condition"], sm["repeats"]
    else:
        v["sim.status"] = "NOT run in this environment (see BLOCKERS.md)"
    fz = yaml.safe_load(resolve("data/frozen_params.yaml").read_text())
    v["dev_hash"] = fz["dev_results_sha256"][:16]

    main = pd.read_csv(an / "table_main_by_noise.csv").set_index(["eps_true", "condition"])
    paired = pd.read_csv(an / "table_paired.csv")
    paired = paired[["eps_true", "comparison", "metric", "diff", "ci_lo", "ci_hi", "mcnemar_p"]]
    strat = pd.read_csv(an / "table_by_case_type.csv")
    strat = (
        strat[(strat.eps_true == "mid")]
        .drop(columns="eps_true")
        .set_index(["case_type", "condition"])
    )
    tables = {
        "main": md_table(main),
        "paired": md_table(paired.set_index(["eps_true", "comparison", "metric"]), "{:+.3f}"),
        "by_case_type_mid": md_table(strat),
        "h1": md_table(
            pd.read_csv(an / "table_h1_turns_at_matched_accuracy.csv").set_index("accuracy_level")
        ),
        "h2": md_table(
            pd.read_csv(an / "table_h2_wrong_answers.csv").set_index(["eps_true", "condition"])
        ),
        "grounding": md_table(pd.read_csv(an / "table_grounding.csv").set_index("source")),
        "sens_mid": md_table(
            sens[sens.eps_true == "mid"]
            .drop(columns="eps_true")
            .set_index(["model_eps", "tau", "condition"])
        ),
        "latency": md_table(pd.read_csv(an / "table_latency.csv").set_index("condition")),
    }
    usage = an / "table_llm_usage.csv"
    if usage.exists():
        tables["llm_usage"] = md_table(pd.read_csv(usage).set_index("condition"))
    base = resolve("results/sim/baseline.csv")
    if base.exists():
        tables["sim_baseline"] = md_table(pd.read_csv(base).set_index("goal_id"), "{:.1f}")
    if sim.exists():
        sdf = pd.read_csv(resolve("results/sim/runs_sim.csv"))
        tables["sim"] = md_table(
            sdf[
                [
                    "run",
                    "case_id",
                    "case_type",
                    "status",
                    "goal_id",
                    "correct",
                    "turns",
                    "nav_status",
                    "nav_duration_s",
                    "nav_error",
                ]
            ].set_index("case_id"),
            "{:.2f}",
        )
    else:
        tables["sim"] = "_No simulator rows: the simulator run did not complete here._"
    return v, tables


def select_sections(template: str, recorded: bool) -> str:
    """Keep the [[if llm]] or the [[if no-llm]] blocks, depending on recorded LLM responses."""
    for tag, keep in (("llm", recorded), ("no-llm", not recorded)):
        pat = rf"\[\[if {tag}\]\]\n(.*?)\[\[end\]\]\n"
        template = re.sub(pat, r"\1" if keep else "", template, flags=re.S)
    return template


def fill(template: str, v: dict, tables: dict) -> str:
    def rep(m: re.Match) -> str:
        key, _, spec = m.group(1).partition(":")
        if key == "table":
            return tables[spec]
        if key not in v:
            raise KeyError(f"unknown report key {key!r}")
        x = v[key]
        return format(x, spec) if spec else str(x)

    return re.sub(r"\{\{([^}]+)\}\}", rep, template)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", nargs="?", default=None)
    ap.add_argument("--template", default="REPORT_TEMPLATE.md")
    ap.add_argument("--out", default="REPORT_DRAFT.md")
    ap.add_argument("--keys", action="store_true", help="print available keys")
    args = ap.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else latest_run()
    v, tables = build(run_dir)
    if args.keys:
        for k in sorted(v):
            print(k, "=", v[k])
        return
    template = select_sections(resolve(args.template).read_text(), "main.mid.E.Acc." in v)
    text = fill(template, v, tables)
    text = re.sub(r"\A<!--.*?-->\s*", "", text, flags=re.S)  # drop the template's header comment
    resolve(args.out).write_text(text)
    print(f"wrote {args.out} from {run_dir}")


if __name__ == "__main__":
    main()
