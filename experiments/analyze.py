"""Analyse a grid run: metrics tables (CSV + LaTeX), figures (PDF + PNG), paired statistics.

CI method (printed at run time): percentile bootstrap over CASES (the paired unit), 10,000
resamples, 95% two-sided, seed 0. Per-case values are first averaged over seeds and p_unknown
levels within the noise level. McNemar: exact binomial test on discordant (case, seed, p_unknown)
dialogue pairs (pairs within a case are not independent; the bootstrap CI is the primary
inference).
B is reported as: B-dev (order selected on dev), B-best / B-worst (best / worst of the 6 orders
on THIS split by goal accuracy at that noise level, i.e. optimistic / pessimistic oracle), and
B-mean (per-case mean over the 6 orders).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from clarify_nav.config import resolve
from clarify_nav.metrics import METRICS, bootstrap_ci, mcnemar_exact, paired_bootstrap, summarize
from clarify_nav.semantic_map import load_map
from experiments import plotstyle

N_BOOT = 10_000
CI_METHOD = (
    "95% percentile bootstrap over cases (paired by case; per-case values averaged over seeds and "
    f"p_unknown levels), {N_BOOT:,} resamples, numpy default_rng(0); McNemar = exact binomial "
    "test on discordant dialogue pairs (case x seed x p_unknown; not independent within a case)."
)
EPS_ORDER = ["low", "mid", "high"]
B_LABELS = ["B-dev", "B-best", "B-worst", "B-mean"]
LLM_LABELS = ["E", "E-nocheck", "E-nolist", "F", "F-names"]
LABELS = ["A", *B_LABELS, "C", "D", *LLM_LABELS]
PAIRS = [
    ("C", "A"),
    ("C", "B-dev"),
    ("C", "B-mean"),
    ("C", "B-best"),
    ("C", "D"),
    ("E", "C"),
    ("E", "F"),
    ("E", "F-names"),
    ("E", "E-nocheck"),
    ("E", "E-nolist"),
]
PRETTY = {
    "goal_accuracy": "Acc.",
    "wrong_goal_rate": "Wrong",
    "unresolved_rate": "Unres.",
    "false_act_rate": "FalseAct(NM)",
    "turns": "Turns",
    "first_turn_res": "1st-turn",
    "candidate_recall": "Recall",
    "redundant_ask_rate": "Redund.(clear)",
}


# ----------------------------------------------------------------------------- helpers
def to_latex(df: pd.DataFrame, path: Path, caption: str, fmt: str = "{:.3f}") -> None:
    """Minimal booktabs LaTeX writer (no jinja2 dependency)."""
    cols = list(df.columns)
    lines = [
        "\\begin{table}[t]\\centering\\small",
        f"\\caption{{{caption}}}",
        "\\begin{tabular}{" + "l" * (df.index.nlevels) + "r" * len(cols) + "}",
        "\\toprule",
        " & ".join([*(n or "" for n in df.index.names), *map(str, cols)]).replace("_", "\\_")
        + " \\\\",
        "\\midrule",
    ]
    for idx, row in df.iterrows():
        idx = idx if isinstance(idx, tuple) else (idx,)
        cells = [str(i) for i in idx] + [
            fmt.format(v)
            if isinstance(v, (float, np.floating)) and not np.isnan(v)
            else ("--" if isinstance(v, float) else str(v))
            for v in row
        ]
        lines.append(" & ".join(cells).replace("_", "\\_") + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    path.write_text("\n".join(lines))


def write_table(df: pd.DataFrame, out: Path, name: str, caption: str) -> None:
    df.to_csv(out / f"{name}.csv", float_format="%.4f")
    to_latex(df, out / f"{name}.tex", caption)


def b_conditions(df: pd.DataFrame) -> list[str]:
    return sorted(c for c in df.condition.unique() if c.startswith("B:"))


def per_case(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("case_id")[col].mean()


def b_mean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of B averaged over orders, keeping (case, seed, p_unknown) structure."""
    b = df[df.condition.str.startswith("B:")]
    keys = [
        k
        for k in ("eps_level", "p_unknown", "seed", "case_id", "case_type", "tau")
        if k in b.columns
    ]
    num = ["correct", "wrong", "acted", "turns", "first_turn", "asked", "cand_recall"]
    m = b.groupby(keys, sort=False)[num].mean().reset_index()
    m["condition"] = "B-mean"
    return m


def label_frames(df: pd.DataFrame, b_dev: str) -> dict[str, dict[str, pd.DataFrame]]:
    """{eps_level: {label: rows}} with B-best/B-worst chosen per eps level by accuracy."""
    out: dict[str, dict[str, pd.DataFrame]] = {}
    bm = b_mean_frame(df)
    for lvl in EPS_ORDER:
        d = df[df.eps_level == lvl]
        bacc = (
            d[d.condition.str.startswith("B:") & (d.case_type != "no_match")]
            .groupby("condition")
            .correct.mean()
        )
        best = bacc.sort_values(ascending=False, kind="stable").index[0]
        worst = bacc.sort_values(ascending=True, kind="stable").index[0]
        out[lvl] = {
            "A": d[d.condition == "A"],
            "B-dev": d[d.condition == b_dev],
            "B-best": d[d.condition == best],
            "B-worst": d[d.condition == worst],
            "B-mean": bm[bm.eps_level == lvl],
            **{k: d[d.condition == k] for k in ("C", "D", *LLM_LABELS)},
            "_names": pd.DataFrame({"best": [best], "worst": [worst]}),
        }
    return out


def wrong_answer_flag(df: pd.DataFrame, smap) -> pd.Series:
    """1 if the simulated user gave at least one wrong (non-'?') answer in the dialogue."""
    key = df.target + "#" + df.questions.fillna("") + "#" + df.answers.fillna("")
    memo: dict[str, int] = {}
    for k in key.unique():
        t, qs, ans = k.split("#")
        if not t or not qs:
            memo[k] = 0
            continue
        pl = smap.get(t)
        memo[k] = int(
            any(
                a != "?" and a != pl.attr(q)
                for q, a in zip(qs.split("|"), ans.split("|"), strict=True)
            )
        )
    return key.map(memo)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run_dir", nargs="?", default=None)
    args = ap.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else latest_run()
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    b_dev = manifest["frozen_params"]["b_dev_order"]
    df = pd.read_csv(run_dir / "runs.csv", keep_default_na=False)
    df["cand_recall"] = pd.to_numeric(df.cand_recall)  # empty for F, which has no candidate list
    smap = load_map()
    print(f"[analyze] {run_dir.name}: {len(df):,} dialogues")
    print(f"[analyze] CI method: {CI_METHOD}")
    labels = [x for x in LABELS if x.startswith("B-") or x in set(df.condition)]
    summary: dict = {"run_id": run_dir.name, "ci_method": CI_METHOD, "b_dev": b_dev}

    frames = label_frames(df, b_dev)
    summary["b_best_worst"] = {lvl: frames[lvl]["_names"].iloc[0].to_dict() for lvl in EPS_ORDER}

    # ---- main table by noise level (pooled over p_unknown) and latency
    lat = pd.read_csv(run_dir / "latency.csv")
    rows = []
    for lvl in EPS_ORDER:
        for lab in labels:
            s = summarize(frames[lvl][lab])
            rows.append({"eps_true": lvl, "condition": lab, **{PRETTY[m]: s[m] for m in METRICS}})
    main_t = pd.DataFrame(rows).set_index(["eps_true", "condition"])
    write_table(
        main_t,
        out,
        "table_main_by_noise",
        "Metrics by world noise level (pooled over p\\_unknown, 20 seeds, 45 test cases).",
    )
    summary["main"] = {f"{i[0]}|{i[1]}": r.to_dict() for i, r in main_t.iterrows()}
    by = lat.groupby("condition", sort=False)
    lat_t = pd.DataFrame(
        {
            "code_median_ms": by.code_ms.median(),
            "llm_median_ms": by.llm_ms.median(),
            "total_median_ms": by.latency_ms.median(),
            "total_p95_ms": by.latency_ms.quantile(0.95),
        }
    )
    write_table(
        lat_t,
        out,
        "table_latency",
        "Processing time per command in ms (user answers instantly; LLM time as recorded).",
    )
    summary["latency_ms"] = lat_t.to_dict(orient="index")

    # ---- full cell table (eps x p_unknown)
    cell_rows = []
    for (lvl, pu), d in df.groupby(["eps_level", "p_unknown"], sort=False):
        for cond in ["A", b_dev, *(x for x in ("C", "D", "E", "F") if x in labels)]:
            s = summarize(d[d.condition == cond])
            cell_rows.append(
                {
                    "eps_true": lvl,
                    "p_unknown": pu,
                    "condition": "B-dev" if cond == b_dev else cond,
                    **{PRETTY[m]: s[m] for m in METRICS},
                }
            )
    cell_t = pd.DataFrame(cell_rows).set_index(["eps_true", "p_unknown", "condition"])
    write_table(cell_t, out, "table_cells", "Metrics per noise cell (eps_true x p_unknown).")

    # ---- stratified by case type
    strat = []
    for lvl in EPS_ORDER:
        for lab in labels:
            d = frames[lvl][lab]
            for ct in ("ambiguous", "clear", "no_match"):
                x = d[d.case_type == ct]
                strat.append(
                    {
                        "eps_true": lvl,
                        "condition": lab,
                        "case_type": ct,
                        "Acc.": x.correct.mean() if ct != "no_match" else np.nan,
                        "Wrong/FalseAct": x.wrong.mean(),
                        "Unres.": 1 - x.acted.mean(),
                        "Turns": x.turns.mean(),
                    }
                )
    strat_t = (
        pd.DataFrame(strat)
        .set_index(["eps_true", "case_type", "condition"])
        .sort_index(level=[0, 1], sort_remaining=False)
    )
    write_table(strat_t, out, "table_by_case_type", "Metrics stratified by case type.")
    summary["by_case_type"] = {"|".join(map(str, i)): r.to_dict() for i, r in strat_t.iterrows()}

    # ---- all B orders
    border = (
        df[df.condition.str.startswith("B:")]
        .groupby(["eps_level", "condition"])
        .apply(
            lambda d: pd.Series({PRETTY[m]: v for m, v in summarize(d).items() if m in METRICS}),
            include_groups=False,
        )
    )
    write_table(border, out, "table_b_orders", "All 6 fixed attribute orders (B).")

    # ---- paired comparisons
    comp = []
    for lvl in EPS_ORDER:
        f = frames[lvl]
        for x, y in (p for p in PAIRS if {*p} <= {*labels}):
            for metric, col, sub in (
                ("goal_accuracy", "correct", "target"),
                ("wrong_goal_rate", "wrong", "target"),
                ("turns", "turns", "all"),
            ):
                dx, dy = f[x], f[y]
                if sub == "target":
                    dx, dy = dx[dx.case_type != "no_match"], dy[dy.case_type != "no_match"]
                a, b = per_case(dx, col), per_case(dy, col)
                a, b = a.align(b, join="inner")
                d, lo, hi = paired_bootstrap(a.values, b.values, N_BOOT, seed=0)
                row = {
                    "eps_true": lvl,
                    "comparison": f"{x} - {y}",
                    "metric": metric,
                    "diff": d,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "n_cases": len(a),
                }
                if col == "correct" and y != "B-mean":
                    k = ["seed", "p_unknown", "case_id"]
                    m = dx.merge(dy, on=k, suffixes=("_x", "_y"))
                    bb, cc, p = mcnemar_exact(m.correct_x, m.correct_y)
                    row.update({"mcnemar_b": bb, "mcnemar_c": cc, "mcnemar_p": p})
                comp.append(row)
    comp_t = pd.DataFrame(comp).set_index(["eps_true", "comparison", "metric"])
    write_table(
        comp_t,
        out,
        "table_paired",
        "Paired differences (bootstrap over cases, 95\\% CI) and exact McNemar.",
    )
    summary["paired"] = {"|".join(i): r.to_dict() for i, r in comp_t.iterrows()}

    # ---- LLM behaviour
    summary["llm"] = llm_tables(run_dir, df, out)

    # ---- H2: recovery when the user gave a wrong answer
    df["user_wrong"] = wrong_answer_flag(df, smap)
    h2 = []
    for lvl in EPS_ORDER:
        for lab in (x for x in ("C", "D", "B-dev", "E", "F") if x in labels):
            cond = b_dev if lab == "B-dev" else lab
            d = df[(df.eps_level == lvl) & (df.condition == cond) & (df.case_type != "no_match")]
            w = d[d.user_wrong == 1]
            h2.append(
                {
                    "eps_true": lvl,
                    "condition": lab,
                    "n_with_wrong_answer": len(w),
                    "acc_given_wrong_answer": w.correct.mean() if len(w) else np.nan,
                    "wrong_goal_given_wrong_answer": w.wrong.mean() if len(w) else np.nan,
                    "acc_overall": d.correct.mean(),
                }
            )
    h2_t = pd.DataFrame(h2).set_index(["eps_true", "condition"])
    write_table(
        h2_t,
        out,
        "table_h2_wrong_answers",
        "Outcomes in dialogues where the simulated user gave >= 1 wrong answer.",
    )
    summary["h2"] = {"|".join(i): r.to_dict() for i, r in h2_t.iterrows()}

    # ---- tau sweep (H1)
    if (run_dir / "sweep.csv").exists():
        summary["sweep"] = sweep_analysis(run_dir, out, b_dev)

    figures(out, main_t)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(main_t.round(3).to_string())
    print(comp_t[["diff", "ci_lo", "ci_hi"]].round(3).to_string())
    print(f"[analyze] wrote {out}")


def llm_tables(run_dir: Path, df: pd.DataFrame, out: Path) -> dict:
    """Language understanding of each score source, and LLM usage per condition."""
    g = pd.read_csv(run_dir / "grounding.csv", keep_default_na=False)
    rows = []
    for src, d in g.groupby("source", sort=False):
        t, nm = d[d.case_type != "no_match"], d[d.case_type == "no_match"]
        row = {"source": src, "target in candidates": t.target_is_candidate.mean()}
        cand = t.candidates.str.split("|").map(set)
        row["candidates = annotation"] = float((cand == t.annotated.str.split("|").map(set)).mean())
        row["no-match detected"] = float((nm.status == "no_match").mean())
        used = d[d.used == "llm"]
        is_llm = src != "tfidf"
        row["label correct"] = float((used.label == used.case_type).mean()) if len(used) else np.nan
        row["first output valid"] = d.first_output_valid.mean() if is_llm else np.nan
        row["calls per command"] = d.attempts.mean() if is_llm else np.nan
        row["TF-IDF fallback"] = float((d.used == "tfidf_fallback").mean()) if is_llm else np.nan
        row["LLM median ms"] = d.latency_ms.median() if is_llm else np.nan
        rows.append(row)
    gt = pd.DataFrame(rows).set_index("source")
    write_table(gt, out, "table_grounding", "Command understanding on the test split.")
    res: dict = {"grounding": gt.to_dict(orient="index")}
    if "E" not in set(df.condition):
        return res
    use = []
    for lab in LLM_LABELS:
        d = df[df.condition == lab]
        n_req = max(int(d.llm_requests.sum()), 1)
        row = {"condition": lab, "requests per dialogue": d.llm_requests.mean()}
        row["calls per dialogue"] = d.llm_calls.mean()
        row["regeneration rate"] = float((d.llm_calls - d.llm_requests).sum() / n_req)
        use.append({**row, "LLM failed": d.llm_failed.mean()})
    ut = pd.DataFrame(use).set_index("condition")
    write_table(ut, out, "table_llm_usage", "LLM calls per dialogue, all noise levels.")
    f = df[df.condition == "F"]
    asked = f.questions[f.questions != ""].str.split("|").explode()
    attrs = asked.value_counts(normalize=True).to_dict()
    return {**res, "usage": ut.to_dict(orient="index"), "f_question_attributes": attrs}


def sweep_analysis(run_dir: Path, out: Path, b_dev: str) -> dict:
    sw = pd.read_csv(run_dir / "sweep.csv", keep_default_na=False)
    bm = b_mean_frame(sw)
    target = sw.case_type != "no_match"
    curves = []
    groups = {
        "C": sw[sw.condition == "C"],
        "D": sw[sw.condition == "D"],
        **({"E": sw[sw.condition == "E"]} if "E" in set(sw.condition) else {}),
        "B-dev": sw[sw.condition == b_dev],
        "B-mean": bm,
    }
    for b in b_conditions(sw):
        groups[b] = sw[sw.condition == b]
    for lab, d in groups.items():
        for tau, dt in d.groupby("tau"):
            acc_case = per_case(dt[dt.case_type != "no_match"], "correct")
            turns_case = per_case(dt, "turns")
            row = {"condition": lab, "tau": tau, "acc": acc_case.mean(), "turns": turns_case.mean()}
            if not lab.startswith("B:"):
                _, row["acc_lo"], row["acc_hi"] = bootstrap_ci(acc_case.values, N_BOOT, seed=0)
                _, row["turns_lo"], row["turns_hi"] = bootstrap_ci(
                    turns_case.values, N_BOOT, seed=0
                )
            curves.append(row)
    cur = pd.DataFrame(curves)
    cur.to_csv(out / "sweep_curves.csv", index=False, float_format="%.4f")
    del target

    # turns needed to reach a given accuracy (linear interpolation along each tau curve)
    def turns_at(lab: str, acc: float) -> float:
        c = cur[cur.condition == lab].sort_values("turns")
        ok = c[c.acc >= acc - 1e-9]
        return float(ok.turns.min()) if len(ok) else float("nan")

    accs = sorted(set(np.round(cur[cur.condition == "C"].acc.values, 3)))
    matched = [
        {
            "accuracy_level": a,
            "turns_C": turns_at("C", a),
            "turns_B-dev": turns_at("B-dev", a),
            "turns_B-mean": turns_at("B-mean", a),
            "turns_B-best-order": min(turns_at(b, a) for b in b_conditions(sw)),
        }
        for a in accs
    ]
    mt = pd.DataFrame(matched).set_index("accuracy_level")
    write_table(
        mt,
        out,
        "table_h1_turns_at_matched_accuracy",
        "Minimum mean turns (over the tau sweep) needed to reach each accuracy level.",
    )
    plot_sweep(cur, out)
    return {
        "curves": cur.to_dict(orient="records"),
        "matched": {str(k): v for k, v in mt.to_dict(orient="index").items()},
    }


def plot_sweep(cur: pd.DataFrame, out: Path) -> None:
    plotstyle.setup()
    plt = plotstyle.plt
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for b in (c for c in cur.condition.unique() if c.startswith("B:")):
        c = cur[cur.condition == b].sort_values("tau")
        ax.plot(c.turns, c.acc, color=plotstyle.COLORS["B"], lw=0.6, alpha=0.25)
    for lab, col, ls in (
        ("B-mean", plotstyle.COLORS["B"], "--"),
        ("B-dev", plotstyle.COLORS["B"], "-"),
        ("D", plotstyle.COLORS["D"], "-"),
        ("E", plotstyle.COLORS["E"], "-"),
        ("C", plotstyle.COLORS["C"], "-"),
    ):
        c = cur[cur.condition == lab].sort_values("tau")
        if c.empty:
            continue
        ax.fill_between(c.turns, c.acc_lo, c.acc_hi, color=col, alpha=0.15, lw=0)
        mk, ms = ("s", 6) if lab == "B-dev" else ("o", 3)
        ax.plot(
            c.turns,
            c.acc,
            color=col,
            ls=ls,
            marker=mk,
            ms=ms,
            mfc="none" if lab == "B-dev" else col,
            label=lab,
        )
    ax.set_xlabel("mean clarification turns per command")
    ax.set_ylabel("goal accuracy (cases with a target)")
    ax.set_title(
        "tau sweep, eps_true=0.1, p_unknown=0.1 (bands: 95% bootstrap CI)", loc="left", fontsize=8
    )
    ax.legend(fontsize=7, loc="lower right")
    ax.text(
        0.01,
        0.01,
        "thin lines: each of the 6 fixed orders",
        transform=ax.transAxes,
        fontsize=6,
        color=plotstyle.TEXT2,
    )
    plotstyle.save(fig, out / "fig_tau_sweep")


def figures(out: Path, main_t: pd.DataFrame) -> None:
    plotstyle.setup()
    plt = plotstyle.plt
    present = set(main_t.index.get_level_values("condition"))
    labs = [x for x in ("A", "B-dev", "B-mean", "C", "D", "E", "F") if x in present]
    cols = [plotstyle.COLORS[k[0]] for k in labs]
    hatches = ["//" if x == "B-mean" else "" for x in labs]
    for metric, fname, ylab in (
        ("Acc.", "fig_accuracy_by_noise", "goal accuracy"),
        ("Wrong", "fig_wrong_by_noise", "wrong-goal rate"),
        ("Turns", "fig_turns_by_noise", "mean clarification turns"),
    ):
        fig, ax = plt.subplots(figsize=(6.4, 2.8))
        w = 0.12
        x = np.arange(len(EPS_ORDER))
        for k, (lab, col, h) in enumerate(zip(labs, cols, hatches, strict=True)):
            vals = [main_t.loc[(lvl, lab), metric] for lvl in EPS_ORDER]
            ax.bar(
                x + (k - 3) * w,
                vals,
                w * 0.9,
                color=col,
                hatch=h,
                edgecolor="white",
                lw=0.5,
                label=lab,
            )
        ax.set_xticks(x, [f"eps_true {v}" for v in ("0.0", "0.1", "0.2")])
        ax.set_ylabel(ylab)
        ax.legend(fontsize=7, ncol=7, loc="upper center", bbox_to_anchor=(0.5, 1.18))
        plotstyle.save(fig, out / fname)


def latest_run() -> Path:
    runs = sorted(
        (p for p in resolve("results").glob("test_*") if (p / "runs.csv").exists()),
        key=lambda p: p.stat().st_mtime,
    )
    if not runs:
        raise SystemExit("no test run found in results/")
    return runs[-1]


if __name__ == "__main__":
    main()
