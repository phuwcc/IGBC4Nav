"""Evaluate all conditions with the metrics of CLARA and Ask-to-Act (post hoc, offline).

    python -m experiments.compare_papers      # after run_grid and run_baselines grid

CLARA: accuracy of the first decision (clear / ambiguous / no match), AUROC of the uncertainty for
clear vs. the rest, F1 of asking (ambiguous = positive), success gain on ambiguous commands.
Ask-to-Act: accuracy, questions per episode Q/E, J = Acc - 0.02 Q/E, Ambig@5, Answerable@5,
Wasted@5, AUROC / AUPRC of the margin for ask-beneficial ambiguity. Accuracy here counts all 45
commands: right goal, or no goal for a no-match command.
Output: results/baselines/analysis/*.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from clarify_nav.baselines import margin
from clarify_nav.belief import softmax
from clarify_nav.cases import load_cases
from clarify_nav.config import apply_frozen, load_config, resolve
from clarify_nav.llm import LLMClient
from clarify_nav.metrics import paired_bootstrap
from clarify_nav.runner import Grounders
from clarify_nav.semantic_map import load_map

RUN = "results/test_0cc04f2edf157703_s20261214_n20"
OUT = "results/baselines"
LAMBDA = 0.02
ORDER = ["A", "A-LLM", "B-dev", "C", "D", "E", "E-1q", "F", "CLARA-style", "AtA-prune", "AtA-rerun"]


def load_runs() -> pd.DataFrame:
    fz = yaml.safe_load(resolve("data/frozen_params.yaml").read_text())
    a, b = pd.read_csv(resolve(RUN) / "runs.csv"), pd.read_csv(resolve(OUT) / "runs.csv")
    a["condition"] = a.condition.replace({fz["b_dev_order"]: "B-dev"})
    df = pd.concat([a, b], ignore_index=True)
    df = df[df.condition.isin(ORDER)].copy()
    df["has_t"] = df.case_type != "no_match"
    df["right"] = np.where(df.has_t, df.correct, 1 - df.acted)
    return df


def main_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (lvl, c), d in df.groupby(["eps_level", "condition"]):
        t = d[d.has_t]
        r = {"eps_level": lvl, "condition": c, "goal_acc": t.correct.mean()}
        r |= {"wrong": t.wrong.mean(), "unresolved": 1 - t.acted.mean()}
        r |= {"false_act": d[~d.has_t].acted.mean(), "acc_all": d.right.mean()}
        qe = d.turns.mean()
        rows.append({**r, "qe": qe, "J": d.right.mean() - LAMBDA * qe})
    return pd.DataFrame(rows).set_index(["eps_level", "condition"])


def paired(df: pd.DataFrame) -> pd.DataFrame:
    pairs = [("E", x) for x in ("CLARA-style", "AtA-prune", "AtA-rerun", "A-LLM", "E-1q")]
    pairs += [("E-1q", x) for x in ("CLARA-style", "AtA-prune", "AtA-rerun")]
    rows = []
    have = set(df.condition)
    for lvl in ("low", "mid", "high"):
        for x, y in pairs:
            if y not in have:
                continue
            for m in ("correct", "wrong", "turns"):
                d = df[df.eps_level == lvl]
                d = d if m == "turns" else d[d.has_t]
                v = d.groupby(["condition", "case_id"])[m].mean()
                est, lo, hi = paired_bootstrap(v[x], v[y].loc[v[x].index])
                rows.append({"eps_level": lvl, "pair": f"{x} - {y}", "metric": m, "diff": est,
                             "lo": lo, "hi": hi})  # fmt: skip
    return pd.DataFrame(rows)


def grounding() -> pd.DataFrame:
    """Initial belief of every case for both score sources."""
    fz = yaml.safe_load(resolve("data/frozen_params.yaml").read_text())
    cfg = apply_frozen(load_config(), fz)
    smap = load_map(cfg.map_path)
    g = Grounders(smap, cfg, LLMClient(cfg.llm, cache_only=True))
    rows = []
    for src in ("tfidf", "llm"):
        for c in load_cases("data/test.json"):
            r = g.ground(src, c.command)
            p = softmax(r.candidate_scores, r.T) if r.candidate_ids else np.array([0.0])
            top = r.candidate_ids[int(np.argmax(p))] if r.candidate_ids else ""
            in5 = c.target in r.candidate_ids
            rows.append({"source": src, "case_id": c.id, "case_type": c.type, "p_max": p.max(),
                         "margin": margin(p) if r.candidate_ids else 1.0, "n": len(r.candidate_ids),
                         "in5": int(in5), "ambig5": int(in5 and top != c.target),
                         "top_right": int(top == c.target)})  # fmt: skip
    return pd.DataFrame(rows)


def first_decision(d: pd.DataFrame) -> pd.Series:
    """Class shown by the first action (identical for every seed)."""
    k = d.drop_duplicates("case_id").set_index("case_id")
    asks = (k.turns > 0) | (k.status == "unresolved")
    return pd.Series(np.select([asks, k.status == "no_match"], ["ambiguous", "no_match"], "clear"),
                     index=k.index)  # fmt: skip


def clara_table(df: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    f = resolve(OUT) / "clara_initial.csv"
    init = pd.read_csv(f).set_index("case_id") if f.exists() else None
    y = g[g.source == "llm"].set_index("case_id").case_type
    unc = {s: 1 - x.set_index("case_id").p_max for s, x in g.groupby("source")}
    top = {s: x.set_index("case_id").top_right for s, x in g.groupby("source")}
    amb = y.index[y == "ambiguous"]
    spec = {
        "C": (unc["tfidf"], top["tfidf"]),
        "E": (unc["llm"], top["llm"]),
        "F": (None, None),
        "AtA-prune": (unc["llm"], top["llm"]),
        "AtA-rerun": (unc["llm"], top["llm"]),
    }
    if init is not None:
        spec["CLARA-style"] = (init.sigma, (init.top == init.target).astype(int))
    spec = {c: v for c, v in spec.items() if c in set(df.condition)}
    rows = []
    for c, (u, before) in spec.items():
        d = df[df.condition == c]
        cls = first_decision(d).loc[y.index]
        asked = cls == "ambiguous"
        mid = d[(d.eps_level == "mid") & (d.case_type == "ambiguous")].correct.mean()
        low = d[(d.eps_level == "low") & (d.case_type == "ambiguous")].correct.mean()
        r = {"condition": c, "cls_acc": (cls == y).mean()}
        r["auroc"] = roc_auc_score(y != "clear", u.loc[y.index]) if u is not None else np.nan
        r["f1_ask"] = f1_score(y == "ambiguous", asked)
        r["before"] = before.loc[amb].mean() if before is not None else np.nan
        rows.append({**r, "after_low": low, "after_mid": mid, "gap_mid": mid - r["before"]})
    return pd.DataFrame(rows).set_index("condition")


def ata_table(df: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c, s in (("C", "tfidf"), ("E", "llm"), ("AtA-prune", "llm")):
        x = g[g.source == s].set_index("case_id")
        d = df[(df.condition == c) & (df.eps_level == "mid")]
        asked = first_decision(d).loc[x.index] == "ambiguous"
        r = {"condition": c, "ambig5": x.ambig5.mean(), "asked_share": asked.mean()}
        r |= {"answerable5": x.in5[asked].mean(), "wasted5": 1 - x.in5[asked].mean()}
        r |= {"auroc": roc_auc_score(x.ambig5, -x.margin)}
        rows.append(r | {"auprc": average_precision_score(x.ambig5, -x.margin)})
    return pd.DataFrame(rows).set_index("condition")


def main() -> None:
    out = resolve(OUT) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    df, g = load_runs(), grounding()
    tables = {"main": main_table(df), "paired": paired(df), "clara": clara_table(df, g),
              "ask_to_act": ata_table(df, g), "initial_belief": g}  # fmt: skip
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", float_format="%.6f", index=t.index.names[0] is not None)
        if name != "initial_belief":
            print(f"== {name}\n{t.round(3).to_string()}")


if __name__ == "__main__":
    main()
