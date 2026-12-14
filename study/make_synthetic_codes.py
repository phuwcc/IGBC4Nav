"""Generate SYNTHETIC result codes (format demo only; not data from people).

Each synthetic participant walks the real precomputed trees with a noisy simulated answerer
(wrong 10 %, "I don't know" 10 %). Likert ratings and preference are drawn from the SAME
distribution for both conditions (no built-in effect). Every record has "synthetic": true.
Writes study/example_synthetic_codes.csv (column "result_code", like a Google Form export).
"""

from __future__ import annotations

import csv

import numpy as np

from study.common import GROUPS, HERE, assignment, encode, load_study_data

N = 16
SEED = 2026


def walk(tree: dict, target_attrs: dict, rng: np.random.Generator) -> dict:
    rec = {"answers": [], "turns": 0, "n_wrong": 0, "n_unknown": 0}
    node = tree
    while node["type"] == "ask":
        truth = target_attrs[node["attr"]]
        opts = [o["value"] for o in node["options"]]
        u = rng.random()
        if u < 0.1 or truth not in opts:
            val = None
        elif u < 0.2:
            val = rng.choice([o for o in opts if o != truth])
        else:
            val = truth
        rec["answers"].append({"attr": node["attr"], "value": val, "truth": truth})
        rec["turns"] += 1
        rec["n_unknown"] += val is None
        rec["n_wrong"] += val is not None and val != truth
        node = node["children"]["__unknown__" if val is None else val]
    rec["outcome"] = node["type"]
    rec["goal"] = node.get("goal")
    return rec


def main() -> None:
    data = load_study_data()
    rng = np.random.default_rng(SEED)
    sits = {s["id"]: s for s in data["situations"]}
    rows = []
    for k in range(N):
        code = f"synthetic-{k:02d}"
        g, b_order = assignment(code, data["b_orders"], number=k + 1)
        blocks = []
        for pos, (cond, set_) in enumerate(GROUPS[g], start=1):
            order = list(rng.permutation(data["sets"][set_]))
            srecs = []
            for i, sid in enumerate(order, start=1):
                s = sits[sid]
                tree = s["trees"]["C"] if cond == "C" else s["trees"]["B"][b_order]
                r = walk(tree, s["target_attrs"], rng)
                correct = r["goal"] == s["target"] if r["outcome"] == "goal" else None
                srecs.append(
                    {
                        "id": sid,
                        "cond": cond,
                        "set": set_,
                        "pos": i,
                        "b_order": b_order if cond == "B" else None,
                        **r,
                        "correct": correct,
                        "confirm": correct,
                        "time_ms": int(rng.lognormal(np.log(4000 + 2500 * r["turns"]), 0.3)),
                    }
                )
            blocks.append(
                {
                    "pos": pos,
                    "cond": cond,
                    "set": set_,
                    "situations": srecs,
                    "likert": {
                        k2: int(rng.integers(2, 7)) for k2 in ("annoy", "natural", "efficient")
                    },
                }
            )
        pref = str(rng.choice(["1", "2", "none"], p=[0.45, 0.45, 0.1]))
        rec = {
            "v": 1,
            "synthetic": True,
            "code": code,
            "number": k + 1,
            "group": g,
            "b_order": b_order,
            "blocks": blocks,
            "preference": pref,
            "pref_cond": "none" if pref == "none" else blocks[int(pref) - 1]["cond"],
        }
        rows.append({"timestamp": "SYNTHETIC", "result_code": encode(rec)})
    out = HERE / "example_synthetic_codes.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "result_code"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {N} SYNTHETIC codes to {out}")


if __name__ == "__main__":
    main()
