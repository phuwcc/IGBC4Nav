"""Precompute B and C decision trees for the online study (same code as the experiments).

Situations: 12 DEV ambiguous cases (never test cases) whose grounding keeps >= 2 candidates
including the target, ranked by how many of the 24 fixed orders give a tree different from C
(situations where every order asks exactly what C asks offer no contrast); ties by case id.
This selection rule is reported in the study write-up. The 12 are split into two sets of 6
balanced by ambiguity group (alternating assignment after sorting by group).
B: by default every participant gets ONE fixed attribute order drawn from the 24 permutations
by their participant code (B represents "a fixed order", like B-mean offline); trees for all 24
orders are precomputed. ``--b-order B:...`` pins a single order (e.g. the dev-selected one).
Both conditions use the frozen (dev-tuned) parameters.

Writes study/web/data.js (window.STUDY = {...}) and study/situations.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from clarify_nav.cases import load_cases
from clarify_nav.config import load_config
from clarify_nav.grounding import Grounder, GroundingResult
from clarify_nav.policy import COND_C, Condition, condition_b, condition_by_name, run_dialogue
from clarify_nav.semantic_map import SemanticMap, load_map
from clarify_nav.user_sim import ScriptedUser

HERE = Path(__file__).resolve().parent
UNKNOWN_KEY = "__unknown__"
N_SITUATIONS = 12


def explore(g: GroundingResult, cond: Condition, cfg, smap: SemanticMap, prefix=()) -> dict:
    """Full decision tree over all answer sequences (incl. "I don't know")."""
    user = ScriptedUser(list(prefix))
    try:
        res = run_dialogue(g, cond, cfg.policy, smap, user, cfg.attributes)
    except IndexError:
        q = user.asked[-1]
        q_vi = __import__("clarify_nav.question", fromlist=["make_question"]).make_question(
            q.attr, q.options, smap, "vi"
        )
        children = {o: explore(g, cond, cfg, smap, (*prefix, o)) for o in q.options}
        children[UNKNOWN_KEY] = explore(g, cond, cfg, smap, (*prefix, None))
        return {
            "type": "ask",
            "attr": q.attr,
            "text_en": q.text,
            "text_vi": q_vi.text,
            "options": [
                {"value": o, "en": smap.label(q.attr, o, "en"), "vi": smap.label(q.attr, o, "vi")}
                for o in q.options
            ],
            "children": children,
        }
    if res.status == "goal":
        p = smap.get(res.goal_id)
        return {
            "type": "goal",
            "goal": p.id,
            "en": p.name,
            "vi": smap.label("type", p.type, "vi") + f" ({p.name})",
        }
    return {"type": res.status}


def group_of(case) -> str:
    return case.target.split("_")[0] if case.target else "none"


def main() -> None:
    import argparse
    import itertools

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--b-order", default=None, help="pin one B order, e.g. B:floor-type-area-landmark"
    )
    args = ap.parse_args()
    cfg = load_config(frozen=True)
    fz = __import__("yaml").safe_load((HERE.parent / "data/frozen_params.yaml").read_text())
    orders = (
        [condition_by_name(args.b_order)]
        if args.b_order
        else [condition_b(o) for o in itertools.permutations(cfg.attributes)]
    )
    smap = load_map(cfg.map_path)
    grounder = Grounder(smap, cfg.grounding)
    pool = []
    for c in load_cases("data/dev.json"):
        if c.type != "ambiguous":
            continue
        g = grounder.ground(c.command)
        if g.status != "ok" or len(g.candidate_ids) < 2 or c.target not in g.candidate_ids:
            continue
        tc = explore(g, COND_C, cfg, smap)
        tb = {b.name: explore(g, b, cfg, smap) for b in orders}
        pool.append((sum(t != tc for t in tb.values()), c, tb, tc))
    pool.sort(key=lambda t: (-t[0], t[1].id))  # most contrast first, then by id
    chosen = sorted(pool[:N_SITUATIONS], key=lambda t: (group_of(t[1]), t[1].id))
    sets = {"S1": [], "S2": []}
    for k, (_, c, _tb, _tc) in enumerate(chosen):
        sets["S1" if k % 2 == 0 else "S2"].append(c.id)
    situations = []
    for differ, c, tb, tc in chosen:
        t = smap.get(c.target)
        situations.append(
            {
                "id": c.id,
                "set": "S1" if c.id in sets["S1"] else "S2",
                "command": c.command,
                "target": c.target,
                "target_en": t.name,
                "target_vi": smap.label("type", t.type, "vi") + f" ({t.name})",
                "target_attrs": {a: t.attr(a) for a in cfg.attributes},
                "n_orders_differ": differ,
                "trees": {"B": tb, "C": tc},
            }
        )
    places = [
        {
            "id": p.id,
            "name": p.name,
            "floor": p.floor,
            "area": p.area,
            "landmark": p.landmark,
            "type": p.type,
        }
        for p in smap.places
    ]
    data = {
        "version": 1,
        "b_orders": [b.name for b in orders],
        "b_dev_order": fz["b_dev_order"],
        "params": fz["policy"],
        "sets": sets,
        "situations": situations,
        "places": places,
        "map_note": "Floor map is a PLACEHOLDER drawn from placeholder poses.",
    }
    (HERE / "web" / "data.js").write_text(
        "// generated by study/build_study.py - do not edit\nwindow.STUDY = "
        + json.dumps(data, ensure_ascii=False, indent=1)
        + ";\n"
    )
    (HERE / "situations.json").write_text(
        json.dumps(
            [
                {k: s[k] for k in ("id", "set", "command", "target", "n_orders_differ")}
                for s in situations
            ],
            indent=1,
        )
        + "\n"
    )
    diffs = [s["n_orders_differ"] for s in situations]
    print(
        f"{len(situations)} situations; #orders (of {len(orders)}) whose tree differs from C "
        f"per situation: {diffs}; pool size {len(pool)}; sets {sets}"
    )


if __name__ == "__main__":
    main()
