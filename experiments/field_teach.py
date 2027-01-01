"""Field step 2: teach the places on the saved map (needs `scripts/field_up.sh nav`).

AMCL runs on the map of step 1. The robot is on its dock: the initial pose is the dock pose recorded
in step 1 (what the operator sets with "2D Pose Estimate"). It undocks and visits every room. In
each room it stops 1.05 m inside the door and tags its AMCL pose with the room id, as an operator
would with `python -m experiments.field_tag <id>`. If it cannot reach that spot it tries three
nearby ones; rooms still missing after the tour get a second visit. Then it docks. An interrupted
run resumes with the rooms not yet tagged.

    python -m experiments.field_teach [--only library cafeteria ...] [--no-dock]

Output: the tags in results/field/tags.yaml, results/field/teach_log.csv. Ground-truth columns
(gt_*) are for scoring only.
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from clarify_nav.config import resolve
from experiments.field_common import (
    TAGS,
    TOUR,
    Robot,
    as_pose,
    ensure_dir,
    leg,
    load_tags,
    save_tags,
    start_from_dock,
    tour_stops,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None, help="teach only these rooms (tour order)")
    ap.add_argument("--out", default="results/field")
    ap.add_argument("--leg-timeout", type=float, default=300.0, help="wall seconds per Nav2 goal")
    ap.add_argument("--real", action="store_true", help="not supported (sim floor-plan route)")
    ap.add_argument("--no-dock", action="store_true")
    args = ap.parse_args()
    if args.real:
        raise SystemExit(
            "refusing --real: field_teach drives room coordinates hardcoded to the simulated "
            "office floor plan. On a real robot, drive to each room and run "
            "'python -m experiments.field_tag <place_id>' (see REAL_ROBOT_TODO.md)."
        )

    out = ensure_dir(resolve(args.out))
    doc = load_tags()
    dock, pre_dock = as_pose(doc["dock"]), as_pose(doc["pre_dock"])
    order = tuple(r for r in TOUR if args.only is None or r in args.only)
    sim = not args.real
    robot = Robot(use_sim_time=sim, name="field_teach")
    t_start = time.monotonic()
    tags: dict[str, dict] = doc.get("tags") or {}
    try:
        start_from_dock(robot, dock)
        log = out / "teach_log.csv"
        rows: list[dict] = []
        if tags and log.exists():  # resuming an interrupted teach run: keep its log
            rows = pd.read_csv(log).to_dict("records")
            robot.log(f"resuming: {len(tags)} rooms already tagged")
        stops = tour_stops(order)
        pairs = list(zip(stops[::2], stops[1::2], strict=True))  # (corridor, inside) per room
        for rnd in (1, 2):  # round 2: back to the rooms that could not be tagged
            todo = [(c, i) for c, i in pairs if i.place not in tags]
            if rnd == 2 and todo:
                robot.log(f"second pass for {[i.place for _, i in todo]}")
            for corridor, inside in todo:
                leg(robot, dock, corridor, rows, tags, args.leg_timeout, sim, rnd)
                leg(robot, dock, inside, rows, tags, args.leg_timeout, sim, rnd)
                pd.DataFrame(rows).to_csv(log, index=False)
                doc["tags"] = tags
                save_tags(doc)  # after every room: a crash loses nothing
        back = "skipped"
        if not args.no_dock:
            back = robot.navigate(*pre_dock, timeout=args.leg_timeout)
            back = f"pre-dock {back}, dock {robot.dock()}"
            robot.log(back)
        doc["teach"] = {
            "tagged": len(tags),
            "missing": [r for r in order if r not in tags],
            "return": back,
            "wall_time_s": round(time.monotonic() - t_start, 1),
        }
        save_tags(doc)
        robot.log(f"{len(tags)}/{len(order)} rooms tagged -> {TAGS}")
    finally:
        robot.close()


if __name__ == "__main__":
    main()
