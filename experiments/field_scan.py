"""Field step 1: build the map with SLAM (needs `scripts/field_up.sh scan`).

The robot starts on its dock. It records the dock pose (the origin of the SLAM map), undocks, then
drives the ring corridor with Nav2 while slam_toolbox builds the map. In front of every door it
stops facing the room, so the lidar sees inside. At the end it docks and the map is saved with
`map_saver_cli`, as on the robot. The rooms are tagged in step 2 (experiments/field_teach.py), on
the saved map.

Why not tag the rooms here: in three runs that drove into every room during SLAM, the map slipped by
1.8-2.6 m after the robot left a small room (Restroom 1), and loop closure did not repair it.
Driving the corridors only, SLAM stayed within 0.05 m of the ground truth (BLOCKERS.md B0b 8).

    python -m experiments.field_scan [--no-dock]

Output: maps/field_office.{yaml,pgm}; results/field/tags.yaml (map, dock and pre-dock poses);
results/field/scan_log.csv. Ground-truth columns (gt_*) are for scoring only.
"""

from __future__ import annotations

import argparse
import subprocess
import time

import pandas as pd

from clarify_nav.config import resolve
from experiments.field_common import (
    TAGS,
    TOUR,
    Robot,
    ensure_dir,
    leg,
    pose_dict,
    save_tags,
    tour_stops,
)


def save_map(stem: str, use_sim_time: bool) -> str:
    """`ros2 run nav2_map_server map_saver_cli -f <stem>` (the step on the real robot too)."""
    cmd = ["ros2", "run", "nav2_map_server", "map_saver_cli", "-f", stem, "--ros-args"]
    cmd += ["-p", f"use_sim_time:={str(use_sim_time).lower()}", "-p", "save_map_timeout:=20.0"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    return "saved" if r.returncode == 0 else f"failed: {r.stderr.strip()[-300:]}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--map", default="maps/field_office", help="map_saver output stem")
    ap.add_argument("--out", default="results/field")
    ap.add_argument("--leg-timeout", type=float, default=300.0, help="wall seconds per Nav2 goal")
    ap.add_argument("--real", action="store_true", help="not supported (sim floor-plan route)")
    ap.add_argument("--no-dock", action="store_true")
    args = ap.parse_args()
    if args.real:
        raise SystemExit(
            "refusing --real: field_scan drives waypoints hardcoded to the simulated office "
            "floor plan. On a real robot, drive with the joystick during SLAM and run "
            "'python -m experiments.field_tag dock/pre_dock' (see REAL_ROBOT_TODO.md)."
        )

    out = ensure_dir(resolve(args.out))
    ensure_dir(resolve(args.map).parent)
    sim = not args.real
    robot = Robot(use_sim_time=sim, name="field_scan")
    t_start = time.monotonic()
    try:
        if sim:
            robot.wait_sim_clock()
        robot.wait_for("SLAM map frame (slam_toolbox)", lambda: robot.pose(1.0) is not None, 600)
        robot.wait_nav2()
        dock = robot.pose()
        robot.log(f"dock pose (map frame): {tuple(round(v, 3) for v in dock)}")
        robot.log(f"undock: {robot.undock()}")
        pre_dock = robot.pose()
        rows: list[dict] = []
        corridor_stops = tour_stops(TOUR)[::2]  # in front of each door, facing the room
        for k, stop in enumerate(corridor_stops):
            leg(robot, dock, stop, rows, {}, args.leg_timeout, sim, 1)
            robot.log(f"door {k + 1}/{len(corridor_stops)} ({TOUR[k]}): {rows[-1]['status']}")
            pd.DataFrame(rows).to_csv(out / "scan_log.csv", index=False)
        back = "skipped"
        if not args.no_dock:
            back = robot.navigate(*pre_dock, timeout=args.leg_timeout)
            back = f"pre-dock {back}, dock {robot.dock()}"
            robot.log(back)
        map_status = save_map(str(resolve(args.map)), use_sim_time=sim)
        robot.log(f"map {args.map}: {map_status}")
        save_tags(
            {
                "source": "field scan (SLAM); tags added by experiments/field_teach.py",
                "map": f"{args.map}.yaml",
                "frame_id": "map",
                "label": "real" if args.real else "simulation",
                "dock": pose_dict(dock),
                "pre_dock": pose_dict(pre_dock),
                "scan": {
                    "doors_reached": int(sum(r["status"] == "succeeded" for r in rows)),
                    "doors": len(rows),
                    "return": back,
                    "map_saved": map_status,
                    "wall_time_s": round(time.monotonic() - t_start, 1),
                },
                "tags": {},
            }
        )
        robot.log(f"scan done -> {TAGS}")
    finally:
        robot.close()


if __name__ == "__main__":
    main()
