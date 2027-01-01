"""Tag the robot's current pose as a place (manual scan on the real robot, joystick driving).

Drive the robot (SLAM or AMCL running) into a room, stop 1 m inside the door looking in, then:
    python -m experiments.field_tag dock          # once, while the robot is on its dock
    python -m experiments.field_tag pre_dock      # once, right after undocking
    python -m experiments.field_tag library       # one call per room (ids from data/places.yaml)
    python -m experiments.field_tag --list        # what is tagged, what is missing

The pose is read from TF (map -> base_link), as experiments/field_scan.py does in the simulator,
and written to results/field/tags.yaml. Afterwards save the map with
`ros2 run nav2_map_server map_saver_cli -f maps/field_office` and run `scripts/field.sh semantic`.
Add `--sim` in the simulator (sim time).
"""

from __future__ import annotations

import argparse

import yaml

from clarify_nav.config import load_config, resolve
from clarify_nav.semantic_map import load_map
from experiments.field_common import TAGS, Robot, check_real_network, ensure_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("place", nargs="?", help="place id, or dock / pre_dock")
    ap.add_argument("--config", default=None, help="model config YAML (e.g. config/real.yaml)")
    ap.add_argument("--tags", default=TAGS)
    ap.add_argument("--map", default="maps/field_office")
    ap.add_argument("--namespace", default="", help="robot namespace (e.g. /robot1)")
    ap.add_argument("--sim", action="store_true", help="use sim time")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    cfg_path = args.config
    if cfg_path is None and not args.sim and resolve("data/real_places.yaml").exists():
        cfg_path = "config/real.yaml"
    ids = [p.id for p in load_map(load_config(cfg_path).map_path).places]
    path = resolve(args.tags)
    doc = yaml.safe_load(path.read_text()) if path.exists() else None
    doc = doc or {
        "source": "manual scan: poses tagged with experiments/field_tag.py",
        "map": f"{args.map}.yaml",
        "frame_id": "map",
        "label": "simulation" if args.sim else "real",
        "tags": {},
    }
    if args.list or not args.place:
        print(f"tagged: {sorted(doc['tags'])}")
        print(f"missing: {[i for i in ids if i not in doc['tags']]}")
        print(f"dock: {doc.get('dock')}  pre_dock: {doc.get('pre_dock')}")
        return
    if args.place not in (*ids, "dock", "pre_dock"):
        raise SystemExit(f"unknown place {args.place!r}; ids: {ids}")
    if not args.sim:
        check_real_network()
    robot = Robot(use_sim_time=args.sim, name="field_tag", namespace=args.namespace)
    try:
        p = robot.pose(10.0)
    finally:
        robot.close()
    if p is None:
        raise SystemExit("no map -> base_link transform: is SLAM or AMCL running?")
    pose = {"x": round(p[0], 3), "y": round(p[1], 3), "yaw": round(p[2], 3)}
    if args.place in ("dock", "pre_dock"):
        doc[args.place] = pose
    else:
        doc["tags"][args.place] = pose
    ensure_dir(path.parent)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    print(f"{args.place}: {pose} -> {path}")


if __name__ == "__main__":
    main()
