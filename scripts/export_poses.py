"""Record semantic-map poses in the Nav2 map frame.

Mode 1 (real workflow): click "2D Goal Pose" in RViz once per place; each /goal_pose message is
assigned to the next place id in data/places.yaml order and written to the output YAML.
    python scripts/export_poses.py clicks --out data/sim_poses.yaml [--ids library cafeteria ...]

Mode 2 (PLACEHOLDER, used only so the simulator run has reachable goals): sample one pose per
place from free space of a Nav2 map (clearance >= 0.6 m, connected to the spawn point,
within --radius of spawn, farthest-point spread, deterministic).
These are NOT the places' real locations.
    python scripts/export_poses.py auto --map /opt/ros/.../warehouse.yaml --out data/sim_poses.yaml

Output format: {source: ..., frame_id: map, poses: {place_id: {x, y, yaw}}}; load it with
clarify_nav.semantic_map.load_pose_overlay or pass it to run_sim.py / the node (`poses`).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import yaml

from clarify_nav.config import load_config
from clarify_nav.nav_client import action_topic
from clarify_nav.semantic_map import load_map


def write(out: Path, poses: dict, source: str) -> None:
    out.write_text(
        yaml.safe_dump({"source": source, "frame_id": "map", "poses": poses}, sort_keys=False)
    )
    print(f"wrote {len(poses)} poses to {out}")


def auto(
    map_yaml: Path, out: Path, clearance: float, spawn: tuple[float, float], radius: float
) -> None:
    from PIL import Image
    from scipy import ndimage

    meta = yaml.safe_load(map_yaml.read_text())
    img = np.array(Image.open(map_yaml.parent / meta["image"]))
    res = float(meta["resolution"])
    ox, oy = meta["origin"][:2]
    free = img >= 250  # trinary map: 254 free, 0 occupied, 205 unknown
    dist = ndimage.distance_transform_edt(free) * res
    ok = dist >= clearance
    lab, _ = ndimage.label(ok)
    h = img.shape[0]

    def to_px(x: float, y: float) -> tuple[int, int]:
        return h - 1 - int((y - oy) / res), int((x - ox) / res)

    r, c = to_px(*spawn)
    comp = lab[r, c]
    if comp == 0:  # spawn itself too close to obstacles: take the largest component
        comp = np.bincount(lab.ravel())[1:].argmax() + 1
    rows, cols = np.nonzero(lab == comp)
    pts = np.stack([ox + cols * res, oy + (h - 1 - rows) * res], axis=1)
    pts = pts[np.linalg.norm(pts - np.array(spawn), axis=1) <= radius]
    pts = pts[:: max(1, len(pts) // 20000)]
    smap = load_map()
    chosen = [np.array(spawn)]
    poses = {}
    for p in smap.places:
        d = np.min(np.linalg.norm(pts[:, None, :] - np.array(chosen)[None], axis=2), axis=1)
        k = int(np.argmax(d))
        x, y = pts[k]
        chosen.append(pts[k])
        yaw = math.atan2(spawn[1] - y, spawn[0] - x)
        poses[p.id] = {"x": round(float(x), 3), "y": round(float(y), 3), "yaw": round(yaw, 3)}
    write(
        out,
        poses,
        f"auto-sampled PLACEHOLDER from {map_yaml} (clearance {clearance} m, radius {radius} m)",
    )


def clicks(out: Path, ids: list[str], namespace: str = "") -> None:
    import rclpy
    from geometry_msgs.msg import PoseStamped

    rclpy.init()
    node = rclpy.create_node("export_poses")
    poses: dict = {}
    todo = list(ids)
    topic = action_topic(namespace, "goal_pose")
    if not topic.startswith("/"):
        topic = f"/{topic}"
    print(f"Listening on {topic}. Click '2D Goal Pose' in RViz for: {todo[0]}")

    def cb(msg: PoseStamped) -> None:
        pid = todo.pop(0)
        q = msg.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        poses[pid] = {
            "x": round(msg.pose.position.x, 3),
            "y": round(msg.pose.position.y, 3),
            "yaw": round(yaw, 3),
        }
        print(f"  {pid}: {poses[pid]}")
        write(out, poses, f"recorded from RViz {topic} clicks")
        if todo:
            print(f"Next: {todo[0]}")

    node.create_subscription(PoseStamped, topic, cb, 10)
    while todo and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.2)
    node.destroy_node()
    rclpy.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("auto")
    a.add_argument("--map", required=True, type=Path)
    a.add_argument("--out", default=Path("data/sim_poses.yaml"), type=Path)
    a.add_argument("--clearance", type=float, default=0.6)
    a.add_argument("--spawn", type=float, nargs=2, default=(0.0, 0.0))
    a.add_argument("--radius", type=float, default=8.0, help="max distance from spawn (m)")
    c = sub.add_parser("clicks")
    c.add_argument("--out", default=Path("data/sim_poses.yaml"), type=Path)
    c.add_argument("--config", default=None, help="model config YAML (e.g. config/real.yaml)")
    c.add_argument("--namespace", default="", help="robot namespace (e.g. /robot1)")
    c.add_argument("--ids", nargs="*", default=None)
    args = ap.parse_args()
    if args.mode == "auto":
        auto(args.map, args.out, args.clearance, tuple(args.spawn), args.radius)
    else:
        smap = load_map(load_config(args.config).map_path) if args.config else load_map()
        clicks(args.out, args.ids or list(smap.ids), args.namespace)


if __name__ == "__main__":
    main()
