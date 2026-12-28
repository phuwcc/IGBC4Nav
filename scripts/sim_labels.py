"""Show the place names in the simulator (started in the background by scripts/sim_up.sh).

* RViz: text markers on /place_labels (display "Place labels" in config/sim.rviz).
* Gazebo: a name plate lying flat on the floor at every place.

For people only: no node of this project reads the labels. The robot finds a place through the pose
stored in the semantic map. The plates have no collision shape and are 4 mm thick, far below the
lidar plane, so they do not change navigation.

Usage: python scripts/sim_labels.py [world] [--poses data/sim_poses.yaml]
"""

from __future__ import annotations

import argparse
import subprocess
import textwrap
import time
from pathlib import Path

import yaml

from clarify_nav.config import load_config, resolve
from clarify_nav.semantic_map import load_map

MODEL = "place_labels"
SIZE = (1.2, 0.55)  # plate in metres (free space around every pose: 0.6 m)
COLORS = {  # one colour per group of places that can be confused; the rest are grey
    "meeting_room": "#1f5fbf",
    "restroom": "#0b7a5e",
    "lab": "#7a3fb0",
    "office": "#b3481c",
    "printer_room": "#8a6a00",
}
OTHER = "#4a4f57"


def color(place_type: str) -> str:
    return COLORS.get(place_type, OTHER)


def load_labels(poses_file: str) -> list[dict]:
    """Name, colour and position of every place that has a simulator pose."""
    poses = yaml.safe_load(resolve(poses_file).read_text())["poses"]
    smap = load_map(load_config().map_path)
    return [
        {
            "id": p.id,
            "name": p.name,
            "color": color(p.type),
            "x": float(poses[p.id]["x"]),
            "y": float(poses[p.id]["y"]),
        }
        for p in smap.places
        if p.id in poses
    ]


def draw_plate(label: dict, path: Path) -> None:
    """PNG texture with the place name."""
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    w, h = 880, 400
    im = Image.new("RGB", (w, h), label["color"])
    d = ImageDraw.Draw(im)
    d.rectangle((8, 8, w - 9, h - 9), outline="white", width=8)
    text = "\n".join(textwrap.wrap(label["name"], 10, break_long_words=False))
    ttf = font_manager.findfont("DejaVu Sans:bold")
    size = 170
    while True:
        font = ImageFont.truetype(ttf, size)
        box = d.multiline_textbbox((0, 0), text, font=font, align="center")
        if (box[2] - box[0] <= w - 70 and box[3] - box[1] <= h - 60) or size <= 40:
            break
        size -= 6
    at = ((w - box[0] - box[2]) / 2, (h - box[1] - box[3]) / 2)
    d.multiline_text(at, text, font=font, fill="white", align="center")
    im.save(path)


def build_sdf(labels: list[dict], tex_dir: Path) -> str:
    """One static model; every plate is a visual without a collision shape.

    Gazebo draws the image's right side towards -y of a box, hence the 90 degree turn.
    """
    visuals = "".join(
        f"""
      <visual name="{p["id"]}">
        <pose>{p["x"]} {p["y"]} 0.010 0 0 1.5708</pose>
        <cast_shadows>false</cast_shadows>
        <geometry><box><size>{SIZE[1]} {SIZE[0]} 0.004</size></box></geometry>
        <material>
          <ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0 0 0 1</specular>
          <pbr><metal>
            <albedo_map>{tex_dir / (p["id"] + ".png")}</albedo_map>
            <metalness>0</metalness><roughness>1</roughness>
          </metal></pbr>
        </material>
      </visual>"""
        for p in labels
    )
    return (
        f'<?xml version="1.0"?>\n<sdf version="1.8">\n  <model name="{MODEL}">\n'
        f'    <static>true</static>\n    <link name="link">{visuals}\n    </link>\n'
        "  </model>\n</sdf>\n"
    )


def spawn_gazebo(sdf: Path, world: str, timeout_s: float = 300.0) -> bool:
    """Add the plates to the running world; waits for Gazebo to start."""
    cmd = ["ign", "service", "-s", f"/world/{world}/create", "--timeout", "3000"]
    cmd += ["--reqtype", "ignition.msgs.EntityFactory", "--reptype", "ignition.msgs.Boolean"]
    cmd += ["--req", f'sdf_filename: "{sdf}", name: "{MODEL}", allow_renaming: false']
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            if "data: true" in r.stdout:
                return True
        except subprocess.TimeoutExpired:
            pass
        time.sleep(3.0)
    return False


def publish_markers(labels: list[dict], frame_id: str) -> None:
    """Publish the RViz markers until the process is stopped."""
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from visualization_msgs.msg import Marker, MarkerArray

    rclpy.init()
    node = rclpy.create_node(MODEL)
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = node.create_publisher(MarkerArray, "/place_labels", qos)
    msg = MarkerArray()
    for k, p in enumerate(labels):
        rgb = [int(p["color"][i : i + 2], 16) / 255 for i in (1, 3, 5)]
        for ns, kind in (("dot", Marker.CYLINDER), ("name", Marker.TEXT_VIEW_FACING)):
            m = Marker(ns=ns, id=k, type=kind, action=Marker.ADD)
            m.header.frame_id = frame_id  # stamp 0: always drawn with the latest transform
            m.pose.position.x, m.pose.position.y = p["x"], p["y"]
            m.pose.orientation.w = 1.0
            m.color.r, m.color.g, m.color.b, m.color.a = *rgb, 1.0
            if ns == "dot":
                m.scale.x = m.scale.y = 0.2
                m.scale.z = 0.02
            else:
                words = p["name"].split()
                m.pose.position.y += 0.15 + 0.16 * len(words)
                m.pose.position.z = 0.5
                m.scale.z = 0.32  # letter height in metres
                m.text = "\n".join(words)  # one per line: RViz draws spaces far too wide
            msg.markers.append(m)
    pub.publish(msg)
    node.create_timer(5.0, lambda: pub.publish(msg))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("world", nargs="?", default="office")
    ap.add_argument("--poses", default="data/sim_poses.yaml")
    args = ap.parse_args()
    labels = load_labels(args.poses)
    if args.world != "office":  # the office has the names printed on its floor (build_office.py)
        add_plates(labels, args.world)
    frame = yaml.safe_load(resolve(args.poses).read_text())["frame_id"]
    print("[sim_labels] RViz: publishing /place_labels", flush=True)
    publish_markers(labels, frame)


def add_plates(labels: list[dict], world: str) -> None:
    """Draw the name plates and add them to the running Gazebo world."""
    out = resolve(".simlogs/labels")
    out.mkdir(parents=True, exist_ok=True)
    for p in labels:
        draw_plate(p, out / f"{p['id']}.png")
    sdf = out / "labels.sdf"
    sdf.write_text(build_sdf(labels, out))
    ok = spawn_gazebo(sdf, world)
    print(
        f"[sim_labels] Gazebo: {len(labels)} name plates" if ok else "[sim_labels] Gazebo: failed"
    )


if __name__ == "__main__":
    main()
