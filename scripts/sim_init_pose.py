"""Initialise localization in the simulator (started in the background by scripts/sim_up.sh).

Waits until AMCL and Gazebo are up, undocks the robot and publishes the robot's ground-truth pose
as the AMCL initial pose. Until then AMCL logs "Please set the initial pose..." and Nav2 cannot
finish activating. SIMULATION ONLY: on the real robot the operator sets the pose in RViz.

Usage: python scripts/sim_init_pose.py [world] [timeout_s]
"""

from __future__ import annotations

import subprocess
import sys
import time

import rclpy

from experiments.run_sim import gazebo_pose, prepare_sim


def main() -> None:
    world = sys.argv[1] if len(sys.argv) > 1 else "office"
    deadline = time.monotonic() + (float(sys.argv[2]) if len(sys.argv) > 2 else 300.0)
    rclpy.init()
    node = rclpy.create_node("sim_init_pose_wait")
    while "amcl" not in node.get_node_names():
        if time.monotonic() > deadline:
            print("[sim_init_pose] gave up: AMCL did not start", flush=True)
            return
        rclpy.spin_once(node, timeout_sec=1.0)
    node.destroy_node()
    while True:  # Gazebo must be stepping before its ground-truth pose can be read
        try:
            gazebo_pose(world)
            break
        except (subprocess.TimeoutExpired, IndexError):
            if time.monotonic() > deadline:
                print("[sim_init_pose] gave up: no pose from Gazebo", flush=True)
                return
            time.sleep(2.0)
    notes = prepare_sim(None, world)
    print("[sim_init_pose] " + "; ".join(notes), flush=True)
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
