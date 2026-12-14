#!/usr/bin/env bash
# Run the 10 fixed test cases through condition E and send the goals to Nav2 in the simulator.
# Needs scripts/sim_up.sh running in another terminal. Output: results/sim/ (label "simulation").
# Extra arguments go to experiments/run_sim.py (e.g. --baseline, --repeats 2).
set -euo pipefail
source "$(dirname "$0")/_env.sh" ros
echo "waiting for Nav2 to start (about 1 min after sim_up.sh) ..."
python - <<'PY'
import time, rclpy
rclpy.init()
node = rclpy.create_node("wait_for_nav2")
while "bt_navigator" not in node.get_node_names():
    rclpy.spin_once(node, timeout_sec=1.0)
    time.sleep(1.0)
node.destroy_node()
rclpy.shutdown()
PY
python -m experiments.run_sim "$@"
