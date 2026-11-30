#!/usr/bin/env bash
# Chat with the robot in the simulator: starts the clarify_nav ROS node, then a terminal client
# (type a command, answer the questions; goals go to Nav2). Needs scripts/sim_up.sh running.
set -euo pipefail
source "$(dirname "$0")/_env.sh" ros
python -m clarify_nav.ros.clarify_node --ros-args -p use_sim_time:=true \
  -p executor_config:=config/executor_sim.yaml -p poses:=data/sim_poses.yaml \
  > /tmp/clarify_node_$$.log 2>&1 &
NODE=$!
trap 'kill $NODE 2>/dev/null || true' EXIT
python scripts/sim_chat.py
