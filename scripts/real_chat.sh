#!/usr/bin/env bash
# Chat with a real TurtleBot 4: starts the clarify_nav ROS node (wall time, real network),
# then a terminal client (type a command, answer the questions; goals go to Nav2).
# Prerequisite: Nav2 + localization running on the robot, same ROS_DOMAIN_ID / DDS setup.
# Env:
#   EXECUTOR_CONFIG  executor YAML (default: config/executor_real.yaml)
#   POSES            pose overlay YAML (default: data/real_poses.yaml if present, else data/places.yaml)
#   CONDITION        dialogue condition (default: E)
set -euo pipefail
export SIM_NET="${SIM_NET:-0}"
source "$(dirname "$0")/_env.sh" ros

EXECUTOR_CONFIG="${EXECUTOR_CONFIG:-config/executor_real.yaml}"
CONDITION="${CONDITION:-E}"
if [[ -z "${POSES+x}" ]]; then
  [[ -f data/real_poses.yaml ]] && POSES="data/real_poses.yaml" || POSES=""
fi
LOG="/tmp/clarify_node_$$.log"
echo "[real_chat] executor=$EXECUTOR_CONFIG poses=${POSES:-data/places.yaml} condition=$CONDITION log=$LOG"

python -m clarify_nav.ros.clarify_node --ros-args -p use_sim_time:=false \
  -p "executor_config:=$EXECUTOR_CONFIG" -p "poses:=$POSES" -p "condition:=$CONDITION" \
  > "$LOG" 2>&1 &
NODE=$!
trap 'kill $NODE 2>/dev/null || true' EXIT
python scripts/sim_chat.py
