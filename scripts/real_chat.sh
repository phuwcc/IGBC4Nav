#!/usr/bin/env bash
# Chat with a real TurtleBot 4: starts the clarify_nav ROS node (wall time, real network),
# then a terminal client (type a command, answer the questions; goals go to Nav2).
# Prerequisite: Nav2 + localization running on the robot, same ROS_DOMAIN_ID / DDS setup.
# Env:
#   CONFIG           model config YAML (default: config/real.yaml if data/real_places.yaml exists)
#   EXECUTOR_CONFIG  executor YAML (default: config/executor_real.yaml)
#   POSES            pose overlay YAML (default: data/real_poses.yaml if present, else map poses)
#   CONDITION        dialogue condition (default: E)
#   LLM_CACHE        separate response cache (default: data/llm_cache/real_live.jsonl)
set -euo pipefail
export SIM_NET="${SIM_NET:-0}"
source "$(dirname "$0")/_env.sh" ros

EXECUTOR_CONFIG="${EXECUTOR_CONFIG:-config/executor_real.yaml}"
CONDITION="${CONDITION:-E}"
LLM_CACHE="${LLM_CACHE:-data/llm_cache/real_live.jsonl}"
if [[ -z "${CONFIG+x}" ]]; then
  [[ -f data/real_places.yaml ]] && CONFIG="config/real.yaml" || CONFIG=""
fi
if [[ -z "${POSES+x}" ]]; then
  [[ -f data/real_poses.yaml ]] && POSES="data/real_poses.yaml" || POSES=""
fi
if [[ -z "${ROS_DOMAIN_ID+x}" ]]; then
  ROS_DOMAIN_ID="$(python -c "import yaml; d=yaml.safe_load(open('$EXECUTOR_CONFIG'))['executor']; print(d.get('domain_id', 0))")"
  export ROS_DOMAIN_ID
fi
LOG="/tmp/clarify_node_$$.log"
echo "[real_chat] domain=$ROS_DOMAIN_ID config=${CONFIG:-config/default.yaml} executor=$EXECUTOR_CONFIG poses=${POSES:-<from map>} condition=$CONDITION cache=$LLM_CACHE log=$LOG"

python -m clarify_nav.ros.clarify_node --ros-args -p use_sim_time:=false \
  -p "config:=$CONFIG" -p "executor_config:=$EXECUTOR_CONFIG" -p "poses:=$POSES" \
  -p "condition:=$CONDITION" -p "llm_cache:=$LLM_CACHE" \
  > "$LOG" 2>&1 &
NODE=$!
trap 'kill -TERM $NODE 2>/dev/null || true; wait $NODE 2>/dev/null || true' EXIT
python scripts/sim_chat.py
