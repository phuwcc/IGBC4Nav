#!/usr/bin/env bash
# Start the TurtleBot 4 Ignition simulator + Nav2 + localization on the project map.
# Usage: scripts/sim_up.sh [rviz=true|false] [start_clarify=true|false]
set -euo pipefail
cd "$(dirname "$0")/.."
set +u; source /opt/ros/humble/setup.bash; set -u
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
MAP="${MAP:-/opt/ros/humble/share/turtlebot4_navigation/maps/maze.yaml}"
exec ros2 launch clarify_nav/ros/launch/sim.launch.py map:="$MAP" world:="${WORLD:-maze}" \
  rviz:="${1:-true}" start_clarify:="${2:-false}"
