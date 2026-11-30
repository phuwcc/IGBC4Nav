#!/usr/bin/env bash
# Start the TurtleBot 4 Ignition simulator (headless server) + AMCL on the project map + Nav2.
# Usage: scripts/sim_up.sh [rviz=false|true] [start_clarify=false|true]
# Env: WORLD (default maze), MAP (default turtlebot4_navigation/maps/maze.yaml), GUI=true|false
set -euo pipefail
cd "$(dirname "$0")/.."
set +u; source /opt/ros/humble/setup.bash; set -u
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
MAP="${MAP:-/opt/ros/humble/share/turtlebot4_navigation/maps/maze.yaml}"
exec ros2 launch clarify_nav/ros/launch/sim.launch.py map:="$MAP" world:="${WORLD:-maze}" \
  gui:="${GUI:-false}" rviz:="${1:-false}" start_clarify:="${2:-false}"
