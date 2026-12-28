#!/usr/bin/env bash
# Stop everything the simulator scripts started and clean stale Fast DDS shared memory.
# Note: this stops ALL ROS 2 Humble processes (/opt/ros/humble/lib/...) on the machine.
set -uo pipefail
# patterns are anchored to the start of the command line so they never match a calling shell
PATTERNS=(
  '^/usr/bin/python3 /opt/ros/humble/bin/ros2 launch '
  '^ign gazebo '
  '^ruby /usr/bin/ign gazebo '
  '^/opt/ros/humble/lib/'
  '^/usr/bin/python3 /opt/ros/humble/lib/'
  '^[^ ]*python[0-9.]* -m clarify_nav\.ros\.clarify_node'
  '^[^ ]*python[0-9.]* scripts/sim_chat\.py'
  '^[^ ]*python[0-9.]* scripts/sim_labels\.py'
)
for sig in TERM KILL; do
  for p in "${PATTERNS[@]}"; do pkill "-$sig" -f "$p" 2>/dev/null; done
  sleep 3
done
set +u; source /opt/ros/humble/setup.bash; set -u
fastdds shm clean >/dev/null 2>&1 || true
left=$(for p in "${PATTERNS[@]}"; do pgrep -f "$p"; done | wc -l)
echo "simulator stopped (${left} matching processes left)"
