#!/usr/bin/env bash
# Start the TurtleBot 4 simulator: Gazebo (with its window) + AMCL on the maze map + Nav2.
# Usage: scripts/sim_up.sh [rviz=false|true]
# Env:   GUI=false (no Gazebo window), NVIDIA=0 (no NVIDIA GPU), WORLD / MAP (other world)
set -euo pipefail
cd "$(dirname "$0")/.."
set +u; source /opt/ros/humble/setup.bash; set -u
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
# Stale Fast DDS shared-memory files from killed runs made ROS service calls hang ...
fastdds shm clean >/dev/null 2>&1 || true
# ... and use UDP-only Fast DDS: over shared memory, service responses were still lost at times
# (gz_ros2_control never received the robot description, so Gazebo stalled at start-up).
export FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/config/fastdds_udp.xml"
# On this hybrid Intel+NVIDIA laptop the GPU lidar returns a constant 0.164 m with Mesa (Intel)
# rendering, so render on the NVIDIA GPU (PRIME offload). Threaded GL optimisations off: with
# them the NVIDIA 580 driver segfaulted inside Gazebo after a few minutes.
if [[ "${NVIDIA:-auto}" != 0 ]] && command -v nvidia-smi >/dev/null 2>&1; then
  export __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia __GL_THREADED_OPTIMIZATIONS=0
fi
MAP="${MAP:-/opt/ros/humble/share/turtlebot4_navigation/maps/maze.yaml}"
# In the background: once AMCL and Gazebo are up, undock and set the AMCL initial pose
# (until then AMCL warns "Please set the initial pose..." and Nav2 cannot finish activating).
( source scripts/_env.sh ros && python scripts/sim_init_pose.py "${WORLD:-maze}" ) &
exec ros2 launch clarify_nav/ros/launch/sim.launch.py map:="$MAP" world:="${WORLD:-maze}" \
  gui:="${GUI:-true}" rviz:="${1:-false}" \
  render_engine:="${RENDER_ENGINE:-ogre2}" headless_rendering:="${HEADLESS_RENDERING:-false}"
