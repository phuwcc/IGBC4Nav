#!/usr/bin/env bash
# "Field" simulator: the steps of a real TurtleBot 4 deployment, in the office world.
#   scripts/field_up.sh scan [rviz]   SLAM (slam_toolbox) + Nav2, no map file: for scripts/field.sh scan
#   scripts/field_up.sh nav  [rviz]   AMCL on the map the robot scanned (maps/field_office.yaml) + Nav2
# Unlike scripts/sim_up.sh, nothing here reads the Gazebo ground truth: the initial pose is the dock
# pose recorded during the scan, set by experiments/field_nav.py (on the robot: "2D Pose Estimate").
# Env: GUI=false (no Gazebo window), NVIDIA=0 (no NVIDIA GPU), FIELD_MAP (other scanned map),
#      NAV2_PARAMS (default config/nav2_field.yaml: stock TurtleBot 4 + wider inflation).
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:?usage: scripts/field_up.sh scan|nav [rviz=false|true]}"
set +u; source /opt/ros/humble/setup.bash; set -u
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
fastdds shm clean >/dev/null 2>&1 || true
export FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/config/fastdds_udp.xml" IGN_IP=127.0.0.1
if [[ "${NVIDIA:-auto}" != 0 ]] && command -v nvidia-smi >/dev/null 2>&1; then
  export __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia __GL_THREADED_OPTIMIZATIONS=0
fi
if [[ ! -f sim_world/mesh/office.obj ]]; then
  ( source scripts/_env.sh && python scripts/build_office.py --models && python scripts/build_office.py )
fi
case "$MODE" in
  scan) ARGS=(mode:=slam) ;;
  nav)
    MAP="${FIELD_MAP:-$PWD/maps/field_office.yaml}"
    [[ -f "$MAP" ]] || { echo "no scanned map $MAP: run scripts/field.sh scan first" >&2; exit 1; }
    ARGS=(mode:=localization map:="$MAP")
    # place names at the SCANNED poses (for people watching; the robot does not read them)
    if [[ -f data/field_poses.yaml ]]; then
      ( source scripts/_env.sh ros && exec python scripts/sim_labels.py office --poses data/field_poses.yaml ) &
    fi
    ;;
  *) echo "unknown mode $MODE (scan | nav)" >&2; exit 1 ;;
esac
exec ros2 launch clarify_nav/ros/launch/sim.launch.py world:=office "${ARGS[@]}" \
  nav2_params:="${NAV2_PARAMS:-$PWD/config/nav2_field.yaml}" \
  gui:="${GUI:-true}" rviz:="${2:-false}" \
  render_engine:="${RENDER_ENGINE:-ogre2}" headless_rendering:="${HEADLESS_RENDERING:-false}"
