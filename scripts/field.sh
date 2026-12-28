#!/usr/bin/env bash
# Field run in the simulator: the steps of a real TurtleBot 4 deployment (see experiments/field_common.py).
#   scripts/field.sh scan       SLAM + Nav2: drive the corridors, save maps/field_office
#   scripts/field.sh teach      AMCL on the scanned map: visit every room, tag its pose
#   scripts/field.sh semantic   tags + data/places.yaml -> data/field_poses.yaml (no ROS)
#   scripts/field.sh nav        AMCL on the scanned map: run the five commands
#   scripts/field.sh all        the four steps in a row (about 2.5 hours)
# scan, teach and nav start the simulator themselves (scripts/field_up.sh) and stop it afterwards
# (scripts/sim_stop.sh: stops ALL ROS 2 processes). Env as for field_up.sh (GUI=false, NVIDIA=0).
# Output: results/field/ (label "simulation"), maps/field_office.*, data/field_poses.yaml.
set -euo pipefail
cd "$(dirname "$0")/.."
STEP="${1:?usage: scripts/field.sh scan|teach|semantic|nav|all}"
mkdir -p results/field
# one field run at a time: a second one would stop the first one's simulator (sim_stop.sh)
if [[ -z "${FIELD_LOCKED:-}" ]]; then
  exec 9>"${XDG_RUNTIME_DIR:-/tmp}/igbc4nav_field.lock"
  flock -n 9 || { echo "another scripts/field.sh is running" >&2; exit 1; }
  export FIELD_LOCKED=1
fi

with_sim() {  # with_sim <field_up mode> <step name> <python module> [args]: simulator in the background
  local mode=$1 name=$2; shift 2
  scripts/sim_stop.sh >/dev/null
  scripts/field_up.sh "$mode" "${RVIZ:-false}" > "results/field/sim_$name.log" 2>&1 9>&- &
  local sim=$!
  trap 'scripts/sim_stop.sh >/dev/null' EXIT
  set +e
  ( source scripts/_env.sh ros && python -m "$@" ) 2>&1 9>&- | tee "results/field/console_$name.log"
  local rc=${PIPESTATUS[0]}
  set -e
  kill "$sim" 2>/dev/null || true
  scripts/sim_stop.sh
  trap - EXIT
  return "$rc"
}

retry() {  # exit code 3 = Nav2 did not come up (lost DDS responses): restart the simulator once
  local rc=0
  with_sim "$@" || rc=$?
  if [[ $rc == 3 ]]; then echo "Nav2 did not start; restarting the simulator"; with_sim "$@"; return; fi
  return "$rc"
}

case "$STEP" in
  scan) rm -f data/field_poses.yaml; retry scan scan experiments.field_scan "${@:2}" ;;
  teach) retry nav teach experiments.field_teach "${@:2}" ;;
  semantic) ( source scripts/_env.sh && python -m experiments.field_semantic "${@:2}" ) ;;
  nav) retry nav nav experiments.field_nav "${@:2}" ;;
  all) "$0" scan && "$0" teach && "$0" semantic && "$0" nav ;;
  *) echo "unknown step $STEP" >&2; exit 1 ;;
esac
