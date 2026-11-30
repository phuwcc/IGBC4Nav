#!/usr/bin/env bash
# Talk to the robot in the terminal (no ROS). Usage: scripts/chat.sh "take me to the meeting room"
set -euo pipefail
source "$(dirname "$0")/_env.sh"
python scripts/demo.py "${1:-take me to the meeting room}" --interactive
