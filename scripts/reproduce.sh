#!/usr/bin/env bash
# All offline results from the recorded LLM responses (no LLM server needed): validate cases -> calibrate (dev) -> freeze -> test grid -> analysis ->
# sensitivity -> REPORT_DRAFT.md. Usage: scripts/reproduce.sh [workers]   (~1.5 min)
set -euo pipefail
source "$(dirname "$0")/_env.sh"
make reproduce PY=python WORKERS="${1:-8}"
