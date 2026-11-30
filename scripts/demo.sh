#!/usr/bin/env bash
# Three scripted dialogues (condition C, frozen params, fake executor):
# clear command, ambiguous command with one question, no-match command.
set -euo pipefail
source "$(dirname "$0")/_env.sh"
echo "== 1. clear command =="
python scripts/demo.py "take me to the library"
echo; echo "== 2. ambiguous command, one question =="
python scripts/demo.py "I need the toilet" --answers "upstairs"
echo; echo "== 3. no-match command =="
python scripts/demo.py "take me to the swimming pool"
