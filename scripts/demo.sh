#!/usr/bin/env bash
# Three demo dialogues (condition C, frozen params, fake executor): clear, ambiguous with one
# question, no-match.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
echo "== 1. clear command =="
$PY scripts/demo.py "take me to the library"
echo; echo "== 2. ambiguous command, one question =="
$PY scripts/demo.py "I need the toilet" --answers "upstairs"
echo; echo "== 3. no-match command =="
$PY scripts/demo.py "take me to the swimming pool"
