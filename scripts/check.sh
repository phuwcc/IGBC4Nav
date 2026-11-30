#!/usr/bin/env bash
# Unit tests + lint.
set -euo pipefail
source "$(dirname "$0")/_env.sh"
pytest -q -p no:warnings
ruff check .
ruff format --check .
echo ALL-OK
