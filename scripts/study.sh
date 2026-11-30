#!/usr/bin/env bash
# Online study. Usage:
#   scripts/study.sh               rebuild the B/C decision trees and open the page
#   scripts/study.sh analyze FILE  analyse the Google Form CSV export (column with "code")
#   scripts/study.sh demo          analyse SYNTHETIC codes (format demo only)
set -euo pipefail
source "$(dirname "$0")/_env.sh"
case "${1:-open}" in
  open)    python study/build_study.py && xdg-open study/web/index.html ;;
  analyze) python -m study.analyze_study "${2:?give the CSV path}" ;;
  demo)    python -m study.make_synthetic_codes && python -m study.analyze_study study/example_synthetic_codes.csv ;;
  *)       echo "usage: $0 [open | analyze FILE | demo]"; exit 2 ;;
esac
