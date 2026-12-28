#!/usr/bin/env bash
# Finish the CLARA-style and Ask-to-Act-style baselines, then rebuild the tables of the report.
# Resumes where it stopped. The free Gemini tier allows 500 requests per day: run again the next
# day if it stops with HTTP 429.
set -euo pipefail
source "$(dirname "$0")/_env.sh"
python -u -m experiments.run_baselines record
python -m experiments.run_baselines grid
python -m experiments.compare_papers
python report/make_assets.py
