# Usage: conda activate hri && make reproduce   (or: make reproduce PY=~/miniconda3/envs/hri/bin/python)
PY ?= python
WORKERS ?= 8
RUN = $(shell $(PY) -m experiments.run_grid --split test --print-run-id 2>/dev/null)

.PHONY: reproduce llm-dev llm-test validate calibrate grid analyze sensitivity tables test lint demo study sim clean-scratch

reproduce: validate calibrate grid analyze sensitivity tables
	@echo "reproduced: results/$(RUN)"

# Recording LLM responses (only for a new model, prompt, map or case file; the recorded ones are in
# data/llm_cache/). Order: make llm-dev calibrate llm-test grid analyze sensitivity tables
llm-dev:              ## needs the LLM server: scripts/llm_local.sh
	$(PY) -m experiments.fill_llm_cache --split dev

llm-test:             ## only after calibrate has frozen the parameters and prompts
	$(PY) -m experiments.fill_llm_cache --split test

validate:
	$(PY) experiments/validate_cases.py
	sha256sum -c data/test.sha256

calibrate:            ## dev only: fit T, sweep eps/tau/delta, freeze -> data/frozen_params.yaml
	$(PY) -m experiments.calibrate

grid:                 ## test grid (refuses unless frozen params match)
	$(PY) -m experiments.run_grid --split test --workers $(WORKERS)

analyze:
	$(PY) -m experiments.analyze results/$(RUN)

sensitivity:          ## exploratory, post-hoc
	$(PY) -m experiments.sensitivity results/$(RUN)

tables:               ## report numbers -> REPORT_DRAFT.md results section
	$(PY) -m experiments.report results/$(RUN)

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check . && $(PY) -m ruff format --check .

demo:
	PY=$(PY) scripts/demo.sh

study:
	$(PY) -m study.build_study
	$(PY) -m study.make_synthetic_codes
	$(PY) -m study.analyze_study study/example_synthetic_codes.csv

sim:                  ## needs the simulator running (scripts/sim_up.sh)
	scripts/sim_run.sh
