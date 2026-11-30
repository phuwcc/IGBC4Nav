# Usage: conda activate hri && make reproduce   (or: make reproduce PY=~/miniconda3/envs/hri/bin/python)
PY ?= python
WORKERS ?= 8
RUN = $(shell $(PY) -c "import yaml,json;from clarify_nav.config import load_config,config_hash;from dataclasses import replace;fz=yaml.safe_load(open('data/frozen_params.yaml'));c=load_config();c=replace(c,policy=replace(c.policy,**fz['policy']));e=yaml.safe_load(open('config/experiment.yaml'));print(f\"test_{config_hash(c)}_s{e['base_seed']}_n{e['n_seeds']}\")" 2>/dev/null)

.PHONY: reproduce validate calibrate grid analyze sensitivity tables test lint demo study sim clean-scratch

reproduce: validate calibrate grid analyze sensitivity tables
	@echo "reproduced: results/$(RUN)"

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
	$(PY) study/build_study.py
	$(PY) -m study.make_synthetic_codes
	$(PY) -m study.analyze_study study/example_synthetic_codes.csv

sim:                  ## needs ROS 2 Humble + TurtleBot 4 simulator running (scripts/sim_up.sh)
	bash -c "source /opt/ros/humble/setup.bash && $(PY) -m experiments.run_sim"
