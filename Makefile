# Usage: conda activate hri && make reproduce   (or: make reproduce PY=~/miniconda3/envs/hri/bin/python)
PY ?= python
WORKERS ?= 8
RUN = $(shell $(PY) -m experiments.run_grid --split test --print-run-id 2>/dev/null)

.PHONY: reproduce llm-dev llm-test validate calibrate grid analyze sensitivity tables baselines report-assets report-pdf test lint demo study sim clean-scratch

reproduce: validate calibrate grid analyze sensitivity tables baselines report-assets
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

baselines:            ## post-hoc baselines (CLARA*, Ask-to-Act*, A-LLM, E-1) from cache
	$(PY) -m experiments.run_baselines grid
	$(PY) -m experiments.compare_papers

report-assets:        ## LaTeX tables and figures in report/generated/ and report/figures/
	$(PY) report/make_assets.py

report-pdf:           ## compile report/IGBC4Nav_report.pdf and refresh docs/HRI_IGBC4Nav_report.zip
	cd report && pdflatex -interaction=nonstopmode -halt-on-error -jobname=IGBC4Nav_report main.tex >/dev/null
	cd report && bibtex IGBC4Nav_report >/dev/null
	cd report && pdflatex -interaction=nonstopmode -halt-on-error -jobname=IGBC4Nav_report main.tex >/dev/null
	cd report && pdflatex -interaction=nonstopmode -halt-on-error -jobname=IGBC4Nav_report main.tex >/dev/null
	rm -f report/*.aux report/*.bbl report/*.blg report/*.log report/*.out report/*.toc report/*.fls report/*.fdb_latexmk
	rm -f docs/HRI_IGBC4Nav_report.zip
	cd report && zip -qr ../docs/HRI_IGBC4Nav_report.zip main.tex chapters figures generated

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
