# Clarifying Navigation Intent on TurtleBot 4

HRI course project. A user gives a short English navigation command ("take me to the meeting
room"). The map may contain several matching places. The system decides **when** to ask a
clarifying question, **what** to ask (Expected Information Gain over a Bayesian belief), and when
to stop and send a goal to Nav2. No LLM, no external API: pure Python (numpy, scipy,
scikit-learn, pandas, pyyaml, matplotlib). ROS 2 code lives only in `clarify_nav/ros/` and is
imported lazily.

**Status:** offline evaluation complete. The Nav2 integration is written, and the simulator stack
comes up and accepts goals, but in this environment **Nav2 reached 0/9 goals in simulation**
(AMCL diverged from ground truth; `BLOCKERS.md` B1.4). The sim path is integrated but not working;
**nothing has been run on a real robot** (`REAL_ROBOT_TODO.md`). Study page built; the study
analysis has only been run on **synthetic** codes.

## Hypotheses (proposal §2, translated)
- **H1** Information-Gain questioning needs fewer turns than a fixed attribute order to reach the
  same accuracy.
- **H2** A Bayesian update with an answer-noise model keeps identifying the target when answers are
  not fully correct, compared with hard candidate filtering.
- **H3** Users rate IG questioning as less annoying and more efficient than fixed-order
  questioning (small online study).

## Setup
```bash
# Miniconda is at ~/miniconda3; the project env is `hri` (Python 3.10, matches ROS 2 Humble)
conda env create -f environment.yml      # only if `hri` does not exist yet
conda activate hri
pip install -e .
pytest && ruff check .
```

## Reproduce everything (offline)
```bash
conda activate hri
make reproduce            # validate -> calibrate (dev) -> freeze -> test grid -> analyze -> tables
# or without activating:  make reproduce PY=~/miniconda3/envs/hri/bin/python
```
Steps: `experiments/validate_cases.py` (case validity + frozen test hash) →
`experiments/calibrate.py` (dev only: T, ECE/log-loss, eps/tau/delta sweep, B order;
writes `data/frozen_params.yaml`) → `experiments/run_grid.py --split test --workers N` (refuses
unless the frozen params and hashes match) → `experiments/analyze.py` → `experiments/sensitivity.py`
(exploratory) → `experiments/report.py` (fills `REPORT_TEMPLATE.md` → `REPORT_DRAFT.md`).
Same seed ⇒ byte-identical `runs.csv` (checked by `tests/test_run_grid.py`; the hash is in
`manifest.json`).

Demo: `scripts/demo.sh` (clear command, ambiguous command with one question, no-match).
Interactive: `python scripts/demo.py "take me to the meeting room" --interactive`.

## Method (fixed)
| Step | Implementation |
|---|---|
| Semantic map | `data/places.yaml`: id, name, aliases, type, floor, area, landmark, pose (24 places, 2 floors) |
| Grounding | `clarify_nav/grounding.py`: normalisation, alias dictionary, char 2–4-gram TF-IDF (max over place strings), exact-alias bonus, attribute-mention bonus; `no_match` if max s_i < min_match |
| Belief | `belief.py`: p_i = softmax(s_i / T) over the candidate set; H(p) in bits, p_max |
| Questions | `question.py`: one templated question per attribute that splits the candidates; never repeated |
| Answer model | P(a\|i,q) = 1−ε if attr_q(i)=a else ε/(\|A_q\|−1); "I don't know" leaves the belief unchanged but uses a turn |
| IG | IG(q) = H(p) − Σ_a p(a\|q) H(p(·\|a,q)), tested against brute-force mutual information |
| Decision | `policy.py::run_dialogue`: p_max ≥ τ → goal; else ask if turns < 2 and IG > δ; else goal if p_max ≥ τ_floor, otherwise unresolved |
| Conditions | A always act · B fixed order (all 24 orders; same stopping rule) · C IG + Bayes · D IG + hard filter |
| User simulator | `user_sim.py`: world noise ε_true and p_unknown, separate from the model's ε |

## Layout
```
clarify_nav/        config, semantic_map, grounding, belief, question, policy, user_sim, metrics,
                    cases, runner, nav_client (GoalExecutor: fake | sim | real), ros/ (node, launch)
config/             default.yaml, experiment.yaml (world noise grid), executor_{fake,sim,real}.yaml
data/               places.yaml, dev.json, test.json (+ test.sha256), frozen_params.yaml, sim_poses.yaml
experiments/        validate_cases, calibrate, run_grid, analyze, sensitivity, report, run_sim
scripts/            demo.sh, sim_up.sh, export_poses.py, write_cases.py (case provenance)
study/              build_study.py, web/ (static page), analyze_study.py, make_synthetic_codes.py
results/            calibration/, <run_id>/ (manifest, analysis/), sim/, study/
```

## Simulator (TurtleBot 4 Ignition + Nav2) — simulation only
```bash
# terminal 1: simulator (maze world) + AMCL on the maze map + Nav2 (started after 45 s)
scripts/sim_up.sh            # args: [rviz=true|false] [start_clarify=true|false]
# terminal 2: fixed subset of test cases through condition C, goals sent to Nav2
source /opt/ros/humble/setup.bash && conda activate hri
python -m experiments.run_sim            # -> results/sim/runs_sim.csv, rows labelled "simulation"
# interactive node: text in, questions out, answers in
python -m clarify_nav.ros.clarify_node --ros-args -p use_sim_time:=true \
    -p executor_config:=config/executor_sim.yaml -p poses:=data/sim_poses.yaml
ros2 topic echo /clarify/question &
ros2 topic pub --once /clarify/command std_msgs/String "{data: 'take me to the meeting room'}"
ros2 topic pub --once /clarify/answer  std_msgs/String "{data: 'the lift'}"
```
Sim poses in `data/sim_poses.yaml` are **auto-sampled placeholders** in free space of the maze map
(`scripts/export_poses.py auto`); record real ones with `scripts/export_poses.py clicks`
(RViz "2D Goal Pose"). The warehouse world needs Gazebo Fuel downloads, which hung here, so the
maze world is the default (`WORLD=warehouse MAP=... scripts/sim_up.sh` to switch back).

## Online study
```bash
python study/build_study.py              # precompute B/C decision trees -> study/web/data.js
xdg-open study/web/index.html            # offline page (VI default, EN toggle); no server
python -m study.analyze_study responses.csv          # Google Form CSV export with the codes
python -m study.analyze_study study/example_synthetic_codes.csv   # SYNTHETIC format demo
```
Each participant gets a 2×2 Latin-square group and one fixed attribute order for B from their code.

## Documents
`REPORT_DRAFT.md` (generated from results), `ASSUMPTIONS.md`, `BLOCKERS.md`, `REVIEW.md`
(hostile review), `REAL_ROBOT_TODO.md`, `PROGRESS.md`.
