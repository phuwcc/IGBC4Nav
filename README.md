# Clarifying Navigation Intent on TurtleBot 4

HRI course project. A user gives a short English navigation command ("take me to the meeting
room"). The map may contain several matching places. The system decides **when** to ask a
clarifying question, **what** to ask (Expected Information Gain over a Bayesian belief), and when
to stop and send a goal to Nav2. No LLM and no external API: pure Python. ROS 2 code lives only in
`clarify_nav/ros/`.

**Status:** offline evaluation complete. In the TurtleBot 4 **simulator**, 10 test cases ran
through the dialogue and Nav2 reached **9/9** goals (mean 50 s; `results/sim/`).
**Nothing has been run on a real robot** (`REAL_ROBOT_TODO.md`). The study
analysis has only been run on **synthetic** codes.

Every block below is self-contained: open a new terminal, paste the whole block, press Enter.

---

## 0. One-time setup
Skip this if the `hri` env already exists (`conda env list`).
```bash
cd ~/HRI
source ~/miniconda3/etc/profile.d/conda.sh
conda env create -f environment.yml
conda activate hri
pip install -e .
```

## 1. Check that everything works (tests + lint, ~10 s)
```bash
cd ~/HRI && source ~/miniconda3/etc/profile.d/conda.sh && conda activate hri
pytest && ruff check . && echo ALL-OK
```

## 2. Demo: three dialogues (clear, ambiguous with one question, no-match)
```bash
cd ~/HRI && source ~/miniconda3/etc/profile.d/conda.sh && conda activate hri
scripts/demo.sh
```

## 3. Talk to the robot yourself (text, no ROS)
```bash
cd ~/HRI && source ~/miniconda3/etc/profile.d/conda.sh && conda activate hri
python scripts/demo.py "take me to the meeting room" --interactive
```
Answer with one of the options the robot lists (synonyms work: `upstairs`, `the lift`, `east`), or `I don't know`. Unrecognised answers are asked again.

## 4. Reproduce all results (~1.5 min)
validate cases → calibrate on dev → freeze → test grid → analysis → sensitivity → report.
```bash
cd ~/HRI && source ~/miniconda3/etc/profile.d/conda.sh && conda activate hri
make reproduce WORKERS=8
```
Outputs:
- `results/calibration/`: T fit, ECE/log-loss, reliability diagram, dev sweep
- `results/test_<hash>_s20261130_n20/manifest.json`: config hash, git commit, seeds, runs.csv sha256
- `results/test_<hash>_s20261130_n20/analysis/`: `table_*.csv/.tex`, `fig_*.pdf/.png`, `summary.json`
- `REPORT_DRAFT.md`: regenerated from those files

The same seed gives a byte-identical `runs.csv` (sha256 `e4cb78703d2e270f…`). `run_grid` refuses
`--split test` unless `data/frozen_params.yaml` and all hashes match.

## 5. Run single steps (optional)
```bash
cd ~/HRI && source ~/miniconda3/etc/profile.d/conda.sh && conda activate hri
python experiments/validate_cases.py                         # case validity rules
python -m experiments.calibrate                              # dev only -> data/frozen_params.yaml
python -m experiments.run_grid --split test --workers 8      # test grid (+ tau sweep)
python -m experiments.analyze                                # latest test run
python -m experiments.sensitivity                            # exploratory, post-hoc
python -m experiments.report                                 # -> REPORT_DRAFT.md
```

---

## 6. TurtleBot 4 simulator + Nav2 (simulation only)
**Terminal 1**: simulator (maze world, server only) + AMCL + Nav2 (Nav2 starts after 45 s). Leave it running.
```bash
cd ~/HRI
scripts/sim_up.sh
```
Wait about 1 minute, until terminal 1 prints `Activating controller_server`. Nav2 finishes
activating once AMCL has an initial pose, which `run_sim` publishes. To see RViz, use
`scripts/sim_up.sh true`.

The script sets the GPU variables that make the simulated lidar work on this laptop (sensors
rendered on the NVIDIA GPU, `__GL_THREADED_OPTIMIZATIONS=0`) and cleans stale Fast DDS
shared memory first; see `BLOCKERS.md` B1. On a machine without an NVIDIA GPU, use
`NVIDIA=0 scripts/sim_up.sh`.

Quick check that the lidar is OK: the first ranges should be different values (about 1–12 m),
not all `0.164`.
```bash
source /opt/ros/humble/setup.bash
ros2 topic echo --once /scan | grep -A6 "^ranges:"
```

**Terminal 2**: run 10 fixed test cases through condition C and send the goals to Nav2.
```bash
cd ~/HRI && source /opt/ros/humble/setup.bash && source ~/miniconda3/etc/profile.d/conda.sh && conda activate hri
python -m experiments.run_sim
```
Result: `results/sim/runs_sim.csv` (every row labelled `simulation`) and `manifest_runs_sim.json`.

**Terminal 2 (alternative)**: the interactive ROS node.
```bash
cd ~/HRI && source /opt/ros/humble/setup.bash && source ~/miniconda3/etc/profile.d/conda.sh && conda activate hri
python -m clarify_nav.ros.clarify_node --ros-args -p use_sim_time:=true \
  -p executor_config:=config/executor_sim.yaml -p poses:=data/sim_poses.yaml
```
**Terminal 3**: watch questions and status.
```bash
source /opt/ros/humble/setup.bash
ros2 topic echo /clarify/question & ros2 topic echo /clarify/status
```
**Terminal 4**: send a command, then answer.
```bash
source /opt/ros/humble/setup.bash
ros2 topic pub --once /clarify/command std_msgs/String "{data: 'take me to the meeting room'}"
```
```bash
source /opt/ros/humble/setup.bash
ros2 topic pub --once /clarify/answer std_msgs/String "{data: 'the lift'}"
```
Stop the simulator with `Ctrl+C` in terminal 1.

Notes:
- `data/sim_poses.yaml` holds **auto-sampled placeholder** poses on the maze map. To record real
  ones (one RViz "2D Goal Pose" click per place, in `data/places.yaml` order):
  ```bash
  cd ~/HRI && source /opt/ros/humble/setup.bash && source ~/miniconda3/etc/profile.d/conda.sh && conda activate hri
  python scripts/export_poses.py clicks --out data/sim_poses.yaml
  ```
- Warehouse world instead of maze (needs Gazebo Fuel downloads, which hung here):
  ```bash
  cd ~/HRI
  WORLD=warehouse MAP=/opt/ros/humble/share/turtlebot4_navigation/maps/warehouse.yaml scripts/sim_up.sh
  ```
- Real robot: configuration only (`config/executor_real.yaml`), untested; follow `REAL_ROBOT_TODO.md`.

---

## 7. Online study
Rebuild the decision trees (only after changing the map, cases or frozen parameters):
```bash
cd ~/HRI && source ~/miniconda3/etc/profile.d/conda.sh && conda activate hri
python study/build_study.py
```
Open the page (offline, no server; Vietnamese by default, English toggle):
```bash
xdg-open ~/HRI/study/web/index.html
```
To share it, send the whole `study/web/` folder (or host it as static files). Participants
paste the final result code into your Google Form.

Analyse the Google Form export (replace the path with your CSV; it needs a column containing
"code"):
```bash
cd ~/HRI && source ~/miniconda3/etc/profile.d/conda.sh && conda activate hri
python -m study.analyze_study ~/Downloads/responses.csv
```
Format demo on **SYNTHETIC** codes (not real data):
```bash
cd ~/HRI && source ~/miniconda3/etc/profile.d/conda.sh && conda activate hri
python -m study.make_synthetic_codes && python -m study.analyze_study study/example_synthetic_codes.csv
```

---

## Hypotheses (proposal §2)
- **H1** Information-Gain questioning needs fewer turns than a fixed attribute order to reach the
  same accuracy.
- **H2** A Bayesian update with an answer-noise model keeps identifying the target under imperfect
  answers better than hard candidate filtering.
- **H3** Users rate IG questioning as less annoying and more efficient than fixed-order questioning.

## Method
| Step | Implementation |
|---|---|
| Semantic map | `data/places.yaml`: 24 places on 2 floors; type, floor, area, landmark, pose (placeholder) |
| Grounding | `grounding.py`: normalisation, alias dictionary, char 2–4-gram TF-IDF, exact-alias and attribute-mention bonuses; `no_match` if max s_i < min_match |
| Belief | `belief.py`: p_i = softmax(s_i / T); H(p) in bits; p_max |
| Questions / IG | `question.py`: one templated question per splitting attribute; P(a\|i,q) = 1−ε or ε/(\|A_q\|−1); IG(q) = H(p) − Σ_a p(a\|q) H(p(·\|a,q)) |
| Decision | `policy.py::run_dialogue`: p_max ≥ τ → goal; else ask if turns < 2 and IG > δ; else goal if p_max ≥ τ_floor, otherwise unresolved |
| Conditions | A always act · B fixed order (24 orders, same stopping rule) · C IG + Bayes · D IG + hard filter |
| User simulator | `user_sim.py`: world noise ε_true, p_unknown (separate from the model's ε) |

## Layout
```
clarify_nav/   config, semantic_map, grounding, belief, question, policy, user_sim, metrics, cases,
               runner, nav_client (executor: fake | sim | real), ros/ (node + launch files)
config/        default.yaml, experiment.yaml, executor_{fake,sim,real}.yaml
data/          places.yaml, dev.json, test.json (+ test.sha256), frozen_params.yaml, sim_poses.yaml
experiments/   validate_cases, calibrate, run_grid, analyze, sensitivity, report, run_sim
scripts/       demo.sh, demo.py, sim_up.sh, export_poses.py, write_cases.py
study/         build_study.py, web/, analyze_study.py, make_synthetic_codes.py
results/       calibration/, test_<hash>.../, sim/, study/
```

## Documents
`REPORT_DRAFT.md` (generated) · `ASSUMPTIONS.md` · `BLOCKERS.md` · `REVIEW.md` ·
`REAL_ROBOT_TODO.md` · `PROGRESS.md`
