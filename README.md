# Clarifying Navigation Intent on TurtleBot 4

A robot receives a short English navigation command ("take me to the meeting room") on a map with
several matching places, and decides when to ask a clarifying question, what to ask (Expected
Information Gain over a Bayesian belief) and when to send the goal to Nav2. Offline evaluation with
simulated users, TurtleBot 4 simulator (Nav2, Gazebo) and an online user study. No LLM.

## Install

Python 3.10 (matches ROS 2 Humble). Miniconda in `~/miniconda3`, conda env `hri`.

```bash
git clone https://github.com/phuwcc/IGBC4Nav.git ~/IGBC4Nav
cd ~/IGBC4Nav
scripts/setup.sh                  # create the conda env `hri` if missing, pip install -e .
scripts/check.sh                  # unit tests + ruff
```

Every script activates the env (and ROS where needed) itself, so it can be run from anywhere.

## Talk to the robot (text, no ROS)

```bash
scripts/demo.sh                                       # clear / ambiguous / no-match dialogues
scripts/chat.sh "take me to the meeting room"         # answer the robot's questions yourself
```

## Offline experiments

Conditions A (always act), B (fixed question order, 24 orders), C (Information Gain + Bayes) and
D (IG + hard filter) on 45 frozen test cases with simulated users at three noise levels.
Parameters are tuned on the dev split only; the test run is refused unless they match.

```bash
scripts/reproduce.sh              # validate -> calibrate (dev) -> test grid -> analysis -> report (~1.5 min)
scripts/reproduce.sh 4            # same, with 4 worker processes
```

Results go to `results/` and `REPORT_DRAFT.md`, whose numbers are filled in from `results/`.

## Simulator (ROS 2, Nav2, Gazebo)

TurtleBot 4 in Ignition Gazebo (maze world) with AMCL and Nav2. Needs ROS 2 Humble and the
TurtleBot 4 simulator packages. Rows in `results/sim/` are labelled "simulation".

```bash
scripts/sim_up.sh                 # terminal 1: simulator + Nav2 (add `true` to open RViz)
scripts/sim_run.sh                # terminal 2: 10 test cases -> goals to Nav2 -> results/sim/
scripts/sim_chat.sh               # terminal 2 (instead): type commands, answer the robot
scripts/sim_stop.sh               # stop all ROS 2 processes, clean DDS shared memory
```

On a machine without an NVIDIA GPU use `NVIDIA=0 scripts/sim_up.sh`; the GPU and DDS settings
are explained in `BLOCKERS.md`. The real robot is not run yet: `REAL_ROBOT_TODO.md`.

## Online study

Static page (Vietnamese / English, no server) comparing B and C over precomputed decision trees;
participants paste a result code into a Google Form.

```bash
scripts/study.sh                              # build the decision trees, open the page
scripts/study.sh analyze ~/Downloads/form.csv # analyse the Google Form export
scripts/study.sh demo                         # same analysis on SYNTHETIC codes (format only)
```

## Layout

| Directory | Contents |
| --- | --- |
| `clarify_nav/grounding.py`, `belief.py` | Command → place scores (TF-IDF + aliases), softmax belief, entropy |
| `clarify_nav/question.py`, `policy.py` | Questions, noisy answer model, Information Gain; the shared A/B/C/D dialogue loop |
| `clarify_nav/user_sim.py`, `metrics.py`, `runner.py` | Simulated user, metrics and statistics, experiment harness |
| `clarify_nav/nav_client.py`, `ros/` | Goal executors (`fake` / `sim` / `real`), ROS 2 node and launch files |
| `config/` | Model, experiment grid, executor profiles, Fast DDS profile |
| `data/` | Semantic map (24 places), dev / test cases, frozen parameters, simulator poses |
| `experiments/` | Validation, calibration, grid run, analysis, report, simulator run |
| `study/` | Decision-tree builder, web page, study analysis |
| `scripts/` | The entry points above |
| `results/` | Calibration, test run (tables, figures, manifest), simulator, study |

Documents: `REPORT_DRAFT.md`, `ASSUMPTIONS.md`, `BLOCKERS.md`, `REVIEW.md`, `REAL_ROBOT_TODO.md`.
