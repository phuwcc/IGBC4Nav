# Clarifying Navigation Intent on TurtleBot 4

HRI course project. A user gives a short English command ("take me to the meeting room"); the map
may contain several matching places. The robot decides **when** to ask a clarifying question,
**what** to ask (Expected Information Gain over a Bayesian belief) and when to send a goal to
Nav2. Pure Python, no LLM; ROS 2 code only in `clarify_nav/ros/`.

**Status:** offline evaluation done · simulator: 9/9 goals reached by Nav2 (`results/sim/`) ·
real robot: not run (`REAL_ROBOT_TODO.md`) · study: page ready, data so far only SYNTHETIC.

## Run
Every script handles `cd`, the conda env `hri` and ROS itself; run them from anywhere.

| What | Command |
|---|---|
| One-time setup (env + package) | `~/HRI/scripts/setup.sh` |
| Tests + lint | `~/HRI/scripts/check.sh` |
| Demo: clear / ambiguous / no-match | `~/HRI/scripts/demo.sh` |
| Talk to the robot (text, no ROS) | `~/HRI/scripts/chat.sh "take me to the meeting room"` |
| Reproduce all results (~1.5 min) | `~/HRI/scripts/reproduce.sh` |
| Study: build trees + open page | `~/HRI/scripts/study.sh` |
| Study: analyse Google Form CSV | `~/HRI/scripts/study.sh analyze ~/Downloads/responses.csv` |
| Study: SYNTHETIC format demo | `~/HRI/scripts/study.sh demo` |

### Simulator (TurtleBot 4 + Nav2, simulation only)
```bash
~/HRI/scripts/sim_up.sh        # terminal 1: Gazebo (maze) + AMCL + Nav2; leave running
~/HRI/scripts/sim_run.sh       # terminal 2: 10 test cases -> Nav2 -> results/sim/
~/HRI/scripts/sim_chat.sh      # terminal 2 (instead): type commands, answer the robot's questions
~/HRI/scripts/sim_stop.sh      # stop everything and clean ROS shared memory
```
`sim_up.sh true` also opens RViz. On a machine without an NVIDIA GPU use
`NVIDIA=0 ~/HRI/scripts/sim_up.sh`. Why the GPU settings are needed: `BLOCKERS.md` B1.
`sim_stop.sh` stops **all** ROS 2 Humble processes on the machine.

## Results
| Where | What |
|---|---|
| `REPORT_DRAFT.md` | report draft; every number is filled in from `results/` |
| `results/test_*/analysis/` | tables (`.csv`, `.tex`), figures (`.pdf`, `.png`), `summary.json` |
| `results/test_*/manifest.json` | config hash, git commit, seeds, `runs.csv` sha256 |
| `results/calibration/` | temperature fit, ECE / log-loss, reliability diagram, dev sweep |
| `results/sim/` | simulator run (rows labelled "simulation"); failed attempts in `attempts/` |

Same seed ⇒ byte-identical `runs.csv`. `run_grid` refuses the test split unless the dev-frozen
parameters (`data/frozen_params.yaml`) and all hashes match.

## Repository
```
clarify_nav/   grounding, belief, question (IG), policy (shared A/B/C/D loop), user_sim, metrics,
               nav_client (executor: fake | sim | real), ros/ (node + launch files)
config/        default.yaml, experiment.yaml, executor_{fake,sim,real}.yaml
data/          places.yaml (24 places), dev.json, test.json (+ sha256), frozen_params.yaml, sim_poses.yaml
experiments/   validate_cases, calibrate, run_grid, analyze, sensitivity, report, run_sim
scripts/       the .sh entry points above, demo.py, sim_chat.py, export_poses.py, write_cases.py
study/         build_study.py, web/ (offline page, VI/EN), analyze_study.py
```

## Documents
`REPORT_DRAFT.md` · `ASSUMPTIONS.md` · `BLOCKERS.md` · `REVIEW.md` · `REAL_ROBOT_TODO.md` ·
`PROGRESS.md`
