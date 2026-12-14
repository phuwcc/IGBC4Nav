# Clarifying Navigation Intent on TurtleBot 4

A robot receives a short English navigation command ("take me to the meeting room") on a map with
several matching places, and decides when to ask a clarifying question, what to ask (Expected
Information Gain over a Bayesian belief) and when to send the goal to Nav2. Offline evaluation with
simulated users, TurtleBot 4 simulator (Nav2, Gazebo) and an online user study. An LLM only turns
language into a checked JSON structure; choosing questions, updating the belief and acting are code.
`PROPOSAL_CHECK.md` (Vietnamese) compares the proposal with this implementation.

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

| Condition | Understanding | Question | Update |
| --- | --- | --- | --- |
| A | TF-IDF | never asks | – |
| B | TF-IDF | fixed attribute order (6 orders) | Bayes |
| C | TF-IDF | Information Gain | Bayes |
| D | TF-IDF | Information Gain | hard filter |
| E (main) | LLM | Information Gain | Bayes |
| E-nocheck, E-nolist | LLM without output check / place list | Information Gain | Bayes |
| F, F-names | LLM runs the whole dialogue | LLM | – |

45 frozen test cases, simulated users, three noise levels. Parameters are tuned on the dev split only;
the test run is refused unless parameters, prompts, map and cases match the frozen ones.

```bash
scripts/reproduce.sh              # validate -> calibrate (dev) -> test grid -> analysis -> report
```

Results go to `results/` and `REPORT_DRAFT.md`, whose numbers are filled in from `results/`.

### Recording LLM responses

Experiments replay recorded responses from `data/llm_cache/`. Only the **dev split with the local model** is recorded so far, so
`reproduce.sh` runs A–D and reports E and F as missing. To record them, pick one LLM:

- Local, free (default, `config/llm_local.yaml`): `scripts/llm_local.sh install` (2.4 GB), then
  `scripts/llm_local.sh` in a second terminal. Needs about 4 GB of GPU memory; `LLM_NGL=0` uses the CPU.
- Claude API: `pip install -e ".[anthropic]"`, `ant auth login` (or set `ANTHROPIC_API_KEY`), and set
  `llm: config/llm_anthropic.yaml` in `config/default.yaml`. Calls are billed.
- Gemini API: `export GEMINI_API_KEY=...` in your shell and set `llm: config/llm_gemini.yaml` in
  `config/default.yaml`. Free-tier daily limits may be too low for the whole test split.

```bash
source scripts/_env.sh
make llm-dev calibrate            # record dev, tune T and the threshold, freeze parameters and prompts
make llm-test                     # record the test split (E, its ablations, all dialogue paths of F)
make grid analyze sensitivity tables
```

Change prompts only between `llm-dev` runs, never after looking at test results.

## Simulator (ROS 2, Nav2, Gazebo)

TurtleBot 4 in Ignition Gazebo (maze world) with AMCL and Nav2. Needs ROS 2 Humble and the
TurtleBot 4 simulator packages. Rows in `results/sim/` are labelled "simulation".

```bash
scripts/sim_up.sh                 # terminal 1: simulator + Nav2 (add `true` to open RViz)
scripts/sim_run.sh --baseline     # terminal 2: three fixed goals, no dialogue
scripts/sim_run.sh --repeats 2    # terminal 2: 10 test cases, twice -> results/sim/
scripts/sim_chat.sh               # terminal 2 (instead): type commands, answer the robot
scripts/sim_stop.sh               # stop all ROS 2 processes, clean DDS shared memory
```

On a machine without an NVIDIA GPU use `NVIDIA=0 scripts/sim_up.sh`; the GPU and DDS settings
are explained in `BLOCKERS.md`. The real robot is not run yet: `REAL_ROBOT_TODO.md`.

## Online study

Static page (Vietnamese / English, no server) comparing B and C over precomputed decision trees;
participants type the command, answer with buttons and paste a result code into a Google Form.
Send participant n the link `index.html?p=n` so the Latin-square groups stay balanced.

```bash
scripts/study.sh                              # build the decision trees, open the page
scripts/study.sh analyze ~/Downloads/form.csv # analyse the Google Form export
scripts/study.sh demo                         # same analysis on SYNTHETIC codes (format only)
```

## Layout

| Directory | Contents |
| --- | --- |
| `clarify_nav/grounding.py`, `belief.py` | Command → place scores (TF-IDF + aliases), softmax belief, entropy |
| `clarify_nav/llm.py`, `llm_grounding.py`, `llm_direct.py` | LLM backends and cache; validated scores and answers (E); LLM-led dialogue (F) |
| `clarify_nav/question.py`, `policy.py` | Questions, noisy answer model, Information Gain; the dialogue loop of A–E |
| `clarify_nav/user_sim.py`, `metrics.py`, `runner.py` | Simulated user, metrics and statistics, experiment harness |
| `clarify_nav/nav_client.py`, `ros/` | Goal executors (`fake` / `sim` / `real`), ROS 2 node and launch files |
| `config/` | Model, LLM profiles, experiment grid, executor profiles, Fast DDS profile |
| `data/` | Semantic map (24 places), dev / test cases, frozen parameters, recorded LLM responses, simulator poses |
| `experiments/` | Validation, LLM recording, calibration, grid run, analysis, report, simulator run |
| `study/` | Decision-tree builder, web page, study analysis |
| `scripts/` | The entry points above |
| `results/` | Calibration, test run (tables, figures, manifest), simulator, study |

Documents: `REPORT_DRAFT.md`, `ASSUMPTIONS.md`, `BLOCKERS.md`, `PROPOSAL_CHECK.md`, `REAL_ROBOT_TODO.md`.
