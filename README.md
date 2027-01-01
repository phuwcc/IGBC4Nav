# Clarifying Navigation Intent on TurtleBot 4 with Information Gain and Bayesian Inference

Code, data and results for a study on when a mobile robot should ask back before it drives.

![The robot's map with the planned path to the library](docs/office_rviz.png)

A user says *"take me to the meeting room"*, but the building has four. A robot that guesses may reach a
pose without error and still be in the wrong room; a robot that always asks is tiring. Here the robot keeps
a probability for every candidate place, asks the question with the highest expected information gain,
updates its belief with a model of wrong answers, and drives only when it is confident enough. A large
language model (LLM) turns the command into scores in a checked JSON format. Plain code chooses the
questions, updates the belief and decides when to act.

## Method

1. **Understand.** The LLM rates every place on the map against the command. Code checks the output, asks
   again if it is invalid, and falls back to TF-IDF matching if it stays invalid.
2. **Believe.** Scores become a probability distribution over at most five candidates.
3. **Ask.** If no candidate reaches the threshold τ, the robot asks about the attribute (type, area or
   nearest landmark) with the highest expected information gain. It asks at most two questions.
4. **Update.** Bayes' rule with an answer-error rate ε. "I don't know" leaves the belief unchanged.
5. **Act.** The goal goes to Nav2 once a place reaches τ. Otherwise the robot reports that the request is
   unresolved and does not move.

| Condition | Understanding | Question choice | Update |
| --- | --- | --- | --- |
| A, always act | TF-IDF | none | none |
| B, fixed order | TF-IDF | fixed attribute order (all 6 orders) | Bayes |
| C | TF-IDF | information gain | Bayes |
| D | TF-IDF | information gain | hard filter |
| **E (ours)** | LLM | information gain | Bayes |
| F, LLM only | LLM | written by the LLM | none |

Two ablations of E remove the output check (`E-nocheck`) and the place list in the prompt (`E-nolist`).
F follows the idea of CLARA [1] but does not reproduce it.

## Results

45 test commands (30 ambiguous, 10 clear, 5 without a matching place), simulated users, 20 seeds. Answers
are wrong with probability 0.1. The LLM is `gemini-3.5-flash-lite`. Parameters were tuned on 40 separate
development commands. B uses the attribute order that was best on those.

| Condition | Correct goal ↑ | Wrong goal ↓ | Unresolved | Questions per command |
| --- | --- | --- | --- | --- |
| A | 0.475 | 0.400 | 0.125 | 0.00 |
| B | 0.678 | 0.109 | 0.213 | 0.69 |
| C | 0.691 | 0.104 | 0.205 | 0.62 |
| D | 0.691 | 0.106 | 0.203 | 0.62 |
| **E (ours)** | **0.808** | **0.098** | 0.094 | 0.80 |
| F | 0.656 | 0.139 | 0.205 | 1.07 |

The first three columns are fractions of the 40 commands that have a target.

![Goal accuracy by answer noise](results/test_0cc04f2edf157703_s20261214_n20/analysis/fig_accuracy_by_noise.png)

Differences are paired by command, with 95% bootstrap confidence intervals:

- **The LLM improves understanding.** E finds the correct goal more often than C: +0.117 [0.023, 0.225].
- **Belief and information gain help the LLM.** E is more accurate than F, +0.152 [0.051, 0.262], with 0.27
  fewer questions per command. This assumes that users do not know official room names. If they do, F
  reaches the same accuracy as E.
- **Information gain is not clearly better than a good fixed order.** C asks 0.07 fewer questions than B, but
  the interval includes zero [−0.160, 0.005].
- **Bayesian updating is not better than hard filtering here.** C and D are equally accurate. With at most two
  questions, neither recovers from a wrong answer.

Full tables, all noise levels and threats to validity are in [REPORT_DRAFT.md](REPORT_DRAFT.md), and the
complete Vietnamese report (including `A-LLM`, `E-1` and the `CLARA*` / `Ask-to-Act*` re-implementations)
is in [report/IGBC4Nav_report.pdf](report/IGBC4Nav_report.pdf).

## Installation

Tested on Ubuntu 22.04 with Python 3.10. The scripts expect Miniconda in `~/miniconda3` and use a conda
environment named `hri`. ROS 2 is needed only for the simulator.

```bash
git clone https://github.com/phuwcc/IGBC4Nav.git
cd IGBC4Nav
scripts/setup.sh     # create the environment and install the package
scripts/check.sh     # run the tests
```

## Quick start

Talk to the robot in the terminal, without ROS:

```bash
scripts/demo.sh                                  # three example dialogues
scripts/chat.sh "take me to the meeting room"    # answer the questions yourself
```

New commands need an LLM (see [Using another LLM](#using-another-llm)). Without one, the robot uses TF-IDF.

## Reproducing the experiments

```bash
scripts/reproduce.sh
```

This validates the cases, tunes on the development set, runs the test grid and the post-hoc baselines
(`CLARA*`, `Ask-to-Act*`, `A-LLM`, `E-1`), and rebuilds the tables, figures and report assets. All LLM
responses are stored in `data/llm_cache/`, so no API key is needed. The test run refuses to start if the
parameters, prompts, map or test cases differ from the frozen versions. To recompile the LaTeX PDF report,
run `make report-pdf`.

### Using another LLM

Choose a profile in `config/default.yaml`:

| Profile | Setup |
| --- | --- |
| `config/llm_gemini.yaml` (default) | Put `export GEMINI_API_KEY='...'` in `~/.config/igbc4nav/gemini.env` |
| `config/llm_local.yaml` | `scripts/llm_local.sh install` (2.4 GB), then `scripts/llm_local.sh`; about 4 GB of GPU memory |
| `config/llm_anthropic.yaml` | `pip install -e ".[anthropic]"`, then `ant auth login` or set `ANTHROPIC_API_KEY` |

Then record the responses and run the experiments again:

```bash
source scripts/_env.sh
make llm-dev calibrate                    # development set: record, tune, freeze
make llm-test                             # test set: record
make grid analyze sensitivity tables
```

Never change the prompts after looking at test results.

## Simulation

![Part of the simulated office in Gazebo](docs/office_gazebo.jpg)

TurtleBot 4 drives with Nav2 through a furnished office floor of 36 × 22 m that contains the 24 places of the
semantic map. This needs ROS 2 Humble, Ignition Gazebo Fortress and the TurtleBot 4 simulator packages. The
first start downloads 50 MB of furniture models.

```bash
scripts/sim_up.sh true            # terminal 1: Gazebo, Nav2 and RViz
scripts/sim_chat.sh               # terminal 2: type commands and answer the robot
scripts/sim_stop.sh               # stop; this ends all ROS 2 processes on the machine
```

To repeat the recorded runs, use these in terminal 2 instead of `sim_chat.sh`:

```bash
scripts/sim_run.sh --baseline     # three fixed goals without dialogue
scripts/sim_run.sh --repeats 2    # ten test commands, twice
```

Recorded results (condition E, no answer noise, `results/sim/`):

- **Baseline:** 3 of 3 goals reached, in 109 to 248 s.
- **Test commands:** the dialogue chose the correct room in all 18 runs with a target and sent no goal in the
  2 runs without one. Nav2 reached 15 of the 18 goals.
- **Failures:** in the other 3 runs (IT Helpdesk twice, Meeting Room B once) the robot stopped making progress
  in or near the west corridor, although its position estimate was correct.

### Field run: the steps of a real deployment

The run above uses a map and goal poses drawn from the floor plan. The field run instead goes through
the steps a real TurtleBot 4 deployment needs, in the same office. No step reads the Gazebo ground truth.

```bash
scripts/field.sh scan       # SLAM + Nav2: leave the dock, drive the corridors, dock, save the map
scripts/field.sh teach      # AMCL on the saved map: visit every room and tag its pose
scripts/field.sh semantic   # tags + room attributes -> data/field_poses.yaml, checked on the map
scripts/field.sh nav        # AMCL on the saved map, start at the dock, five typed commands
scripts/field.sh all        # the four steps in a row (about 2.5 hours)
```

1. **Scan** (`experiments/field_scan.py`). slam_toolbox builds the map while Nav2 drives. The robot
   records its pose on the dock, undocks and drives the ring corridor. It stops in front of every
   door, facing the room, so the lidar sees inside. At the end it docks, and `map_saver_cli` writes
   `maps/field_office.{yaml,pgm}`.
2. **Teach** (`experiments/field_teach.py`). AMCL runs on the saved map. The initial pose is the dock
   pose from step 1, which is what the operator sets with "2D Pose Estimate". The robot visits all 24
   rooms. In each room it stops 1.05 m inside the door and tags its AMCL pose with the room id. If it
   cannot reach that spot, it tries three spots nearby; rooms still missing get a second visit at the
   end. On the robot, `python -m experiments.field_tag <id>` records a tag the same way.
3. **Semantic map** (`experiments/field_semantic.py`). Each place keeps its names and attributes from
   `data/places.yaml`. Its pose becomes the tag, after a check on the scanned map: the cell is free,
   has 0.30 m clearance and can be reached from the dock.
4. **Navigation** (`experiments/field_nav.py`). AMCL starts on the scanned map from the dock pose. The
   `clarify_nav` ROS node runs condition E with live LLM calls. An operator script types five new
   commands and answers the robot's questions in free text.

Scan and teach are separate steps because, when the robot drove into every room during SLAM, the
map slipped by about 2 m after it left a small room, and loop closure did not repair it. Driving
the corridors only, the SLAM pose stayed within 0.08 m of the ground truth.

Two parts stand in for a person. In steps 1 and 2 the route is a list of Nav2 goals taken from the floor
plan; on the robot, the operator drives with the joystick. In step 4 a script types the commands and
answers.
Gazebo ground truth is read only to score the run: the pose error of each tag and the room the robot
ended in. Nav2 uses `config/nav2_field.yaml`. It is the stock TurtleBot 4 file with two changes:
a wider inflation (0.60 m, scaling 2.5) and the Regulated Pure Pursuit controller instead of DWB. With
the stock file the robot got stuck in doors: on a door jamb when leaving the Mail Room,
and next to the open door leaf at IT Helpdesk, Vision Lab and Phone Booth. Results go to
`results/field/`.

Recorded run (`results/field/`, simulation, Gemini `gemini-3.5-flash-lite`):

- **Scan:** 24 of 24 doors reached in 19 minutes; the robot docked and the map was saved. The SLAM
  pose stayed within 0.08 m of the ground truth.
- **Teach:** 24 of 24 rooms tagged, all on the first try, and all passed the check on the scanned
  map. Tag error against the ground truth: mean 0.07 m, max 0.11 m. The run was interrupted once
  (the action-client bug in BLOCKERS.md B0b 10) and resumed with the rooms not yet tagged.
- **Navigation:** all 5 commands chose the intended room, Nav2 reached all 5 goals, and the ground
  truth puts the robot inside the target room each time. 1.0 question per command on average,
  59 to 292 s per goal, AMCL error at most 0.12 m. The robot docked at the end.
- **LLM:** the first two commands used the LLM. For the other three, Gemini answered
  `429 Too Many Requests` (free-tier quota), so TF-IDF took over, as designed. Answers in free text
  were understood in all five dialogues.

| Command | Target | Questions asked | Result |
| --- | --- | --- | --- |
| take me to the meeting room | Meeting Room D | landmark, area | reached, 226 s |
| I need to find a restroom | Restroom 2 | area | reached, 81 s |
| can you bring me to the library | Library | none | reached, 59 s |
| I have to print some documents | Printer Room 1 | area | reached, 292 s |
| go to the lab please | Vision Lab | area | reached, 106 s |

`scripts/build_office.py` generates the world, the navigation map and the goal poses from one floor plan. Room
names on the floor and in RViz are for people only. The robot takes the pose of a room from the semantic map
and reads no signs. Known simulator problems and their fixes are in [BLOCKERS.md](BLOCKERS.md).

## User study

An online study (Vietnamese and English) compares conditions B and C. Participants type a command, answer the
robot with buttons and rate both versions. **No participant data has been collected yet**; the files in
`results/study/` come from synthetic answers and only show the format.

```bash
scripts/study.sh                                 # build and open the study page
scripts/study.sh analyze path/to/form.csv        # analyse a Google Forms export
```

## Repository structure

| Path | Contents |
| --- | --- |
| `clarify_nav/` | Method: grounding, belief, questions, dialogue policy, LLM layer, ROS 2 node |
| `experiments/` | Case validation, calibration, test grid, statistics, report, simulator runs |
| `data/` | Semantic map, development and test cases, frozen parameters, recorded LLM responses |
| `config/` | Model, experiment, LLM and simulator settings |
| `sim_world/` | Generated office world and navigation map |
| `study/` | Online study and its analysis |
| `report/` | Vietnamese final report (LaTeX source, generated tables/figures and PDF) |
| `results/` | Tables, figures and run manifests |
| `scripts/` | Entry points used above |

Design decisions are listed in [ASSUMPTIONS.md](ASSUMPTIONS.md). `PROPOSAL_CHECK.md` is an internal review in
Vietnamese.

## Limitations

- Users in the offline experiments are simulated, and their errors follow the form the model assumes.
- The test set is small, and the same author prepared the map, the aliases and the cases.
- The robot has been tested only in simulation. Steps for the real robot are in
  [REAL_ROBOT_TODO.md](REAL_ROBOT_TODO.md).

## Citation

There is no publication yet. To refer to this repository:

```bibtex
@misc{igbc4nav,
  author = {phuwcc},
  title  = {Clarifying Navigation Intent on TurtleBot 4 with Information Gain and Bayesian Inference},
  year   = {2026},
  url    = {https://github.com/phuwcc/IGBC4Nav}
}
```

## Acknowledgements

The simulation builds on the TurtleBot 4 packages by Clearpath Robotics and on Nav2. Furniture models are by
OpenRobotics on Gazebo Fuel (CC BY 4.0, one CC0); see [sim_world/CREDITS.md](sim_world/CREDITS.md).

[1] J. Park et al., "CLARA: Classifying and Disambiguating User Commands for Reliable Interactive Robotic
Agents," *IEEE Robotics and Automation Letters*, vol. 9, no. 2, pp. 1059–1066, 2024.
