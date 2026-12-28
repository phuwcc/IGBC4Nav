# Real TurtleBot 4 — TODO checklist (later phase; NOTHING here has been run on a robot)

Goal: the real-robot phase is a **configuration change plus a short run**, not new code.
`sim` and `real` use the same `Nav2Executor`; only `config/executor_real.yaml` differs.

## 0. Rehearsed in simulation
`scripts/field.sh` (README, "Field run") goes through steps 1, 2 and 6 below in the simulated
office: SLAM scan of the corridors, rooms tagged with AMCL on the saved map, semantic map checked
on the scanned map, AMCL from the dock pose, the ROS node with live LLM calls. On the robot the same programs take `--real` (wall time, no
ground truth). The robot's own launch files replace `scripts/field_up.sh`:
`ros2 launch turtlebot4_navigation slam.launch.py` and
`ros2 launch turtlebot4_navigation nav2.launch.py params_file:=config/nav2_field.yaml`.
In `field_scan.py` and `field_teach.py` the route is a list of goals from the simulated floor plan.
On the real floor the operator drives with the joystick: first the corridors with SLAM (tag `dock`
while docked and `pre_dock` after undocking, then `map_saver_cli`), then, with localization on the
saved map, into each room to run `python -m experiments.field_tag <id>`.

## 1. Map of the real floor
- [ ] Build the map on the robot (SLAM) and save `maps/real_floor.yaml` + `.pgm`
      (e.g. `ros2 launch turtlebot4_navigation slam.launch.py`, then
      `ros2 run nav2_map_server map_saver_cli -f maps/real_floor`).
- [ ] Set `executor.map_file` in `config/executor_real.yaml`.
- [ ] Edit `data/places.yaml` to the rooms of the real floor (areas and landmarks people can see),
      then rewrite the cases: a new map needs new dev/test cases and a new `make calibrate`.

## 2. Re-record poses in the real map frame
- [ ] Start localization + RViz on the real map, then for every place:
      `python scripts/export_poses.py clicks --out data/real_poses.yaml` (one "2D Goal Pose" click
      per place, in `data/places.yaml` order; `--ids` to restrict).
- [ ] Copy the recorded poses into `data/places.yaml` (or pass `poses:=data/real_poses.yaml`),
      and remove the "placeholder" notes in ASSUMPTIONS.md.
- [ ] Check every pose is in free space with >= 0.5 m clearance and reachable from the dock.

## 3. Networking / namespace
- [ ] `ROS_DOMAIN_ID` of laptop == robot; set `executor.domain_id` for the record.
- [ ] If the robot is namespaced (e.g. `/robot1`), set `executor.namespace`; the action becomes
      `/<ns>/navigate_to_pose`.
- [ ] DDS / discovery server config as used for the robot (see `~/turtlebot4_ws/robot_env.sh`).
- [ ] `use_sim_time: false` (already set in `config/executor_real.yaml`).

## 4. Executor = real
- [ ] Interactive chat on the real robot: `scripts/real_chat.sh` (sets `SIM_NET=0`, `use_sim_time:=false`, `executor_config:=config/executor_real.yaml`, and uses `data/real_poses.yaml` if present; override with `POSES=data/field_poses.yaml scripts/real_chat.sh`).
- [ ] Or launch the node standalone: `SIM_NET=0` + `python -m clarify_nav.ros.clarify_node --ros-args -p executor_config:=config/executor_real.yaml -p use_sim_time:=false -p poses:=data/real_poses.yaml`
      (or `ros2 launch clarify_nav/ros/launch/clarify_node.launch.py executor_config:=... use_sim_time:=false`).
- [ ] `experiments/run_sim.py` can be reused with `--executor config/executor_real.yaml`, but its
      rows are labelled "simulation": add a `--label real` flag only when the run is genuinely real,
      and do not call `prepare_sim()` (the initial pose must be set by the operator in RViz).

## 5. Safety limits
- [ ] Limit speed in the Nav2 params on the robot (`max_vel_x` <= 0.15 m/s, `max_vel_theta`
      <= 0.5 rad/s — values recorded in `executor.limits`); the action goal does not set speed.
- [ ] `executor.timeout_s` = 120 s; on timeout the goal is cancelled.
- [ ] Operator holds the e-stop / is ready to press the robot button; clear corridor; no people
      in the path during the first runs.
- [ ] Battery > 30 %, undock before the run, dock afterwards.

## 6. Test order
1. [ ] `pytest` and `make reproduce` pass on the laptop (no robot).
2. [ ] Robot localized on the real map in RViz; send one goal by hand with RViz "Nav2 Goal".
3. [ ] `executor=fake` with the node on the robot network: commands/questions/answers over topics.
4. [ ] `executor=real`, ONE clear command (e.g. "take me to the library"), operator watching.
5. [ ] One ambiguous command with one question, one no-match command.
6. [ ] The fixed subset used in simulation (`experiments/run_sim.py` SUBSET), logged with a
       "real" label, success / duration / errors recorded.
7. [ ] Only after 1–6: any claim about real-robot behaviour in the report.
