# Real TurtleBot 4 — Deployment Runbook (configuration + safety checks ready; NOT yet run on hardware)

Goal: deploying on a physical TurtleBot 4 is a **configuration switch plus a short run**, without
modifying code or breaking the frozen SHA-256 of the offline benchmark (`data/places.yaml`).
`sim` and `real` share the same `Nav2Executor`; `config/executor_real.yaml` and `config/nav2_real.yaml`
provide the real-robot parameters and safety limits.

## 0. Rehearsed in simulation + built-in safety guards
`scripts/field.sh` (README, "Field run") rehearses steps 1, 2 and 6 in Gazebo. On the real robot:
- **Wall clock + speed limits:** `config/nav2_real.yaml` sets `use_sim_time: False` in every Nav2 node
  and enforces `0.15 m/s` linear / `0.5 rad/s` angular limits (matching `config/executor_real.yaml`).
- **Active goal cancellation:** pressing `Ctrl+C` in `scripts/real_chat.sh` (or sending a message to
  `/clarify/cancel`, or `SIGTERM` to `clarify_node`) immediately cancels any in-flight Nav2 goal before
  the node exits so the robot stops.
- **No accidental sim poses or loopback DDS:** `clarify_node` refuses `executor.kind == "real"` if only
  placeholder poses (`data/places.yaml`) are loaded; `field_scan.py` and `field_teach.py` refuse
  `--real` (their routes belong to the simulated office); and `check_real_network()` refuses to run if
  `FASTRTPS_DEFAULT_PROFILES_FILE` still points to the simulator's loopback-only `fastdds_udp.xml`.
- **Isolated map & LLM cache:** real-floor places go to `data/real_places.yaml` (loaded via
  `config/real.yaml`), and live LLM calls are logged to `data/llm_cache/real_live.jsonl`, keeping
  `data/places.yaml` and `data/llm_cache/gemini-3.5-flash-lite.jsonl` untouched.

## 1. Networking / namespace (do this first in every laptop terminal)
- [ ] Match `ROS_DOMAIN_ID` between laptop and robot; record it in `config/executor_real.yaml`
      (`executor.domain_id`; `scripts/real_chat.sh` exports it automatically).
- [ ] Source your robot's DDS / Discovery Server config (`~/turtlebot4_ws/robot_env.sh`), and **always**
      disable the simulator's loopback DDS profile before sourcing `scripts/_env.sh`:
      ```bash
      export SIM_NET=0
      unset FASTRTPS_DEFAULT_PROFILES_FILE
      source scripts/_env.sh ros
      ```
- [ ] If the robot runs under a namespace (e.g. `/robot1`), set `executor.namespace: "/robot1"` in
      `config/executor_real.yaml` and pass `--namespace /robot1` to `field_tag.py` / `export_poses.py`.

## 2. Map & semantic places of the real floor
- [ ] Start SLAM on the robot (`ros2 launch turtlebot4_navigation slam.launch.py`), drive the corridors
      with the joystick (not inside small rooms, to avoid SLAM slip), then save the map:
      ```bash
      mkdir -p maps results/real
      ros2 run nav2_map_server map_saver_cli -f maps/real_floor
      ```
- [ ] Check `executor.map_file: maps/real_floor.yaml` in `config/executor_real.yaml`.
- [ ] Copy `cp data/places.yaml data/real_places.yaml` and edit `data/real_places.yaml` to match the
      rooms, wings (`area`) and visible `landmark`s of the real floor (**do not** edit `data/places.yaml`,
      so `pytest` and `make reproduce` keep passing).

## 3. Record room poses in the real map frame
Start localization + Nav2 on the saved map with the conservative real-robot Nav2 profile:
```bash
ros2 launch turtlebot4_navigation localization.launch.py map:=$PWD/maps/real_floor.yaml
ros2 launch turtlebot4_navigation nav2.launch.py params_file:=$PWD/config/nav2_real.yaml
```
Set the initial pose in RViz ("2D Pose Estimate"), then record `data/real_poses.yaml` in either way:
- [ ] **Option A (drive & tag, as in the field run):** while docked run
      `python -m experiments.field_tag dock --tags results/real/tags.yaml --map maps/real_floor`,
      undock and tag `pre_dock`, then drive ~1 m inside each room and tag `<place_id>`. Finally build
      and verify `data/real_poses.yaml` (free space, >= 0.30 m clearance, reachable from `pre_dock`):
      ```bash
      python -m experiments.field_semantic --config config/real.yaml \
        --tags results/real/tags.yaml --out data/real_poses.yaml --results results/real
      ```
- [ ] **Option B (RViz clicks):** click "2D Goal Pose" once per place in `data/real_places.yaml` order:
      ```bash
      python scripts/export_poses.py clicks --config config/real.yaml --out data/real_poses.yaml
      ```

## 4. Run the dialogue + navigation node (`executor = real`)
- [ ] **Interactive terminal chat (recommended first test):**
      ```bash
      scripts/real_chat.sh
      ```
      Automatically sets `SIM_NET=0`, `use_sim_time:=false`, `ROS_DOMAIN_ID`, `config/real.yaml` (when
      `data/real_places.yaml` exists), `data/real_poses.yaml`, and `data/llm_cache/real_live.jsonl`.
      Pressing `Ctrl+C` while navigating cancels the active Nav2 goal immediately.
- [ ] **Standalone launch:**
      ```bash
      SIM_NET=0 ros2 launch clarify_nav/ros/launch/clarify_node.launch.py \
        config:=config/real.yaml executor_config:=config/executor_real.yaml \
        poses:=data/real_poses.yaml use_sim_time:=false
      ```
- [ ] **Scripted runs:**
      - Five free-text commands (with dock/undock or `--skip-dock-init` if already undocked):
        `SIM_NET=0 python -m experiments.field_nav --real --skip-dock-init --no-dock`
      - Benchmark subset (`results/real/runs_real.csv`, labelled `"real"`, no Gazebo calls):
        `SIM_NET=0 python -m experiments.run_sim --real`

## 5. Safety checklist before moving
- [ ] Verify speed limits are active (`config/nav2_real.yaml`: `desired_linear_vel: 0.15`,
      `max_velocity: [0.15, 0.0, 0.5]`); `executor.timeout_s` = 120 s cancels stalled goals.
- [ ] Operator holds the joystick / e-stop ready; corridor clear; no bystanders in path on first runs.
- [ ] Battery > 30 %, undock before the run (or let `field_nav` undock from `dock`), dock afterwards.

## 6. Staged verification order
1. [ ] `./scripts/check.sh` and `make reproduce` pass on the laptop (no robot).
2. [ ] Robot localized on `maps/real_floor.yaml` in RViz; send one manual "Nav2 Goal" in RViz.
3. [ ] `EXECUTOR_CONFIG=config/executor_fake.yaml scripts/real_chat.sh`: test dialogue + LLM without moving.
4. [ ] `scripts/real_chat.sh`: ONE clear command (e.g. "take me to the library"), operator watching;
       verify `Ctrl+C` cancels motion cleanly.
5. [ ] One ambiguous command (1–2 questions) and one no-match command (confirm robot stays still).
6. [ ] Scripted evaluation (`field_nav --real` or `run_sim --real`), logged under `results/real*` with
       `"label": "real"`.
7. [ ] Only after 1–6: report real-robot numbers alongside Chapter 6 simulation results.
