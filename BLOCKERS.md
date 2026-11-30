# Blockers

## B1 — TurtleBot 4 simulator (items 1–3 resolved; item 4 OPEN)
Environment: ROS 2 Humble, Ignition Gazebo Fortress 6.18, NVIDIA RTX A2000 laptop GPU.
1. **Warehouse world hangs on Gazebo Fuel downloads** (the server held a TCP connection to the Fuel
   server in SYN-SENT; 3 models missing from `~/.ignition/fuel`). Work-around: use the bundled
   **maze** world and `maze.yaml` map, which need no downloads (default in `scripts/sim_up.sh`).
2. **Nav2 lifecycle bring-up timed out** ("failed to send response to
   /controller_server/change_state (timeout)") when launched together with Ignition, so
   `bt_navigator` never activated and every goal was rejected. Work-around: Nav2 now starts
   45 s after the simulator (`nav2_delay` in `clarify_nav/ros/launch/sim.launch.py`).
3. **Gazebo server stalled with the GUI** after "libEGL warning: egl: failed to create dri2
   screen" (no /clock, no /scan, so AMCL never published map→odom). Work-around: run the server
   only with `--headless-rendering` (the same approach as `~/turtlebot4_ws/sim/gazebo.launch.py`)
   and set `IGN_GAZEBO_SYSTEM_PLUGIN_PATH` from `LD_LIBRARY_PATH` so `libign_ros2_control-system.so`
   loads. `GUI=true scripts/sim_up.sh` keeps the stock GUI path.

4. **OPEN — navigation fails in the simulator (0/9 goals reached).** With the stack fully up
   (Nav2 active, /scan ≈ 27 Hz, goals accepted), every goal of `experiments/run_sim.py` was
   aborted or timed out. Evidence (`results/sim/nav2_warning_counts.txt`,
   `results/sim/run_sim_console.log`): ~1000× "DWB: No valid trajectories … Trajectory Hits
   Obstacle", ~100× "GridBased: failed to create plan", recoveries exit with "Collision Ahead".
   AMCL diverged from Gazebo ground truth by 1–3 m: (4.33, −5.67) vs (5.91, −3.14) mid-run, even
   though it was initialised from the ground-truth pose; with the map misaligned the robot appears
   to be inside walls. Not resolved after two attempts on this specific issue: (a) initial pose
   (0, 0, 0) — actual yaw was ≈ 1.59 rad; (b) ground-truth initial pose + 15 no-motion updates.
   Untested hypotheses: the maze.yaml map frame is not aligned with the Gazebo world frame
   (the map might have been built from another spawn pose), and/or the AMCL parameters suit the
   real robot better than this maze. Next steps: build a fresh map of the maze with
   `slam:=true` in this exact world, re-run `scripts/export_poses.py auto` on it, and check
   `ros2 topic echo /amcl_pose` against ground truth before sending goals.
   **The dialogue side ran end to end in the sim run (9/9 correct goals chosen, 1 correct
   no-match); Nav2 execution in simulation is NOT working here.** Earlier failed attempts are in
   `results/sim/attempts/`.

## B2 — Real robot (deferred by design)
Nothing was run on a real TurtleBot 4. `config/executor_real.yaml` is configuration only; see
`REAL_ROBOT_TODO.md`.

## B3 — Human participants (not possible here)
No participant data. The study page and analysis run; results in `results/study/` are SYNTHETIC.
