# Blockers

## B1 — TurtleBot 4 simulator bring-up (resolved; logged for reproducibility)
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

## B2 — Real robot (deferred by design)
Nothing was run on a real TurtleBot 4. `config/executor_real.yaml` is configuration only; see
`REAL_ROBOT_TODO.md`.

## B3 — Human participants (not possible here)
No participant data. The study page and analysis run; results in `results/study/` are SYNTHETIC.
