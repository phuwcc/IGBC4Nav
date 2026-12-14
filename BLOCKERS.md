# Blockers

## B0 — LLM responses recorded for dev only (open)
The local model has been run on the 40 dev cases (grounding for E). Tuning with these responses and
recording the test split are still to do, so there are no E/F results. See "Recording LLM responses" in `README.md`.

## B1 — TurtleBot 4 simulator (all resolved; logged for reproducibility)
Environment: ROS 2 Humble, Ignition Gazebo Fortress 6.18, hybrid Intel + NVIDIA RTX A2000 laptop
(PRIME on-demand), NVIDIA driver 580.178.04. All work-arounds are built into `scripts/sim_up.sh`
and `clarify_nav/ros/launch/sim.launch.py`.

1. **Warehouse world hangs on Gazebo Fuel downloads** (TCP connection to the Fuel server stuck in
   SYN-SENT; 3 models missing from `~/.ignition/fuel`). Work-around: the bundled **maze** world and
   `maze.yaml` map, which need no downloads.
2. **Nav2 lifecycle bring-up hangs** ("failed to send response to
   /controller_server/change_state (timeout)"; `bt_navigator` stays unconfigured, so every goal is
   rejected). Work-arounds: Nav2 starts 45 s after the simulator (`nav2_delay`), and
   `sim_up.sh` runs `fastdds shm clean` first. Stale Fast DDS shared-memory segments left by
   killed runs (272 files in `/dev/shm`) made the lifecycle service calls hang; after cleaning,
   bring-up went through immediately. Cleaning alone was not reliable: in a later launch
   `gz_ros2_control` never received the robot description over a service call, so Gazebo
   stalled at start-up (no /clock). Final fix: Fast DDS runs **UDP-only**
   (`config/fastdds_udp.xml` via `FASTRTPS_DEFAULT_PROFILES_FILE`, set by `sim_up.sh` and by
   every ROS-side script through `scripts/_env.sh`); start-up, `sim_run.sh` and `sim_chat.sh`
   then worked end to end.
3. **Gazebo GUI stalled the server** after "libEGL warning: egl: failed to create dri2 screen".
   Work-around: run the server only (`-s`, `gui:=false` default) and set
   `IGN_GAZEBO_SYSTEM_PLUGIN_PATH` so `libign_ros2_control-system.so` loads.
4. **Root cause of 0/9 navigation: the GPU lidar returned garbage.** With Intel/Mesa rendering
   every `/scan` range was exactly 0.164 m (= `range_min`), with both Ogre 2 and Ogre 1. Nav2 then
   saw a wall 16 cm around the robot ("Trajectory Hits Obstacle", "Collision Ahead"), and AMCL
   could not match scans to the map and drifted 1–3 m. The map was never the problem: with a
   correct scan, 100% of scan points lie within 10 cm of a `maze.pgm` wall at the ground-truth
   pose, so the map frame equals the Gazebo world frame.
   Fix: render the sensors on the NVIDIA GPU (`__NV_PRIME_RENDER_OFFLOAD=1`,
   `__GLX_VENDOR_LIBRARY_NAME=nvidia`; ranges become 1.0–11.6 m) **and** set
   `__GL_THREADED_OPTIMIZATIONS=0`. Without that last variable the NVIDIA 580 driver segfaulted
   inside Gazebo (`libnvidia-glcore.so`, "Invalid permissions for mapped object") after a few
   minutes. Headless EGL (`--headless-rendering`) is broken both ways here: Mesa gives the constant
   0.164 m, and NVIDIA EGL segfaults. `NVIDIA=0 scripts/sim_up.sh` disables the GPU settings on
   other machines.
   After the fix goals are reached; current numbers are in `results/sim/`. Failed attempts before the fix are kept in `results/sim/attempts/`.

## B2 — Real robot (deferred by design)
Nothing was run on a real TurtleBot 4. `config/executor_real.yaml` is configuration only; see
`REAL_ROBOT_TODO.md`.

## B3 — Human participants (not possible here)
No participant data. The study page and analysis run; results in `results/study/` are SYNTHETIC.
