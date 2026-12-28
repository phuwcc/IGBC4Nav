# Blockers

## B0 — LLM responses (resolved)
Dev and test are recorded with `gemini-3.5-flash-lite`. The local Qwen3-4B model is recorded for dev only.

## B0b — Office world (one item open)
1. Gazebo hung at start-up with the original collision meshes of the furniture: plain boxes are used instead.
2. About 900 separate visuals gave a real-time factor of 0.14, because more than 20 simulated sensors redraw
   the scene. One merged mesh gives about 0.7.
3. A Wi-Fi reconnect during a run cut all ROS nodes off from each other. The simulator now uses the loopback
   interface only (`config/fastdds_udp.xml`, `IGN_IP`).
4. The robot lost its position (5 m off) because many rooms look alike. `config/localization_sim.yaml` uses
   more lidar beams and trusts them more; the largest
   error measured afterwards was 0.21 m.
5. **Open:** 3 of 18 goals failed (IT Helpdesk twice, Meeting Room B once). The controller reported "Failed to
   make progress" in the west corridor and where it meets the south corridor, about 0.5 m from the wall, with a correct
   position estimate. The cause is not confirmed; Nav2 runs with the stock TurtleBot 4 parameters. Next step:
   tune the inflation radius and the controller's path-following weights.
6. Field run (`scripts/field.sh`, SLAM scan of the same office): with the stock Nav2 file the robot stopped in
   doors ("Failed to make progress"). (a) Leaving the Mail Room, the path cut the door jamb and the robot
   ended inside the jamb's lethal zone. (b) At IT Helpdesk, Vision Lab and Phone Booth it stopped next to the
   door leaf that opens into the room. `config/nav2_field.yaml` (field run only) widens the inflation
   (0.45 -> 0.60 m, scaling 4.0 -> 2.5) and uses Regulated Pure Pursuit instead of DWB. On a bench
   drive through these six doors, all were reached. `scripts/sim_up.sh` still uses the stock file, so
   the recorded results in `results/sim/` are unchanged.
7. Sometimes Nav2 never became active because a lifecycle service response was lost
   ("failed to send response to /controller_server/change_state"). The field programs wait for
   `bt_navigator` to report "active" and exit with code 3 otherwise; `scripts/field.sh` then restarts the
   simulator once. The same exit code is used when simulation time does not advance at start-up
   (Gazebo stalled while `gz_ros2_control` waited for the robot description, as in B1).
8. Field run, SLAM drift: when the scan drove into every room, the SLAM pose slipped by 1.8-2.6 m
   (three runs, always just after the robot left Restroom 1), and loop closure did not repair it.
   A diagnosis drive along the same corridors without entering rooms kept the SLAM error at or below
   0.05 m, while the wheel odometry drifted by 1.9 m. The field run therefore scans the corridors
   only and tags the rooms afterwards with AMCL on the saved map (`experiments/field_teach.py`).
9. `scripts/sim_stop.sh` missed ROS nodes started as `/usr/bin/python3 /opt/ros/humble/lib/...`
   (e.g. `joint_state_publisher`); twelve of them had piled up over a day of runs. It now stops them.
10. Field programs created a new action client for every Nav2 goal. Sometimes Nav2 accepted and executed
   the goal, but its "accepted" reply was lost because the server had not yet discovered the new client
   (the same race as in 7), so the goal looked rejected. One client per action, kept for the whole
   run, fixed it.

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
