# Assumptions

One line each: assumption — reason.

- Reused the existing conda env `hri` at ~/miniconda3/envs/hri (Python 3.10.22) and only pip-installed scikit-learn and ruff — Miniconda was already installed; Python 3.10 matches ROS 2 Humble so rclpy imports inside the env after `source /opt/ros/humble/setup.bash`.
- Hypotheses H1–H3 copied from section 2 of the proposal Google Doc "Proposal HRI – Làm rõ đích điều hướng cho TurtleBot4" (translated to English in README/report) — the prompt contained a placeholder instead of the text.
- Cases (data/dev.json 36 = 24/8/4, data/test.json 45 = 30/10/5) were written blind from the map by the project author's tooling (scripts/write_cases.py), not by independent annotators — no annotators available; stated as a limitation in the report.
- Validator passed on the first run for both splits; no case was edited, added or dropped. data/test.json frozen as data/test.sha256 on 2026-11-30 — record any later change below this line with its reason.
- "Ambiguous" plausibility (R4) is judged from the annotated candidate set, not from the grounder — so the validator cannot be tuned to the method; the grounder is only used for the clear-margin (R5) and no-match (R6) rules, as the task specifies.
- Each case may list `unknown_attrs` (attributes the simulated user does not know, answered "I don't know") — the proposal says each case defines what the user knows.
- Place poses in data/places.yaml are PLACEHOLDERS (synthetic floor-plan coordinates) — to be replaced with poses recorded in the real Nav2 map via scripts/export_poses.py.
- The map has 2 floors (task spec) although the proposal says one floor; the simulator world is single-floor, so `floor` is a semantic attribute only in simulation.
- Grounding parameters (n-gram range 2-4, alias bonus 0.3, attribute bonus 0.15, min_match 0.45, max 5 candidates, candidate margin 0.35) were set a priori from the map and generic example strings before any case was grounded; they are not tuned — keeps the frozen validator thresholds independent of the test set.
- Article "a" is dropped from the TF-IDF phrase unless it is the last word ("meeting room a") — otherwise "a meeting room" favours Meeting Room A.
- Candidate set = places with s_i >= max(min_match, s_max - cand_margin), at most 5; the belief, answer domain A_q and IG are defined over this set — keeps P(a|i,q) normalised.
- Answer options A_q = distinct values of q over the candidate set; an attribute "splits" if candidates with p_i >= 0.05 take >= 2 values — the spec's "attribute that splits the current candidates".
- Simulated user answers "I don't know" if its true value is not among the offered options or the target is None (no_match) — the user cannot give a value that is not offered.
- B and C share the stopping rule exactly: B asks the first attribute in its order that splits the candidates AND has IG > delta — "same stopping rule as C".
- D uses the same IG selection (with model eps) as C; only the update differs (hard filter) — isolates the role of the noise model.
- A acts on argmax immediately regardless of tau_floor — proposal: "choose the highest-scoring goal right after a valid command".
- CHANGE (2026-11-30, before any test run): grounding revised once after inspecting DEV grounding output only — attribute phrases are stripped from indexed place strings and attr_bonus 0.15 -> 0.25 (attribute-only commands like "something near the stairs upstairs" were matching aliases such as "upstairs toilets"). Re-validating test with the revised grounder flagged t42 "go to the parking garage" (R6: matched storage_room at 0.45 = min_match); its command was replaced by "take me to the bike shed" (still a place absent from the map) and data/test.sha256 re-frozen. No other case changed. No method output on test had been computed.
- Calibration tie-break: among equal dev objective, prefer fewer turns, fewer wrong goals, then the higher tau and smaller delta — conservative choice.
- Model eps grid on dev {0.03, 0.05, 0.08, 0.15, 0.3} excludes the test eps_true levels {0, 0.1, 0.2}, and the dev pilot user noise (eps 0.05, p_unknown 0.05) is not a test level — avoids the model eps trivially matching the world noise (proposal 4.3).
- Dev selection objective U = accuracy - 0.5*wrong_goal_rate - 0.05*turns — a wrong goal is worse than asking or not acting (proposal: reduce wrong-goal rate); weights chosen a priori.
- tau_floor = 0.5 and max_turns = 2 fixed (not tuned) — proposal fixes the 2-question limit; tau_floor 0.5 means "more likely than all alternatives combined".
- Study: each participant gets ONE of the 24 fixed orders for B (from their code) instead of the dev-selected order — with B-dev, B and C trees were identical in 20 of 22 eligible dev situations, so the study would show no contrast; H3 concerns fixed-order questioning in general (offline analogue: B-mean). `--b-order` pins one order.
- Study situations: 12 dev ambiguous cases ranked by how many fixed orders differ from C (most contrast first) — situations where every order asks what C asks cannot inform H3; disclosed in study/build_study.py and README.
- Study floor map is a schematic drawn by wing (north/south/west/east), not from the placeholder poses — consistent with the "which wing" questions; labelled "placeholder".
- Study Likert items are 7-point (1 = strongly disagree … 7 = strongly agree); preference asks "Robot 1 / Robot 2 / no difference" (block order, mapped to conditions in the code).
- Simulator: maze world + maze.yaml map (warehouse needs Fuel downloads that hung); sim goal poses are auto-sampled free-space PLACEHOLDERS within 6 m of the spawn point (scripts/export_poses.py auto); `floor` has no physical meaning in the sim.
- run_sim initialises AMCL from Gazebo's ground-truth robot pose (simulation-only shortcut; on the real robot the operator sets the initial pose in RViz).
- run_sim uses ε_true = 0, p_unknown = 0 for the 10-case subset (t01 t04 t08 t13 t17 t20 t31 t33 t36 t41: 6 ambiguous, 3 clear, 1 no-match, fixed before running) — the sim run tests Nav2 execution, not the noise conditions.
