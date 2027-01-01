# Assumptions and design decisions

Decisions the proposal leaves open, and why they were made this way.

**Map and cases**
- One floor, 24 places, attributes type / area / landmark. The area is a wing; the landmark is the
  nearest one, and there are several stairwells and elevators. Base poses in `data/places.yaml` are
  placeholders; simulation uses floor-plan poses (`data/sim_poses.yaml`) and the field run uses poses
  taught with AMCL on the SLAM-scanned map (`data/field_poses.yaml`).
- Inside the ambiguity groups the most informative attribute differs on purpose (landmark for meeting
  rooms and offices, area for restrooms and printer rooms). A fixed order therefore cannot be best
  everywhere. On a map where one attribute always separates best, IG cannot beat the right fixed order.
- Dev has 40 cases (24/8/8). It has more no-match cases than the test mix because the no-match
  threshold is tuned on them.
- Test cases were written and frozen (2026-12-14) before any method ran on them. The validator uses no
  grounder: the previous version dropped no-match cases that TF-IDF accepted, which would favour C over E.
- Vietnamese aliases exist for common room types but no evaluation case uses them.

**Belief and decision**
- Below tau after the last question means "unresolved", as in proposal 4.3. The earlier code acted from
  p = 0.5 (`tau_floor`); that rule is gone.
- Candidates: score >= threshold and within 0.35 of the best, at most 5. Same rule for TF-IDF and LLM.
- TF-IDF and LLM scores have different scales, so each has its own T and threshold. tau, delta and eps
  are tuned for C and reused for B, D and E.
- The model eps grid on dev (0.03, 0.05, 0.08, 0.15, 0.3) excludes the evaluated noise levels.
- Dev objective: 1 for a right decision, -0.5 for a wrong goal, -0.05 per question (chosen a priori).
- If the attribute value of the target is not offered, or the user does not know it, the simulated user
  answers "I don't know".

**LLM**
- Regeneration adds the previous output and the validation errors to the request. Repeating the same
  request at temperature 0 (or from the cache) would return the same invalid output.
- The JSON schema fixes the structure only. Unknown ids, missing places and out-of-range scores are left
  to the validator, otherwise the "no output check" ablation would have nothing to measure.
- The cache, not temperature 0, makes runs repeatable. The current Claude API rejects `temperature`.
- An unreachable server is not a model failure: experiments stop on a missing cached response, while the
  demo and the ROS node fall back to TF-IDF.
- E decides "no match" from the scores, like the other conditions. The LLM's own label is only logged.
- E-nolist checks that ids exist but not that all places are listed, because the model has not seen them.
- F: questions must name an attribute and offer map values so that the simulated user can answer. It
  ends unresolved if its output stays invalid (it has no belief to fall back on).
- No server-side model fallback for Claude: every response must come from the named model.

**Study**
- The participant types the command, but the page is static, so it only checks that the text names the
  kind of place and then follows the tree computed for that kind. The typed text is recorded.
- Links `index.html?p=1`, `?p=2`, ... assign the four Latin-square groups in turn. Recruit a multiple of
  4 (16 or 20).
- B is one of the 6 fixed orders per participant. In 4 of the 12 situations (offices and printer rooms)
  only one attribute separates the rooms, so B and C ask the same question there.
- The floor map shows wings and landmarks, so the questions can be answered from it.

**Simulator**
- Pre-built map run (`scripts/sim_run.sh`): own office world generated from a floor plan that follows
  the wings and landmarks of the semantic map. The goal of a room is 1.05 m inside its door. The map is
  drawn from the plan, not recorded with SLAM; AMCL is initialised from Gazebo's ground truth. No answer
  noise, because this run tests Nav2 execution.
- Field rehearsal (`scripts/field.sh`): SLAM corridor scan from the dock without reading Gazebo ground
  truth for control, AMCL room tagging on the saved map, map/clearance/reachability check into
  `data/field_poses.yaml`, and live dialogue navigation with `config/nav2_field.yaml` (wider inflation
  and Regulated Pure Pursuit).
