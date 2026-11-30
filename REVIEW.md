# Hostile review

Re-read of the repository as a sceptical reviewer. **Fixed** = changed in the code or documents;
**Open** = cannot be fixed here, stated as a limitation.

## 1. Leakage
| # | Finding | Where | Status |
|---|---|---|---|
| L1 | Policy, grounding, belief, question, map and config modules never mention test files, targets or world noise; `run_dialogue` has no target argument; calibration runs end to end with reads of `test.json` / `experiment.yaml` forbidden. | `tests/test_leakage.py` | Fixed (guarded by tests) |
| L2 | The validator runs the grounder on test commands (rules R5 clear margin, R6 no-match) *before* freezing. After the grounder was revised (on dev), t42 violated R6 and its command was replaced. The test text was therefore edited once with knowledge of grounder scores on that command. | `experiments/validate_cases.py`, `scripts/write_cases.py:152`, `ASSUMPTIONS.md` | Open: logged; only a validity violation, no method output was computed on test before the change |
| L3 | The same author wrote the alias dictionary (`data/places.yaml`) and the cases, so commands may use vocabulary the grounder knows ("copier", "loo", "wc"). This inflates grounding accuracy for every condition equally. | `data/places.yaml`, `scripts/write_cases.py` | Open (limitation in report) |
| L4 | Grounding was revised after inspecting dev grounding output (attribute-phrase stripping, attr_bonus 0.15→0.25). That is legitimate dev use, but dev is then no longer an unbiased estimate of grounding quality. | `clarify_nav/grounding.py`, `ASSUMPTIONS.md` | Open (stated) |
| L5 | B-best / B-worst are chosen on the test split. | `experiments/analyze.py:111-112` | Fixed: labelled as oracle bounds; B-dev (chosen on dev) is the fair baseline |
| L6 | Study situations come from dev, not test; the study selection prefers situations where B and C trees differ. | `study/build_study.py:99` | Fixed: rule documented in the docstring and README |

## 2. Circularity (model ε vs world ε_true)
| # | Finding | Where | Status |
|---|---|---|---|
| C1 | Model ε and world ε_true are separate parameters; the ε grid on dev {0.03, 0.05, 0.08, 0.15, 0.3} excludes the test ε_true levels {0, 0.1, 0.2}, and the dev pilot user (0.05) is not a test level. | `experiments/calibrate.py:40-43`, `config/experiment.yaml` | Fixed |
| C2 | The simulator's error process has the same *form* as the model (a wrong answer is uniform over the other offered options). The model is therefore correctly specified up to ε, which favours the Bayesian conditions over real users with structured confusions. | `clarify_nav/user_sim.py`, `clarify_nav/question.py::likelihood_matrix` | Open (threat to validity in report) |
| C3 | The selected ε = 0.03 is the lowest grid value, so the dev objective prefers a near-hard model; H2 is then tested with a model that is almost D. The exploratory sensitivity shows larger ε does not help either. | `data/frozen_params.yaml`, `experiments/sensitivity.py` | Open (reported; the sensitivity run is post-hoc and not used for selection) |
| C4 | The simulated user knows every attribute of the target except `unknown_attrs`; it never answers "none of these" and never gives a value that is not offered. | `clarify_nav/user_sim.py:48` | Open |

## 3. Baseline fairness
| # | Finding | Where | Status |
|---|---|---|---|
| F1 | B uses the same loop, belief, stopping rule (τ, δ, τ_floor, 2 turns) and Bayes update as C; only selection differs; all 24 orders are run and reported as B-dev / mean / best / worst. | `clarify_nav/policy.py:115`, `experiments/analyze.py` | Fixed |
| F2 | B skips attributes that do not split the candidates or have IG ≤ δ. That makes B an *adaptive* fixed order, a strong baseline that shrinks the room for C. A naive fixed order (asking non-splitting attributes too) would be weaker but strawman-like. | `clarify_nav/policy.py:115-125` | Open (design choice, stated in report §4.4) |
| F3 | IG ties are broken by the canonical attribute order (type, floor, area, landmark), which coincides with the dev-selected B order floor-type-area-landmark on most 2-candidate cases. Together with F2 this explains C ≡ B-dev in the τ sweep. | `clarify_nav/policy.py` (strict `>` in `select_question`) | Open (explained in report) |
| F4 | **Tie artifact favouring D**: τ_floor uses `>=`, so D acts on exact p = 0.5 ties (two candidates left after filtering) while C's soft posterior is ≈ 0.49 and returns "unresolved". D's accuracy edge over C largely comes from these coin flips (329 vs 94 tie-acts on test at T = 0.0852). | `clarify_nav/policy.py:183` | Open: the spec fixes `>=`; quantified by the exploratory τ_floor = 0.55 sensitivity, where C and D are equal |
| F5 | A acts on argmax regardless of τ_floor (proposal definition), so A's unresolved rate is 0 by construction; comparisons report accuracy, wrong-goal and unresolved together. | `clarify_nav/policy.py` | Fixed (all three reported) |

## 4. Statistics
| # | Finding | Where | Status |
|---|---|---|---|
| S1 | The unit of inference is the case (45, or 40 with a target), not the dialogue; seeds and p_unknown levels are averaged per case before the paired bootstrap. | `experiments/analyze.py` (`per_case`) | Fixed |
| S2 | McNemar is computed on dialogue pairs (case × seed × p_unknown). These are not independent within a case, so p-values are anti-conservative. | `experiments/analyze.py:270` | Open: labelled in the CI method string and in the report; the bootstrap CI is the primary inference |
| S3 | No multiple-comparison correction (5 comparisons × 3 metrics × 3 noise levels). | `experiments/analyze.py` | Open: report treats results as descriptive |
| S4 | Calibration: T was fitted on 31 cases; log-loss barely improves (0.645 → 0.589 vs the a-priori T = 0.1 at 0.590) and ECE gets *worse* than T = 1. p_max is not a calibrated probability. | `results/calibration/calibration.json` | Open (reported) |
| S5 | The H1 "turns at matched accuracy" table uses the coarse τ grid (11 points) and the minimum turns among τ values reaching an accuracy level, with no interpolation and no CI. The τ-sweep figure with bootstrap bands is the primary H1 evidence. | `experiments/analyze.py::sweep_analysis` | Open |
| S6 | Noise tables pool p_unknown ∈ {0, 0.1, 0.2}; per-cell results are in `table_cells.csv`. | `experiments/analyze.py` | Fixed (both provided) |
| S7 | Latency is the best of 3 runs on one laptop and excludes speech, UI and the user's thinking time. | `clarify_nav/runner.py::measure_latency` | Open (stated) |

## 5. Unbacked claims (checked)
| # | Claim risk | Status |
|---|---|---|
| U1 | Real-robot results | None exist. README, report and REAL_ROBOT_TODO state this; `executor_real.yaml` is config only. |
| U2 | Simulator results | Rows are labelled "simulation"; 9/9 goals reached in one noise-free run of 10 cases after the lidar rendering fix (BLOCKERS.md B1.4). Goal poses are auto-sampled placeholders on the maze map, so this shows the ROS 2 / Nav2 path works, not navigation performance of the method. |
| U3 | H3 / user preference | No human data. `results/study/` is SYNTHETIC; every output of `analyze_study.py` is labelled SYNTHETIC when synthetic codes are present. |
| U4 | Report numbers | Filled only from `results/` by `experiments/report.py`; unknown placeholders raise an error. |
| U5 | "C beats B" | Not claimed: the report states that H1 and H2 are not supported. |
