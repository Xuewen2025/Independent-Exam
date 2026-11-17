# Goal Exam report (navtest_full)

- calibration: `navtest_full_logsplit_v2_cal_gate_v1` (frozen; reference = CV, EgoMLP, TransFuser, human, PDM-Closed; anchors never ranked)
- exam run: `frozen__navtest_full_common__v1`  (composer model: ['openai/gpt-6-luna'])
- frozen exam: `navtest_full_common` v1 (sha256 `11e044dc89503529…`, verified against the manifest before scoring)
- scored scenes: 6069 (evaluation; scene split: navtest_full_logsplit_v2)
- Goal scores use the common exam only; independent extensions are supplementary.
- Exam confidence C_g = C_facet x C_scenario x C_method [x C_stability for frozen exams] (common exam; see goal_exam/evaluator/scorer.py). Precision (95% log-bootstrap CI half-width) and the separable-pair rate are reported separately, not multiplied in.

## Safety

| planner | PDMS | safety score | exam confidence | risk_exposure | interaction_burden | recoverability |
|---|---|---|---|---|---|---|
| constant_velocity | 0.207 | 39.6 (not comparable: progress_limited) | 0.69 | 29.2 | 54.2 | 35.3 |
| diffusiondrive | 0.881 | 56.1 | 0.87 | 56.6 | 50.3 | 61.3 |
| diffusiondrive_v2 | 0.912 | 54.7 | 0.87 | 55.6 | 50.3 | 58.2 |
| ego_status_mlp | 0.655 | 51.1 | 0.83 | 49.6 | 50.7 | 53.0 |
| ltf | 0.841 | 55.4 | 0.86 | 56.4 | 50.2 | 59.5 |
| recogdrive_il | 0.864 | 56.1 | 0.84 | 56.3 | 50.4 | 61.5 |
| recogdrive_rl | 0.905 | 55.4 | 0.87 | 56.1 | 48.9 | 61.1 |
| transfuser | 0.834 | 55.6 | 0.86 | 57.2 | 50.6 | 59.1 |

Progress gate (IE v2): a scene is scored only if the executed path reaches the gate ratio of the logged human path; frozen reference pass rate 0.866.

| planner | gate pass rate | C_progress | progress_limited |
|---|---|---|---|
| constant_velocity | 0.687 | 0.79 | yes |
| diffusiondrive | 0.869 | 1.00 | no |
| diffusiondrive_v2 | 0.865 | 1.00 | no |
| ego_status_mlp | 0.832 | 0.96 | no |
| ltf | 0.859 | 0.99 | no |
| recogdrive_il | 0.843 | 0.97 | no |
| recogdrive_rl | 0.870 | 1.00 | no |
| transfuser | 0.863 | 1.00 | no |

| planner | C_facet | C_scenario | C_method | C_stability | precision (CI half-width) | score range over member runs | uncovered facets | families without evidence |
|---|---|---|---|---|---|---|---|---|
| constant_velocity | 1.00 | 1.00 | 1.00 | 0.87 | ±3.08 | 39.3 – 45.8 | - | - |
| diffusiondrive | 1.00 | 1.00 | 1.00 | 0.87 | ±2.56 | 55.4 – 56.5 | - | - |
| diffusiondrive_v2 | 1.00 | 1.00 | 1.00 | 0.87 | ±2.18 | 54.2 – 55.3 | - | - |
| ego_status_mlp | 1.00 | 1.00 | 1.00 | 0.87 | ±2.91 | 51.1 – 52.1 | - | - |
| ltf | 1.00 | 1.00 | 1.00 | 0.87 | ±2.46 | 54.5 – 55.4 | - | - |
| recogdrive_il | 1.00 | 1.00 | 1.00 | 0.87 | ±2.58 | n/a | - | - |
| recogdrive_rl | 1.00 | 1.00 | 1.00 | 0.87 | ±2.40 | n/a | - | - |
| transfuser | 1.00 | 1.00 | 1.00 | 0.87 | ±2.58 | 54.8 – 55.7 | - | - |

- exam separable-pair rate: 0.64 (18/28 planner pairs; log bootstrap P(a > b) >= 0.975 or <= 0.025)

Common-exam redundancy (reported separately, never blended):

| pair | R_semantic | relation | R_empirical (abs Spearman) |
|---|---|---|---|
| imposed_agent_deceleration vs pet_min | 0.25 | partial_overlap | 0.12 |
| imposed_agent_deceleration vs recovery_margin | 0.39 | partial_overlap | 0.26 |
| pet_min vs recovery_margin | 0.22 | partial_overlap | 0.41 |

### constant_velocity -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 29.2 -- crossing: 1.05 / 32 (n=270); cut_in: 0.913 / 30 (n=90); following: 0.556 / 25 (n=1574); merge: 0.887 / 29 (n=588)
- [common] **imposed_agent_deceleration** (interaction_burden) score 54.2 -- crossing: 1.68 / 50 (n=315); cut_in: 0.656 / 59 (n=141); dense_interaction: 1.33 / 54 (n=1138); merge: 1.61 / 53 (n=961)
- [common] **recovery_margin** (recoverability) score 35.3 -- cut_in: 7.42 / 48 (n=141); dense_interaction: -1.82 / 27 (n=1138); following: -5.47 / 20 (n=1735); merge: 15.9 / 46 (n=961)
- [extension] **perturbation_failure_rate** (recoverability) score 18.0 -- crossing: 0.838 / 14 (n=315); cut_in: 0.835 / 20 (n=141); dense_interaction: 0.715 / 20 (n=1138); merge: 0.808 / 17 (n=961)

### diffusiondrive -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 56.6 -- crossing: 1.79 / 52 (n=595); cut_in: 1.96 / 57 (n=145); following: 2.17 / 62 (n=1109); merge: 1.87 / 55 (n=797)
- [common] **imposed_agent_deceleration** (interaction_burden) score 50.3 -- crossing: 1.36 / 48 (n=605); cut_in: 0.782 / 52 (n=189); dense_interaction: 1.25 / 50 (n=1506); merge: 1.34 / 51 (n=1338)
- [common] **recovery_margin** (recoverability) score 61.3 -- cut_in: 3.05 / 62 (n=189); dense_interaction: 7.93 / 63 (n=1506); following: 3.08 / 65 (n=1822); merge: 17.7 / 55 (n=1338)
- [extension] **perturbation_failure_rate** (recoverability) score 61.8 -- crossing: 0.109 / 60 (n=605); cut_in: 0.149 / 63 (n=189); dense_interaction: 0.0916 / 63 (n=1506); merge: 0.163 / 61 (n=1338)

### diffusiondrive_v2 -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 55.6 -- crossing: 1.77 / 52 (n=600); cut_in: 1.82 / 53 (n=130); following: 2.2 / 63 (n=1115); merge: 1.84 / 54 (n=823)
- [common] **imposed_agent_deceleration** (interaction_burden) score 50.3 -- crossing: 1.45 / 47 (n=605); cut_in: 0.834 / 53 (n=171); dense_interaction: 1.26 / 51 (n=1539); merge: 1.5 / 50 (n=1328)
- [common] **recovery_margin** (recoverability) score 58.2 -- cut_in: 2.32 / 58 (n=171); dense_interaction: 7.08 / 61 (n=1539); following: 2.26 / 61 (n=1853); merge: 15.8 / 52 (n=1328)
- [extension] **ego_evasive_severity** (interaction_burden) score 53.1 -- crossing: 2.69 / 49 (n=605); cut_in: 2.35 / 56 (n=171); dense_interaction: 1.82 / 55 (n=1539); following: 1.81 / 55 (n=1853); merge: 2.21 / 50 (n=1328)
- [extension] **proximity_risk_exposure** (risk_exposure) score 54.9 -- crossing: 0.382 / 54 (n=605); cut_in: 0.398 / 60 (n=171); dense_interaction: 0.834 / 56 (n=1539); following: 0.651 / 54 (n=1853); merge: 0.362 / 51 (n=1328)

### ego_status_mlp -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 49.6 -- crossing: 1.57 / 47 (n=475); cut_in: 1.6 / 49 (n=140); following: 1.96 / 57 (n=1217); merge: 1.53 / 46 (n=842)
- [common] **imposed_agent_deceleration** (interaction_burden) score 50.7 -- crossing: 1.39 / 49 (n=507); cut_in: 0.662 / 55 (n=184); dense_interaction: 1.31 / 50 (n=1455); merge: 1.61 / 49 (n=1313)
- [common] **recovery_margin** (recoverability) score 53.0 -- cut_in: 1.3 / 52 (n=184); dense_interaction: 5 / 56 (n=1455); following: 1.38 / 57 (n=1916); merge: 13.4 / 48 (n=1313)
- [extension] **perturbation_failure_rate** (recoverability) score 48.5 -- crossing: 0.369 / 43 (n=507); cut_in: 0.44 / 45 (n=184); dense_interaction: 0.21 / 55 (n=1455); following: 0.188 / 56 (n=1916); merge: 0.417 / 44 (n=1313)
- [extension] **ego_evasive_severity** (interaction_burden) score 52.1 -- crossing: 3.33 / 49 (n=507); cut_in: 3.37 / 50 (n=184); dense_interaction: 2.52 / 55 (n=1455); following: 2.36 / 57 (n=1916); merge: 2.81 / 50 (n=1313)

### ltf -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 56.4 -- crossing: 1.78 / 52 (n=584); cut_in: 1.91 / 57 (n=149); following: 2.17 / 62 (n=1129); merge: 1.86 / 55 (n=800)
- [common] **imposed_agent_deceleration** (interaction_burden) score 50.2 -- crossing: 1.44 / 47 (n=589); cut_in: 0.779 / 53 (n=186); dense_interaction: 1.26 / 50 (n=1488); merge: 1.4 / 50 (n=1331)
- [common] **recovery_margin** (recoverability) score 59.5 -- cut_in: 2.32 / 59 (n=186); dense_interaction: 7.34 / 62 (n=1488); following: 2.58 / 63 (n=1798); merge: 16.6 / 54 (n=1331)
- [extension] **perturbation_failure_rate** (recoverability) score 59.5 -- crossing: 0.144 / 57 (n=589); cut_in: 0.189 / 61 (n=186); dense_interaction: 0.11 / 61 (n=1488); merge: 0.201 / 59 (n=1331)

### recogdrive_il -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 56.3 -- crossing: 1.78 / 52 (n=569); cut_in: 1.9 / 56 (n=132); following: 2.18 / 62 (n=1037); merge: 1.87 / 55 (n=758)
- [common] **imposed_agent_deceleration** (interaction_burden) score 50.4 -- crossing: 1.37 / 48 (n=577); cut_in: 0.695 / 53 (n=167); dense_interaction: 1.26 / 50 (n=1420); merge: 1.3 / 51 (n=1300)
- [common] **recovery_margin** (recoverability) score 61.5 -- cut_in: 2.87 / 62 (n=167); dense_interaction: 7.69 / 63 (n=1420); following: 3.02 / 65 (n=1774); merge: 18.2 / 55 (n=1300)

### recogdrive_rl -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 56.1 -- crossing: 1.79 / 53 (n=604); cut_in: 1.9 / 56 (n=152); following: 2.19 / 63 (n=1042); merge: 1.82 / 53 (n=808)
- [common] **imposed_agent_deceleration** (interaction_burden) score 48.9 -- crossing: 1.49 / 47 (n=615); cut_in: 0.894 / 49 (n=187); dense_interaction: 1.36 / 49 (n=1446); merge: 1.48 / 50 (n=1338)
- [common] **recovery_margin** (recoverability) score 61.1 -- cut_in: 2.43 / 60 (n=187); dense_interaction: 7.93 / 64 (n=1446); following: 3.12 / 66 (n=1739); merge: 16.4 / 53 (n=1338)

### transfuser -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 57.2 -- crossing: 1.78 / 52 (n=595); cut_in: 2.04 / 60 (n=153); following: 2.14 / 62 (n=1106); merge: 1.86 / 55 (n=808)
- [common] **imposed_agent_deceleration** (interaction_burden) score 50.6 -- crossing: 1.38 / 48 (n=605); cut_in: 0.742 / 54 (n=194); dense_interaction: 1.25 / 50 (n=1477); merge: 1.4 / 50 (n=1348)
- [common] **recovery_margin** (recoverability) score 59.1 -- cut_in: 2.35 / 58 (n=194); dense_interaction: 7.14 / 62 (n=1477); following: 2.67 / 63 (n=1789); merge: 16.9 / 53 (n=1348)
- [extension] **perturbation_failure_rate** (recoverability) score 60.1 -- crossing: 0.123 / 59 (n=605); cut_in: 0.193 / 61 (n=194); dense_interaction: 0.113 / 61 (n=1477); following: 0.107 / 61 (n=1789); merge: 0.206 / 58 (n=1348)

## Robustness (supplementary; GoalScore above is unchanged)

- 95% CI: 1000 bootstrap draws resampling LOGS (seed 0). Groups: planners ordered by score; a new group starts only when the next planner is significantly below every member of the current one (two-sided 5%).

### Safety: mean vs tail

CVaR10 = mean normalized score of each planner's worst 10% scenes (per metric x family, then averaged like GoalScore; higher = better). Tail rate = share of scenes worse than the reference population's worst 10% (reference = 10%; lower = better).

| planner | safety score [CI] | CVaR10 | tail rate % [CI] |
|---|---|---|---|
| constant_velocity | 39.6 [36.3, 42.5] | 4.7 | 22.9 [20.0, 25.9] |
| diffusiondrive | 56.1 [53.3, 58.5] | 12.6 | 4.1 [2.7, 5.9] |
| diffusiondrive_v2 | 54.7 [52.3, 56.7] | 11.0 | 5.0 [3.7, 6.5] |
| ego_status_mlp | 51.1 [48.1, 53.9] | 6.5 | 9.6 [7.3, 12.3] |
| ltf | 55.4 [52.8, 57.7] | 11.2 | 5.0 [3.4, 6.7] |
| recogdrive_il | 56.1 [53.3, 58.5] | 12.5 | 4.2 [2.7, 6.0] |
| recogdrive_rl | 55.4 [52.8, 57.6] | 12.1 | 4.7 [3.2, 6.3] |
| transfuser | 55.6 [52.9, 58.1] | 11.8 | 4.6 [3.1, 6.2] |

- safety score groups: {recogdrive_il, diffusiondrive, transfuser, recogdrive_rl, ltf, diffusiondrive_v2} > ego_status_mlp > constant_velocity
- tail rate groups (best first): {diffusiondrive, recogdrive_il, transfuser, recogdrive_rl, ltf, diffusiondrive_v2} > ego_status_mlp > constant_velocity

## Diagnostics (not scored)

| planner | exec ADE [m] | exec max lat dev [m] | exec speed RMSE [m/s] | raw lon jerk RMS | sim lon jerk RMS |
|---|---|---|---|---|---|
| constant_velocity | 0.106 | 0.000 | 0.045 | nan | nan |
| diffusiondrive | 0.351 | 0.255 | 0.118 | nan | nan |
| diffusiondrive_v2 | 0.768 | 0.355 | 0.376 | nan | nan |
| ego_status_mlp | 0.357 | 0.280 | 0.107 | nan | nan |
| ltf | 0.394 | 0.296 | 0.120 | nan | nan |
| recogdrive_il | 0.342 | 0.256 | 0.119 | nan | nan |
| recogdrive_rl | 0.597 | 0.422 | 0.367 | nan | nan |
| transfuser | 0.382 | 0.282 | 0.120 | nan | nan |
