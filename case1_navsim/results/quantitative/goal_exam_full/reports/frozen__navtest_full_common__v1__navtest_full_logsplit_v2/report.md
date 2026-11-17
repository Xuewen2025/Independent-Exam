# Goal Exam report (navtest_full)

- calibration: `navtest_full_logsplit_v2_cal_v1` (frozen; reference = CV, EgoMLP, TransFuser, human, PDM-Closed; anchors never ranked)
- exam run: `frozen__navtest_full_common__v1`  (composer model: ['openai/gpt-6-luna'])
- frozen exam: `navtest_full_common` v1 (sha256 `11e044dc89503529…`, verified against the manifest before scoring)
- scored scenes: 6069 (evaluation; scene split: navtest_full_logsplit_v2)
- Goal scores use the common exam only; independent extensions are supplementary.
- Exam confidence C_g = C_facet x C_scenario x C_method [x C_stability for frozen exams] (common exam; see goal_exam/evaluator/scorer.py). Precision (95% log-bootstrap CI half-width) and the separable-pair rate are reported separately, not multiplied in.

## Comfort

| planner | PDMS | comfort score | exam confidence | longitudinal_smoothness | lateral_smoothness | oscillation |
|---|---|---|---|---|---|---|
| constant_velocity | 0.207 | 72.2 | 1.00 | 44.5 | 88.4 | 83.7 |
| diffusiondrive | 0.881 | 45.1 | 1.00 | 52.4 | 41.0 | 41.9 |
| diffusiondrive_v2 | 0.912 | 31.3 | 1.00 | 16.4 | 37.5 | 39.9 |
| ego_status_mlp | 0.655 | 50.5 | 1.00 | 63.7 | 44.8 | 43.1 |
| ltf | 0.841 | 45.5 | 1.00 | 56.3 | 39.0 | 41.2 |
| recogdrive_il | 0.864 | 44.1 | 1.00 | 52.7 | 39.8 | 39.6 |
| recogdrive_rl | 0.905 | 28.0 | 1.00 | 12.7 | 35.1 | 36.4 |
| transfuser | 0.834 | 46.3 | 1.00 | 54.4 | 41.6 | 42.8 |

| planner | C_facet | C_scenario | C_method | C_stability | precision (CI half-width) | score range over member runs | uncovered facets | families without evidence |
|---|---|---|---|---|---|---|---|---|
| constant_velocity | 1.00 | 1.00 | 1.00 | 1.00 | ±1.28 | 72.2 – 73.3 | - | - |
| diffusiondrive | 1.00 | 1.00 | 1.00 | 1.00 | ±2.20 | 44.9 – 45.1 | - | - |
| diffusiondrive_v2 | 1.00 | 1.00 | 1.00 | 1.00 | ±1.46 | 30.6 – 31.3 | - | - |
| ego_status_mlp | 1.00 | 1.00 | 1.00 | 1.00 | ±1.72 | 49.9 – 50.5 | - | - |
| ltf | 1.00 | 1.00 | 1.00 | 1.00 | ±2.12 | 45.3 – 45.5 | - | - |
| recogdrive_il | 1.00 | 1.00 | 1.00 | 1.00 | ±1.83 | n/a | - | - |
| recogdrive_rl | 1.00 | 1.00 | 1.00 | 1.00 | ±1.70 | n/a | - | - |
| transfuser | 1.00 | 1.00 | 1.00 | 1.00 | ±1.97 | 46.3 – 47.0 | - | - |

- exam separable-pair rate: 0.96 (27/28 planner pairs; log bootstrap P(a > b) >= 0.975 or <= 0.025)

Common-exam redundancy (reported separately, never blended):

| pair | R_semantic | relation | R_empirical (abs Spearman) |
|---|---|---|---|
| heading_jitter vs lat_jerk_rms | 0.46 | shared_principle | 0.86 |
| heading_jitter vs lon_jerk_rms | 0.03 | distinct | 0.02 |
| lat_jerk_rms vs lon_jerk_rms | 0.07 | distinct | 0.02 |

### constant_velocity -- evidence matrix (raw mean / normalized score per family)

- [common] **lon_jerk_rms** (longitudinal_smoothness) score 44.5 -- acceleration: 0.676 / 43 (n=1468); braking: 0.663 / 39 (n=1684); stop_and_go: 0.595 / 51 (n=836)
- [common] **lat_jerk_rms** (lateral_smoothness) score 88.4 -- curve: 1.63e-10 / 88 (n=1667); lane_change: 3.92e-10 / 89 (n=741)
- [common] **heading_jitter** (oscillation) score 83.7 -- curve: 8.34e-11 / 80 (n=1667); lane_change: 1.47e-10 / 88 (n=741)
- [extension] **curvature_variation** (oscillation) score 88.1 -- curve: 3.58e-12 / 88 (n=1530); lane_change: 3.51e-12 / 88 (n=740)
- [extension] **lon_accel_rms** (longitudinal_smoothness) score 89.2 -- acceleration: 0.172 / 89 (n=1468); braking: 0.168 / 88 (n=1684); stop_and_go: 0.151 / 90 (n=836)

### diffusiondrive -- evidence matrix (raw mean / normalized score per family)

- [common] **lon_jerk_rms** (longitudinal_smoothness) score 52.4 -- acceleration: 0.516 / 54 (n=1468); braking: 0.443 / 53 (n=1684); stop_and_go: 0.547 / 50 (n=836)
- [common] **lat_jerk_rms** (lateral_smoothness) score 41.0 -- curve: 0.913 / 40 (n=1667); lane_change: 0.675 / 42 (n=741)
- [common] **heading_jitter** (oscillation) score 41.9 -- curve: 0.408 / 43 (n=1667); lane_change: 0.267 / 41 (n=741)
- [extension] **curvature_variation** (oscillation) score 39.2 -- curve: 0.0268 / 40 (n=1667); lane_change: 0.0098 / 39 (n=741)

### diffusiondrive_v2 -- evidence matrix (raw mean / normalized score per family)

- [common] **lon_jerk_rms** (longitudinal_smoothness) score 16.4 -- acceleration: 1.42 / 15 (n=1468); braking: 1.02 / 16 (n=1684); stop_and_go: 1.38 / 17 (n=836)
- [common] **lat_jerk_rms** (lateral_smoothness) score 37.5 -- curve: 0.976 / 38 (n=1667); lane_change: 0.757 / 37 (n=741)
- [common] **heading_jitter** (oscillation) score 39.9 -- curve: 0.442 / 40 (n=1667); lane_change: 0.265 / 40 (n=741)
- [extension] **curvature_variation** (oscillation) score 41.8 -- curve: 0.0245 / 44 (n=1667); lane_change: 0.00952 / 40 (n=741)
- [extension] **lon_accel_rms** (longitudinal_smoothness) score 29.4 -- acceleration: 1.1 / 27 (n=1468); braking: 0.915 / 33 (n=1684); stop_and_go: 1.06 / 28 (n=836)

### ego_status_mlp -- evidence matrix (raw mean / normalized score per family)

- [common] **lon_jerk_rms** (longitudinal_smoothness) score 63.7 -- acceleration: 0.443 / 63 (n=1468); braking: 0.345 / 70 (n=1684); stop_and_go: 0.475 / 58 (n=836)
- [common] **lat_jerk_rms** (lateral_smoothness) score 44.8 -- curve: 0.757 / 47 (n=1667); lane_change: 0.735 / 42 (n=741)
- [common] **heading_jitter** (oscillation) score 43.1 -- curve: 0.344 / 46 (n=1667); lane_change: 0.299 / 40 (n=741)
- [extension] **curvature_variation** (oscillation) score 44.1 -- curve: 0.0225 / 47 (n=1662); lane_change: 0.0101 / 41 (n=741)

### ltf -- evidence matrix (raw mean / normalized score per family)

- [common] **lon_jerk_rms** (longitudinal_smoothness) score 56.3 -- acceleration: 0.499 / 57 (n=1468); braking: 0.412 / 59 (n=1684); stop_and_go: 0.523 / 53 (n=836)
- [common] **lat_jerk_rms** (lateral_smoothness) score 39.0 -- curve: 0.92 / 39 (n=1667); lane_change: 0.737 / 39 (n=741)
- [common] **heading_jitter** (oscillation) score 41.2 -- curve: 0.419 / 42 (n=1667); lane_change: 0.278 / 40 (n=741)
- [extension] **lon_accel_rms** (longitudinal_smoothness) score 39.1 -- acceleration: 0.877 / 42 (n=1468); braking: 0.846 / 38 (n=1684); stop_and_go: 0.907 / 37 (n=836)

### recogdrive_il -- evidence matrix (raw mean / normalized score per family)

- [common] **lon_jerk_rms** (longitudinal_smoothness) score 52.7 -- acceleration: 0.514 / 54 (n=1468); braking: 0.456 / 52 (n=1684); stop_and_go: 0.526 / 52 (n=836)
- [common] **lat_jerk_rms** (lateral_smoothness) score 39.8 -- curve: 0.937 / 39 (n=1667); lane_change: 0.7 / 40 (n=741)
- [common] **heading_jitter** (oscillation) score 39.6 -- curve: 0.447 / 40 (n=1667); lane_change: 0.28 / 39 (n=741)

### recogdrive_rl -- evidence matrix (raw mean / normalized score per family)

- [common] **lon_jerk_rms** (longitudinal_smoothness) score 12.7 -- acceleration: 0.938 / 17 (n=1468); braking: 1.07 / 11 (n=1684); stop_and_go: 1.14 / 9 (n=836)
- [common] **lat_jerk_rms** (lateral_smoothness) score 35.1 -- curve: 1.04 / 36 (n=1667); lane_change: 0.806 / 34 (n=741)
- [common] **heading_jitter** (oscillation) score 36.4 -- curve: 0.488 / 38 (n=1667); lane_change: 0.314 / 35 (n=741)

### transfuser -- evidence matrix (raw mean / normalized score per family)

- [common] **lon_jerk_rms** (longitudinal_smoothness) score 54.4 -- acceleration: 0.512 / 55 (n=1468); braking: 0.414 / 58 (n=1684); stop_and_go: 0.547 / 50 (n=836)
- [common] **lat_jerk_rms** (lateral_smoothness) score 41.6 -- curve: 0.921 / 39 (n=1667); lane_change: 0.635 / 44 (n=741)
- [common] **heading_jitter** (oscillation) score 42.8 -- curve: 0.408 / 43 (n=1667); lane_change: 0.248 / 43 (n=741)
- [extension] **curvature_variation** (oscillation) score 39.0 -- curve: 0.0277 / 38 (n=1667); lane_change: 0.00943 / 40 (n=741)

## Safety

| planner | PDMS | safety score | exam confidence | risk_exposure | interaction_burden | recoverability |
|---|---|---|---|---|---|---|
| constant_velocity | 0.207 | 38.9 | 0.87 | 29.1 | 45.9 | 41.8 |
| diffusiondrive | 0.881 | 56.7 | 0.87 | 58.8 | 51.2 | 60.1 |
| diffusiondrive_v2 | 0.912 | 55.8 | 0.87 | 58.5 | 51.2 | 57.6 |
| ego_status_mlp | 0.655 | 51.9 | 0.87 | 51.3 | 51.0 | 53.4 |
| ltf | 0.841 | 56.1 | 0.87 | 58.3 | 51.0 | 58.8 |
| recogdrive_il | 0.864 | 56.7 | 0.87 | 58.7 | 50.7 | 60.6 |
| recogdrive_rl | 0.905 | 55.9 | 0.87 | 58.5 | 49.7 | 59.6 |
| transfuser | 0.834 | 56.0 | 0.87 | 58.9 | 51.0 | 58.2 |

| planner | C_facet | C_scenario | C_method | C_stability | precision (CI half-width) | score range over member runs | uncovered facets | families without evidence |
|---|---|---|---|---|---|---|---|---|
| constant_velocity | 1.00 | 1.00 | 1.00 | 0.87 | ±2.71 | 38.7 – 44.9 | - | - |
| diffusiondrive | 1.00 | 1.00 | 1.00 | 0.87 | ±2.15 | 55.3 – 56.9 | - | - |
| diffusiondrive_v2 | 1.00 | 1.00 | 1.00 | 0.87 | ±1.96 | 54.6 – 56.0 | - | - |
| ego_status_mlp | 1.00 | 1.00 | 1.00 | 0.87 | ±2.60 | 51.9 – 52.7 | - | - |
| ltf | 1.00 | 1.00 | 1.00 | 0.87 | ±2.14 | 54.8 – 56.2 | - | - |
| recogdrive_il | 1.00 | 1.00 | 1.00 | 0.87 | ±2.30 | n/a | - | - |
| recogdrive_rl | 1.00 | 1.00 | 1.00 | 0.87 | ±2.20 | n/a | - | - |
| transfuser | 1.00 | 1.00 | 1.00 | 0.87 | ±2.29 | 54.6 – 56.1 | - | - |

- exam separable-pair rate: 0.71 (20/28 planner pairs; log bootstrap P(a > b) >= 0.975 or <= 0.025)

Common-exam redundancy (reported separately, never blended):

| pair | R_semantic | relation | R_empirical (abs Spearman) |
|---|---|---|---|
| imposed_agent_deceleration vs pet_min | 0.25 | partial_overlap | 0.12 |
| imposed_agent_deceleration vs recovery_margin | 0.39 | partial_overlap | 0.26 |
| pet_min vs recovery_margin | 0.22 | partial_overlap | 0.41 |

### constant_velocity -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 29.1 -- crossing: 0.919 / 32 (n=648); cut_in: 0.9 / 30 (n=152); following: 0.575 / 26 (n=1908); merge: 0.812 / 29 (n=1002)
- [common] **imposed_agent_deceleration** (interaction_burden) score 45.9 -- crossing: 2.72 / 42 (n=736); cut_in: 1.57 / 49 (n=232); dense_interaction: 2.41 / 46 (n=1791); merge: 2.42 / 46 (n=1544)
- [common] **recovery_margin** (recoverability) score 41.8 -- cut_in: 8.58 / 53 (n=232); dense_interaction: 2.47 / 37 (n=1791); following: -2.81 / 30 (n=2258); merge: 14.2 / 46 (n=1544)
- [extension] **perturbation_failure_rate** (recoverability) score 30.1 -- crossing: 0.603 / 31 (n=736); cut_in: 0.665 / 31 (n=232); dense_interaction: 0.563 / 31 (n=1791); merge: 0.673 / 28 (n=1544)

### diffusiondrive -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 58.8 -- crossing: 1.81 / 56 (n=718); cut_in: 1.96 / 57 (n=173); following: 2.2 / 64 (n=1394); merge: 1.89 / 58 (n=964)
- [common] **imposed_agent_deceleration** (interaction_burden) score 51.2 -- crossing: 1.46 / 50 (n=736); cut_in: 0.821 / 52 (n=232); dense_interaction: 1.26 / 52 (n=1791); merge: 1.42 / 51 (n=1544)
- [common] **recovery_margin** (recoverability) score 60.1 -- cut_in: 3.49 / 61 (n=232); dense_interaction: 7.6 / 62 (n=1791); following: 3.33 / 64 (n=2258); merge: 16.2 / 54 (n=1544)
- [extension] **perturbation_failure_rate** (recoverability) score 61.5 -- crossing: 0.101 / 60 (n=736); cut_in: 0.142 / 62 (n=232); dense_interaction: 0.0852 / 62 (n=1791); merge: 0.153 / 62 (n=1544)

### diffusiondrive_v2 -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 58.5 -- crossing: 1.81 / 57 (n=710); cut_in: 1.89 / 55 (n=170); following: 2.24 / 65 (n=1397); merge: 1.87 / 58 (n=982)
- [common] **imposed_agent_deceleration** (interaction_burden) score 51.2 -- crossing: 1.48 / 50 (n=736); cut_in: 0.899 / 52 (n=232); dense_interaction: 1.33 / 52 (n=1791); merge: 1.55 / 51 (n=1544)
- [common] **recovery_margin** (recoverability) score 57.6 -- cut_in: 3.14 / 59 (n=232); dense_interaction: 6.76 / 59 (n=1791); following: 2.53 / 60 (n=2258); merge: 14.8 / 52 (n=1544)
- [extension] **ego_evasive_severity** (interaction_burden) score 52.2 -- crossing: 2.49 / 50 (n=736); cut_in: 2.14 / 56 (n=232); dense_interaction: 1.78 / 53 (n=1791); following: 1.8 / 52 (n=2258); merge: 2.18 / 50 (n=1544)
- [extension] **proximity_risk_exposure** (risk_exposure) score 55.3 -- crossing: 0.401 / 56 (n=736); cut_in: 0.405 / 57 (n=232); dense_interaction: 0.841 / 56 (n=1791); following: 0.64 / 55 (n=2258); merge: 0.376 / 53 (n=1544)

### ego_status_mlp -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 51.3 -- crossing: 1.56 / 49 (n=691); cut_in: 1.59 / 48 (n=175); following: 2 / 59 (n=1431); merge: 1.55 / 49 (n=1012)
- [common] **imposed_agent_deceleration** (interaction_burden) score 51.0 -- crossing: 1.47 / 50 (n=736); cut_in: 0.906 / 53 (n=232); dense_interaction: 1.36 / 51 (n=1791); merge: 1.62 / 50 (n=1544)
- [common] **recovery_margin** (recoverability) score 53.4 -- cut_in: 2.43 / 53 (n=232); dense_interaction: 5.92 / 56 (n=1791); following: 1.93 / 57 (n=2258); merge: 13.2 / 48 (n=1544)
- [extension] **perturbation_failure_rate** (recoverability) score 50.0 -- crossing: 0.317 / 47 (n=736); cut_in: 0.419 / 46 (n=232); dense_interaction: 0.19 / 55 (n=1791); following: 0.175 / 56 (n=2258); merge: 0.395 / 46 (n=1544)
- [extension] **ego_evasive_severity** (interaction_burden) score 52.2 -- crossing: 2.98 / 50 (n=736); cut_in: 3.14 / 51 (n=232); dense_interaction: 2.34 / 54 (n=1791); following: 2.21 / 56 (n=2258); merge: 2.7 / 50 (n=1544)

### ltf -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 58.3 -- crossing: 1.81 / 56 (n=725); cut_in: 1.93 / 57 (n=181); following: 2.18 / 63 (n=1412); merge: 1.86 / 57 (n=966)
- [common] **imposed_agent_deceleration** (interaction_burden) score 51.0 -- crossing: 1.45 / 49 (n=736); cut_in: 0.854 / 52 (n=232); dense_interaction: 1.27 / 51 (n=1791); merge: 1.42 / 51 (n=1544)
- [common] **recovery_margin** (recoverability) score 58.8 -- cut_in: 2.92 / 58 (n=232); dense_interaction: 7.16 / 61 (n=1791); following: 2.99 / 62 (n=2258); merge: 15.5 / 54 (n=1544)
- [extension] **perturbation_failure_rate** (recoverability) score 59.3 -- crossing: 0.132 / 57 (n=736); cut_in: 0.188 / 59 (n=232); dense_interaction: 0.101 / 61 (n=1791); merge: 0.19 / 59 (n=1544)

### recogdrive_il -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 58.7 -- crossing: 1.79 / 56 (n=718); cut_in: 1.97 / 58 (n=178); following: 2.2 / 64 (n=1358); merge: 1.9 / 58 (n=960)
- [common] **imposed_agent_deceleration** (interaction_burden) score 50.7 -- crossing: 1.47 / 49 (n=736); cut_in: 0.835 / 52 (n=232); dense_interaction: 1.27 / 51 (n=1791); merge: 1.42 / 51 (n=1544)
- [common] **recovery_margin** (recoverability) score 60.6 -- cut_in: 3.23 / 61 (n=232); dense_interaction: 7.71 / 62 (n=1791); following: 3.4 / 65 (n=2258); merge: 16.3 / 55 (n=1544)

### recogdrive_rl -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 58.5 -- crossing: 1.81 / 57 (n=715); cut_in: 1.98 / 58 (n=184); following: 2.18 / 63 (n=1374); merge: 1.82 / 56 (n=981)
- [common] **imposed_agent_deceleration** (interaction_burden) score 49.7 -- crossing: 1.59 / 49 (n=736); cut_in: 0.897 / 50 (n=232); dense_interaction: 1.4 / 49 (n=1791); merge: 1.59 / 50 (n=1544)
- [common] **recovery_margin** (recoverability) score 59.6 -- cut_in: 2.86 / 59 (n=232); dense_interaction: 7.3 / 62 (n=1791); following: 3.26 / 65 (n=2258); merge: 14.8 / 53 (n=1544)

### transfuser -- evidence matrix (raw mean / normalized score per family)

- [common] **pet_min** (risk_exposure) score 58.9 -- crossing: 1.8 / 56 (n=720); cut_in: 2 / 59 (n=177); following: 2.18 / 63 (n=1393); merge: 1.87 / 57 (n=968)
- [common] **imposed_agent_deceleration** (interaction_burden) score 51.0 -- crossing: 1.48 / 49 (n=736); cut_in: 0.814 / 52 (n=232); dense_interaction: 1.26 / 51 (n=1791); merge: 1.46 / 51 (n=1544)
- [common] **recovery_margin** (recoverability) score 58.2 -- cut_in: 2.93 / 57 (n=232); dense_interaction: 7.02 / 60 (n=1791); following: 3.03 / 63 (n=2258); merge: 15.6 / 53 (n=1544)
- [extension] **perturbation_failure_rate** (recoverability) score 59.5 -- crossing: 0.119 / 59 (n=736); cut_in: 0.199 / 59 (n=232); dense_interaction: 0.105 / 60 (n=1791); following: 0.1 / 61 (n=2258); merge: 0.198 / 58 (n=1544)

## Robustness (supplementary; GoalScore above is unchanged)

- 95% CI: 1000 bootstrap draws resampling LOGS (seed 0). Groups: planners ordered by score; a new group starts only when the next planner is significantly below every member of the current one (two-sided 5%).

### Safety: mean vs tail

CVaR10 = mean normalized score of each planner's worst 10% scenes (per metric x family, then averaged like GoalScore; higher = better). Tail rate = share of scenes worse than the reference population's worst 10% (reference = 10%; lower = better).

| planner | safety score [CI] | CVaR10 | tail rate % [CI] |
|---|---|---|---|
| constant_velocity | 38.9 [36.2, 41.6] | 4.8 | 23.5 [20.9, 26.2] |
| diffusiondrive | 56.7 [54.5, 58.8] | 13.8 | 3.5 [2.4, 4.7] |
| diffusiondrive_v2 | 55.8 [53.7, 57.6] | 12.2 | 4.6 [3.5, 5.7] |
| ego_status_mlp | 51.9 [49.2, 54.4] | 7.0 | 8.9 [6.9, 11.1] |
| ltf | 56.1 [53.8, 58.1] | 12.4 | 4.4 [3.3, 5.6] |
| recogdrive_il | 56.7 [54.3, 58.9] | 13.5 | 3.7 [2.4, 5.0] |
| recogdrive_rl | 55.9 [53.7, 58.1] | 13.1 | 4.0 [2.7, 5.4] |
| transfuser | 56.0 [53.6, 58.2] | 12.6 | 4.2 [3.1, 5.4] |

- safety score groups: {diffusiondrive, recogdrive_il} > {ltf, transfuser, recogdrive_rl, diffusiondrive_v2} > ego_status_mlp > constant_velocity
- tail rate groups (best first): {diffusiondrive, recogdrive_il} > {recogdrive_rl, transfuser, ltf, diffusiondrive_v2} > ego_status_mlp > constant_velocity

### Comfort: competence-gated

Gate: NC = 1, DAC = 1, EP >= 0.5 (official PDMS sub-scores of the same scene). own = each planner on its own passing scenes; joint = the 3746 scenes that all of diffusiondrive, diffusiondrive_v2, ego_status_mlp, ltf, recogdrive_il, recogdrive_rl, transfuser pass (identical scene set).

| planner | gate pass rate | comfort (ungated) [CI] | comfort gated-own [CI] | comfort gated-joint [CI] |
|---|---|---|---|---|
| constant_velocity | 15.5% | 72.2 [70.9, 73.5] | 69.8 [67.0, 72.4] | not in joint set |
| diffusiondrive | 93.9% | 45.1 [42.9, 47.3] | 44.9 [42.8, 46.9] | 45.1 [43.0, 47.2] |
| diffusiondrive_v2 | 95.8% | 31.3 [29.7, 32.7] | 31.1 [29.7, 32.4] | 31.4 [29.6, 33.1] |
| ego_status_mlp | 70.2% | 50.5 [48.8, 52.2] | 50.3 [48.3, 52.3] | 50.1 [48.0, 52.2] |
| ltf | 89.6% | 45.5 [43.3, 47.6] | 45.0 [43.1, 47.1] | 45.4 [43.3, 47.5] |
| recogdrive_il | 92.2% | 44.1 [42.2, 45.9] | 43.9 [42.1, 45.6] | 44.2 [42.3, 46.0] |
| recogdrive_rl | 95.5% | 28.0 [26.3, 29.7] | 27.9 [26.2, 29.6] | 28.0 [26.3, 29.8] |
| transfuser | 88.9% | 46.3 [44.3, 48.2] | 45.8 [43.9, 47.8] | 46.0 [43.8, 48.1] |

- ungated groups: constant_velocity > ego_status_mlp > transfuser > {ltf, diffusiondrive} > recogdrive_il > diffusiondrive_v2 > recogdrive_rl
- gated-own groups: constant_velocity > ego_status_mlp > transfuser > {ltf, diffusiondrive} > recogdrive_il > diffusiondrive_v2 > recogdrive_rl
- gated-joint groups: constant_velocity > ego_status_mlp > {transfuser, ltf, diffusiondrive} > recogdrive_il > diffusiondrive_v2 > recogdrive_rl

Controller share (median per scene; raw = planner waypoints, sim = official LQR + bicycle execution, scored):

| planner | lon jerk raw / sim / added | lat jerk raw / sim / added | heading jitter raw / sim / added |
|---|---|---|---|
| constant_velocity | 1.12e-06 / 0.412 / +0.412 | 0 / 1.16e-10 / +1.16e-10 | 0 / 6.27e-11 / +6.27e-11 |
| diffusiondrive | 0.307 / 0.378 / +0.059 | 0.0588 / 0.159 / +0.0549 | 0.00194 / 0.0247 / +0.0145 |
| diffusiondrive_v2 | 0.755 / 0.95 / +0.168 | 0.21 / 0.241 / +0.00442 | 0.0466 / 0.0473 / -0.000331 |
| ego_status_mlp | 0.274 / 0.315 / +0.0181 | 0.147 / 0.17 / -0.00286 | 0.0535 / 0.0405 / -0.0112 |
| ltf | 0.28 / 0.352 / +0.0605 | 0.217 / 0.203 / -0.0174 | 0.099 / 0.0297 / -0.0449 |
| recogdrive_il | 0.337 / 0.384 / +0.0282 | 0.0769 / 0.163 / +0.0431 | 0.00748 / 0.0324 / +0.013 |
| recogdrive_rl | 0.931 / 0.787 / -0.154 | 0.146 / 0.321 / +0.107 | 0.0177 / 0.0965 / +0.0642 |
| transfuser | 0.285 / 0.347 / +0.057 | 0.188 / 0.171 / -0.00998 | 0.0686 / 0.0301 / -0.0259 |

## Diagnostics (not scored)

| planner | exec ADE [m] | exec max lat dev [m] | exec speed RMSE [m/s] | raw lon jerk RMS | sim lon jerk RMS |
|---|---|---|---|---|---|
| constant_velocity | 0.106 | 0.000 | 0.045 | 0.000 | 0.507 |
| diffusiondrive | 0.351 | 0.255 | 0.118 | 0.323 | 0.403 |
| diffusiondrive_v2 | 0.768 | 0.355 | 0.376 | 1.012 | 1.206 |
| ego_status_mlp | 0.357 | 0.280 | 0.107 | 0.299 | 0.332 |
| ltf | 0.394 | 0.296 | 0.120 | 0.294 | 0.379 |
| recogdrive_il | 0.342 | 0.256 | 0.119 | 0.369 | 0.409 |
| recogdrive_rl | 0.597 | 0.422 | 0.367 | 1.089 | 0.856 |
| transfuser | 0.382 | 0.282 | 0.120 | 0.297 | 0.371 |
