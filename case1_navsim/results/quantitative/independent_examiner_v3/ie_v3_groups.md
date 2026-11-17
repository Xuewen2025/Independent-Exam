# IE v3 group exams (x = 3 planners, y >= 3 metrics) on safety (6069 evaluation scenes)

Store `goal_exam_full_v3`, calibration `navtest_full_logsplit_v2_cal_v1_road`. 95% log-bootstrap CIs.

## A. Real training on PDMS, each in its own group exam

### DiffusionDrive -> DDv2 (group `grp3__diffusiondrive__diffusiondrive_v2__ltf`, exam: pet_min, imposed_agent_deceleration, recovery_margin)

| planner | PDMS | IE v3 (group) | IE v1 (common) |
|---|---|---|---|
| diffusiondrive | 88.52 [86.99, 89.87] | 56.57 [54.33, 58.59] | 56.72 [54.53, 58.83] |
| diffusiondrive_v2 | 91.85 [90.51, 93.05] | 55.65 [53.65, 57.55] | 55.77 [53.73, 57.64] |
| ltf | 84.30 [81.89, 86.48] | 55.82 [53.58, 57.85] | 56.05 [53.83, 58.11] |
| **Δ (after − before)** | +3.33 [+2.66, +4.16] | -0.92 [-1.78, -0.13] | -0.96 [-1.80, -0.16] |

### ReCogDrive IL -> RL (group `grp3__ltf__recogdrive_il__recogdrive_rl`, exam: pet_min, imposed_agent_deceleration, recovery_margin)

| planner | PDMS | IE v3 (group) | IE v1 (common) |
|---|---|---|---|
| ltf | 84.30 [81.89, 86.48] | 56.07 [53.82, 58.09] | 56.05 [53.83, 58.11] |
| recogdrive_il | 87.03 [85.34, 88.71] | 56.62 [54.29, 58.82] | 56.65 [54.31, 58.91] |
| recogdrive_rl | 91.19 [89.87, 92.44] | 55.88 [53.57, 57.97] | 55.93 [53.66, 58.07] |
| **Δ (after − before)** | +4.17 [+3.17, +5.28] | -0.73 [-1.14, -0.32] | -0.72 [-1.15, -0.28] |

## B. All group exams

| group | exam (metric / facet) | dropped facets | min vote freq. | scores |
|---|---|---|---|---|
| constant_velocity, diffusiondrive, diffusiondrive_v2 | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | constant_velocity 39.0, diffusiondrive 56.7, diffusiondrive_v2 55.9 |
| constant_velocity, diffusiondrive, ego_status_mlp | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.6 | constant_velocity 39.3, diffusiondrive 56.2, ego_status_mlp 50.5 |
| constant_velocity, diffusiondrive, ltf | ttc_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.4 | constant_velocity 40.6, diffusiondrive 56.5, ltf 55.3 |
| constant_velocity, diffusiondrive, recogdrive_il | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.6 | constant_velocity 43.7, diffusiondrive 55.3, recogdrive_il 55.1 |
| constant_velocity, diffusiondrive, recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | constant_velocity 39.0, diffusiondrive 56.7, recogdrive_rl 55.9 |
| constant_velocity, diffusiondrive, transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.6 | constant_velocity 38.8, diffusiondrive 56.4, transfuser 55.5 |
| constant_velocity, diffusiondrive_v2, ego_status_mlp | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | constant_velocity 45.5, diffusiondrive_v2 54.6, ego_status_mlp 52.8 |
| constant_velocity, diffusiondrive_v2, ltf | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | constant_velocity 46.0, diffusiondrive_v2 54.4, ltf 54.6 |
| constant_velocity, diffusiondrive_v2, recogdrive_il | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | constant_velocity 45.5, diffusiondrive_v2 54.6, recogdrive_il 55.3 |
| constant_velocity, diffusiondrive_v2, recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | constant_velocity 39.0, diffusiondrive_v2 55.9, recogdrive_rl 55.9 |
| constant_velocity, diffusiondrive_v2, transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | constant_velocity 39.0, diffusiondrive_v2 55.9, transfuser 56.0 |
| constant_velocity, ego_status_mlp, ltf | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; perturbation_failure_rate / recoverability; road_departure_depth / road_departure | - | 0.4 | constant_velocity 40.6, ego_status_mlp 50.2, ltf 54.7 |
| constant_velocity, ego_status_mlp, recogdrive_il | ttc_min / risk_exposure; imposed_agent_deceleration / interaction_burden; perturbation_failure_rate / recoverability; road_departure_depth / road_departure | - | 0.6 | constant_velocity 37.2, ego_status_mlp 50.2, recogdrive_il 56.4 |
| constant_velocity, ego_status_mlp, recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | constant_velocity 39.0, ego_status_mlp 52.1, recogdrive_rl 55.9 |
| constant_velocity, ltf, recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | constant_velocity 39.0, ltf 56.1, recogdrive_rl 55.9 |
| constant_velocity, ltf, transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.6 | constant_velocity 39.2, ltf 55.3, transfuser 55.3 |
| constant_velocity, recogdrive_il, recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | constant_velocity 39.5, recogdrive_il 56.4, recogdrive_rl 55.6 |
| constant_velocity, recogdrive_il, transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; perturbation_failure_rate / recoverability; road_departure_depth / road_departure | - | 0.4 | constant_velocity 35.7, recogdrive_il 56.1, transfuser 55.7 |
| constant_velocity, recogdrive_rl, transfuser | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | constant_velocity 46.0, recogdrive_rl 54.4, transfuser 54.4 |
| diffusiondrive, diffusiondrive_v2, ego_status_mlp | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | diffusiondrive 56.6, diffusiondrive_v2 55.7, ego_status_mlp 51.8 |
| diffusiondrive, diffusiondrive_v2, ltf | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | diffusiondrive 56.6, diffusiondrive_v2 55.7, ltf 55.8 |
| diffusiondrive, diffusiondrive_v2, recogdrive_il | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | diffusiondrive 56.7, diffusiondrive_v2 55.9, recogdrive_il 56.6 |
| diffusiondrive, diffusiondrive_v2, recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | diffusiondrive 56.6, diffusiondrive_v2 55.7, recogdrive_rl 55.6 |
| diffusiondrive, diffusiondrive_v2, transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 1.0 | diffusiondrive 56.6, diffusiondrive_v2 55.7, transfuser 55.8 |
| diffusiondrive, ego_status_mlp, recogdrive_il | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.6 | diffusiondrive 56.4, ego_status_mlp 50.6, recogdrive_il 56.1 |
| diffusiondrive, ego_status_mlp, recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 1.0 | diffusiondrive 56.6, ego_status_mlp 51.8, recogdrive_rl 55.6 |
| diffusiondrive, ego_status_mlp, transfuser | ttc_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.4 | diffusiondrive 56.5, ego_status_mlp 50.8, transfuser 55.1 |
| diffusiondrive, ltf, recogdrive_il | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.4 | diffusiondrive 56.4, ltf 55.5, recogdrive_il 56.1 |
| diffusiondrive, ltf, recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | diffusiondrive 56.3, ltf 55.7, recogdrive_rl 55.4 |
| diffusiondrive, recogdrive_il, recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 1.0 | diffusiondrive 56.7, recogdrive_il 56.6, recogdrive_rl 55.9 |
| diffusiondrive, recogdrive_il, transfuser | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; perturbation_failure_rate / recoverability; road_departure_depth / road_departure | - | 0.6 | diffusiondrive 55.6, recogdrive_il 55.1, transfuser 54.7 |
| diffusiondrive, recogdrive_rl, transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | diffusiondrive 56.7, recogdrive_rl 55.9, transfuser 56.0 |
| diffusiondrive_v2, ego_status_mlp, ltf | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | diffusiondrive_v2 56.0, ego_status_mlp 52.1, ltf 56.2 |
| diffusiondrive_v2, ego_status_mlp, recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | diffusiondrive_v2 55.9, ego_status_mlp 52.1, recogdrive_rl 55.9 |
| diffusiondrive_v2, ego_status_mlp, transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | diffusiondrive_v2 55.9, ego_status_mlp 52.1, transfuser 56.0 |
| diffusiondrive_v2, ltf, recogdrive_il | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | diffusiondrive_v2 55.9, ltf 56.1, recogdrive_il 56.6 |
| diffusiondrive_v2, ltf, recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | diffusiondrive_v2 55.7, ltf 55.8, recogdrive_rl 55.6 |
| diffusiondrive_v2, ltf, transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | diffusiondrive_v2 55.7, ltf 55.8, transfuser 55.8 |
| diffusiondrive_v2, recogdrive_il, recogdrive_rl | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | diffusiondrive_v2 54.7, recogdrive_il 55.4, recogdrive_rl 54.8 |
| diffusiondrive_v2, recogdrive_il, transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | diffusiondrive_v2 55.7, recogdrive_il 56.4, transfuser 55.8 |
| diffusiondrive_v2, recogdrive_rl, transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 1.0 | diffusiondrive_v2 55.9, recogdrive_rl 55.9, transfuser 56.0 |
| ego_status_mlp, ltf, recogdrive_il | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.6 | ego_status_mlp 51.1, ltf 54.6, recogdrive_il 55.1 |
| ego_status_mlp, ltf, recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | ego_status_mlp 52.1, ltf 56.1, recogdrive_rl 55.9 |
| ego_status_mlp, ltf, transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.4 | ego_status_mlp 50.3, ltf 55.3, transfuser 55.3 |
| ego_status_mlp, recogdrive_il, recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.4 | ego_status_mlp 52.1, recogdrive_il 56.3, recogdrive_rl 55.5 |
| ego_status_mlp, recogdrive_il, transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.6 | ego_status_mlp 50.6, recogdrive_il 56.1, transfuser 55.5 |
| ego_status_mlp, recogdrive_rl, transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | ego_status_mlp 52.1, recogdrive_rl 55.9, transfuser 56.0 |
| ltf, recogdrive_il, recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | ltf 56.1, recogdrive_il 56.6, recogdrive_rl 55.9 |
| ltf, recogdrive_il, transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; perturbation_failure_rate / recoverability; road_departure_depth / road_departure | - | 0.6 | ltf 55.7, recogdrive_il 56.1, transfuser 55.7 |

49 of 49 groups frozen.
