# IE v3 pair exams (amendment v6: x = 2 planners, y >= 3 metrics) on safety (6069 evaluation scenes)

Store `goal_exam_full_v3`, calibration `navtest_full_logsplit_v2_cal_v1_road`. 95% log-bootstrap CIs. A pair keeps the `road_departure` facet unless one of its two planners has DAC lineage (DDv2, ReCogDrive-RL).

## A. Real training on PDMS, each in its own pair exam

| comparison | exam | before | after | Δ (after − before) |
|---|---|---|---|---|
| DiffusionDrive -> DDv2 | pet_min, imposed_agent_deceleration, recovery_margin | 56.75 [54.50, 58.71] | 55.86 [53.91, 57.65] | -0.89 [-1.68, -0.16] |
| ReCogDrive IL -> RL | pet_min, imposed_agent_deceleration, recovery_margin | 56.62 [54.29, 58.82] | 55.88 [53.57, 57.97] | -0.73 [-1.14, -0.32] |

## B. All pair exams

| A | B | exam (metric / facet) | dropped | min vote | S_A | S_B | S_A − S_B [95% CI] | result |
|---|---|---|---|---|---|---|---|---|
| constant_velocity | diffusiondrive | ttc_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.6 | 40.6 | 56.5 | -15.86 [-17.06, -14.52] | diffusiondrive safer |
| constant_velocity | diffusiondrive_v2 | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | 39.0 | 55.9 | -16.84 [-18.35, -15.39] | diffusiondrive_v2 safer |
| constant_velocity | ego_status_mlp | ttc_min / risk_exposure; imposed_agent_deceleration / interaction_burden; perturbation_failure_rate / recoverability; road_departure_depth / road_departure | - | 0.6 | 37.2 | 50.2 | -13.00 [-14.77, -11.06] | ego_status_mlp safer |
| constant_velocity | ltf | ttc_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.4 | 40.3 | 55.5 | -15.28 [-16.39, -14.03] | ltf safer |
| constant_velocity | recogdrive_il | ttc_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.4 | 40.3 | 56.4 | -16.10 [-17.34, -14.80] | recogdrive_il safer |
| constant_velocity | recogdrive_rl | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | 46.0 | 54.4 | -8.36 [-9.56, -7.22] | recogdrive_rl safer |
| constant_velocity | transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; perturbation_failure_rate / recoverability; road_departure_depth / road_departure | - | 0.4 | 35.7 | 55.7 | -20.00 [-21.47, -18.43] | transfuser safer |
| diffusiondrive | diffusiondrive_v2 | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 1.0 | 56.7 | 55.9 | +0.89 [+0.16, +1.68] | diffusiondrive safer |
| diffusiondrive | ego_status_mlp | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; perturbation_failure_rate / recoverability; road_departure_depth / road_departure | - | 0.4 | 55.6 | 50.2 | +5.37 [+4.82, +5.99] | diffusiondrive safer |
| diffusiondrive | ltf | ttc_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.6 | 56.6 | 55.5 | +1.08 [+0.75, +1.41] | diffusiondrive safer |
| diffusiondrive | recogdrive_il | ttc_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.6 | 56.6 | 56.4 | +0.26 [-0.10, +0.61] | tie (CI ∋ 0) |
| diffusiondrive | recogdrive_rl | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.4 | 55.3 | 54.6 | +0.68 [+0.33, +0.97] | diffusiondrive safer |
| diffusiondrive | transfuser | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.4 | 55.3 | 54.4 | +0.90 [+0.66, +1.18] | diffusiondrive safer |
| diffusiondrive_v2 | ego_status_mlp | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | 55.9 | 52.1 | +3.76 [+2.63, +4.80] | diffusiondrive_v2 safer |
| diffusiondrive_v2 | ltf | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | 54.6 | 54.8 | -0.23 [-0.75, +0.29] | tie (CI ∋ 0) |
| diffusiondrive_v2 | recogdrive_il | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | 55.9 | 56.6 | -0.76 [-1.70, +0.17] | tie (CI ∋ 0) |
| diffusiondrive_v2 | recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | 55.9 | 55.9 | -0.02 [-0.90, +0.77] | tie (CI ∋ 0) |
| diffusiondrive_v2 | transfuser | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | 55.7 | 55.8 | -0.15 [-1.03, +0.71] | tie (CI ∋ 0) |
| ego_status_mlp | ltf | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.6 | 51.1 | 54.6 | -3.51 [-4.12, -2.93] | ltf safer |
| ego_status_mlp | recogdrive_il | ttc_min / risk_exposure; imposed_agent_deceleration / interaction_burden; perturbation_failure_rate / recoverability; road_departure_depth / road_departure | - | 0.4 | 50.2 | 56.4 | -6.19 [-7.03, -5.27] | recogdrive_il safer |
| ego_status_mlp | recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | 52.1 | 55.9 | -3.78 [-4.83, -2.81] | recogdrive_rl safer |
| ego_status_mlp | transfuser | ttc_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.6 | 51.1 | 55.3 | -4.21 [-4.98, -3.40] | transfuser safer |
| ltf | recogdrive_il | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.6 | 55.9 | 56.6 | -0.74 [-1.19, -0.26] | recogdrive_il safer |
| ltf | recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.8 | 56.1 | 55.9 | +0.19 [-0.38, +0.64] | tie (CI ∋ 0) |
| ltf | transfuser | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.6 | 54.6 | 54.4 | +0.17 [-0.12, +0.54] | tie (CI ∋ 0) |
| recogdrive_il | recogdrive_rl | pet_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | 56.6 | 55.9 | +0.73 [+0.32, +1.14] | recogdrive_il safer |
| recogdrive_il | transfuser | ttc_min / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability; road_departure_depth / road_departure | - | 0.4 | 56.4 | 55.3 | +1.09 [+0.63, +1.59] | recogdrive_il safer |
| recogdrive_rl | transfuser | proximity_risk_exposure / risk_exposure; imposed_agent_deceleration / interaction_burden; recovery_margin / recoverability | road_departure | 0.6 | 54.6 | 54.6 | +0.03 [-0.34, +0.49] | tie (CI ∋ 0) |

28 of 28 pairs frozen. With road kept: 15.

## C. Ranking of the 8 planners from the pairwise results (Copeland: win 1, tie 0.5; tie-break mean margin)

| rank | planner | points (of 7) | mean pairwise margin |
|---|---|---|---|
| 1 | diffusiondrive | 6.5 | +3.58 |
| 2 | recogdrive_il | 6.0 | +3.62 |
| 3 | diffusiondrive_v2 | 4.0 | +2.65 |
| 4 | transfuser | 3.5 | +3.17 |
| 5 | ltf | 3.5 | +2.51 |
| 6 | recogdrive_rl | 3.5 | +1.51 |
| 7 | ego_status_mlp | 1.0 | -1.97 |
| 8 | constant_velocity | 0.0 | -15.06 |
