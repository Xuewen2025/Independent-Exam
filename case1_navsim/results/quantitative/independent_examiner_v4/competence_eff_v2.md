# IE v4 Driving Competence (6069 evaluation scenes)

Store `goal_exam_full_v4`, calibration `navtest_full_logsplit_v2_cal_v1_road_eff2`. Competence = mean over scenes of collision gate x (5 efficiency + 5 safety + 2 comfort) / 12 (PDMS form). 95% log-bootstrap CIs. Comfort exam: lon_jerk_rms, lat_jerk_rms, heading_jitter.

## A. Training on PDMS with RL, each against its own initialisation

| comparison | PDMS Δ | competence Δ | safety Δ | comfort Δ | efficiency Δ | robustness verdict | win share over weights |
|---|---|---|---|---|---|---|---|
| DiffusionDrive -> DDv2 | +3.33 [+2.66, +4.16] | -4.04 [-4.57, -3.59] | -0.75 [-1.15, -0.31] | -21.86 [-23.61, -20.27] | +1.17 [+0.58, +1.70] | trade-off | 0.03 (after better) |
| ReCogDrive IL -> RL | +4.17 [+3.17, +5.28] | -4.83 [-5.62, -4.14] | -0.66 [-1.05, -0.22] | -23.69 [-25.70, -21.59] | +1.48 [+0.60, +2.25] | trade-off | 0.04 (after better) |

## B. All pairs (Δ = A − B)

| A | B | PDMS Δ | competence Δ | safety Δ | comfort Δ | efficiency Δ | efficiency exam | verdict | win share |
|---|---|---|---|---|---|---|---|---|---|
| constant_velocity | diffusiondrive | -67.34 [-69.78, -64.78] | -21.23 [-23.63, -18.85] | -29.91 [-32.18, -27.52] | +12.49 [+8.91, +15.65] | -1.45 [-3.17, +0.36] | limit_utilisation, hesitation_time, headway_excess | trade-off | 0.26 |
| constant_velocity | diffusiondrive_v2 | -70.67 [-73.30, -68.00] | -11.20 [-13.90, -8.32] | -25.35 [-27.66, -22.46] | +34.35 [+32.08, +36.41] | -2.14 [-4.14, -0.06] | limit_utilisation, hesitation_time, headway_excess | trade-off | 0.54 |
| constant_velocity | ego_status_mlp | -44.69 [-49.03, -40.45] | -16.93 [-19.58, -14.34] | -21.60 [-24.65, -18.56] | +3.85 [+0.15, +7.19] | -1.49 [-3.27, +0.16] | flow_utilisation, hesitation_time, headway_excess | trade-off | 0.11 |
| constant_velocity | ltf | -63.12 [-66.13, -60.15] | -20.94 [-23.59, -18.38] | -28.37 [-30.67, -25.88] | +10.49 [+6.54, +13.99] | -0.42 [-3.75, +2.56] | flow_utilisation, unnecessary_decel, headway_excess | trade-off | 0.26 |
| constant_velocity | recogdrive_il | -65.84 [-68.91, -62.96] | -20.77 [-23.11, -18.50] | -29.56 [-31.81, -27.16] | +13.81 [+10.25, +17.16] | -1.13 [-2.74, +0.56] | limit_utilisation, hesitation_time, headway_excess | trade-off | 0.29 |
| constant_velocity | recogdrive_rl | -70.01 [-72.75, -67.38] | -9.78 [-12.44, -7.11] | -23.57 [-25.75, -20.91] | +37.50 [+35.60, +39.23] | -1.79 [-3.76, +0.18] | limit_utilisation, hesitation_time, headway_excess | trade-off | 0.59 |
| constant_velocity | transfuser | -62.62 [-65.83, -59.57] | -21.19 [-23.54, -18.98] | -28.76 [-31.04, -26.50] | +10.88 [+7.16, +14.08] | -0.41 [-2.92, +2.17] | limit_utilisation, unnecessary_decel, headway_excess | trade-off | 0.27 |
| diffusiondrive | diffusiondrive_v2 | -3.33 [-4.16, -2.66] | +4.04 [+3.59, +4.57] | +0.75 [+0.31, +1.15] | +21.86 [+20.27, +23.61] | -1.17 [-1.70, -0.58] | limit_utilisation, hesitation_time, headway_excess | trade-off | 0.97 |
| diffusiondrive | ego_status_mlp | +22.65 [+20.01, +25.38] | +4.62 [+3.91, +5.27] | +8.52 [+7.41, +9.63] | -8.64 [-10.22, -7.03] | -0.31 [-0.94, +0.37] | limit_utilisation, unnecessary_decel, headway_excess | trade-off | 0.48 |
| diffusiondrive | ltf | +4.22 [+3.11, +5.50] | +0.39 [+0.12, +0.70] | +1.37 [+1.03, +1.75] | -2.00 [-2.84, -1.27] | -0.15 [-0.38, +0.10] | limit_utilisation, hesitation_time, headway_excess | trade-off | 0.35 |
| diffusiondrive | recogdrive_il | +1.49 [+0.32, +2.51] | +0.41 [+0.16, +0.70] | +0.19 [-0.19, +0.54] | +1.32 [+0.71, +2.00] | +0.42 [+0.13, +0.67] | limit_utilisation, hesitation_time, headway_excess | A better | 1.00 |
| diffusiondrive | recogdrive_rl | -2.67 [-3.69, -1.82] | +4.74 [+4.23, +5.34] | +0.35 [-0.03, +0.68] | +25.00 [+23.12, +27.07] | -0.49 [-0.97, +0.05] | limit_utilisation, hesitation_time, headway_excess | A better | 0.99 |
| diffusiondrive | transfuser | +4.72 [+3.55, +6.27] | +0.53 [+0.22, +0.91] | +1.40 [+0.91, +2.09] | -1.61 [-2.24, -1.10] | -0.06 [-0.28, +0.18] | limit_utilisation, hesitation_time, headway_excess | trade-off | 0.44 |
| diffusiondrive_v2 | ego_status_mlp | +25.98 [+23.12, +28.86] | -2.24 [-3.07, -1.49] | +4.52 [+3.70, +5.28] | -30.50 [-32.69, -28.49] | +1.18 [+0.36, +1.94] | limit_utilisation, hesitation_time, headway_excess | trade-off | 0.17 |
| diffusiondrive_v2 | ltf | +7.55 [+6.14, +9.23] | -4.22 [-4.77, -3.71] | -0.06 [-0.44, +0.36] | -23.86 [-26.05, -21.89] | +0.99 [+0.43, +1.53] | limit_utilisation, hesitation_time, headway_excess | trade-off | 0.04 |
| diffusiondrive_v2 | recogdrive_il | +4.82 [+3.64, +5.92] | -4.07 [-4.84, -3.41] | -0.78 [-1.27, -0.24] | -20.54 [-22.27, -18.74] | +2.44 [+1.50, +3.25] | limit_utilisation, unnecessary_decel, headway_excess | trade-off | 0.08 |
| diffusiondrive_v2 | recogdrive_rl | +0.66 [-0.05, +1.28] | +0.77 [+0.38, +1.15] | -0.14 [-0.57, +0.26] | +3.14 [+2.36, +4.02] | +0.96 [+0.38, +1.53] | limit_utilisation, unnecessary_decel, headway_excess | A better | 0.99 |
| diffusiondrive_v2 | transfuser | +8.05 [+6.55, +10.08] | -5.13 [-6.10, -4.35] | +0.00 [-0.54, +0.60] | -23.47 [-25.34, -21.83] | +0.96 [+0.20, +1.67] | limit_utilisation, unnecessary_decel, headway_excess | trade-off | 0.04 |
| ego_status_mlp | ltf | -18.43 [-20.79, -15.91] | -4.00 [-4.56, -3.32] | -7.03 [-8.04, -6.01] | +6.64 [+4.81, +8.35] | -0.28 [-0.71, +0.19] | limit_utilisation, hesitation_time, headway_excess | trade-off | 0.46 |
| ego_status_mlp | recogdrive_il | -21.16 [-23.92, -18.44] | -4.30 [-4.96, -3.56] | -8.74 [-9.90, -7.56] | +9.96 [+8.50, +11.47] | +0.31 [-0.15, +0.76] | limit_utilisation, hesitation_time, headway_excess | trade-off | 0.56 |
| ego_status_mlp | recogdrive_rl | -25.32 [-28.20, -22.47] | +4.91 [+3.71, +6.27] | -4.67 [-5.48, -3.79] | +33.64 [+31.17, +36.39] | +0.61 [-0.66, +1.77] | flow_utilisation, unnecessary_decel, headway_excess | trade-off | 0.89 |
| ego_status_mlp | transfuser | -17.93 [-20.02, -15.73] | -3.96 [-4.57, -3.21] | -7.21 [-8.13, -6.25] | +7.03 [+5.51, +8.51] | -0.17 [-0.63, +0.27] | limit_utilisation, hesitation_time, headway_excess | trade-off | 0.48 |
| ltf | recogdrive_il | -2.72 [-4.36, -1.42] | +0.05 [-0.30, +0.37] | -1.11 [-1.62, -0.67] | +3.32 [+2.47, +4.25] | +0.56 [+0.23, +0.85] | limit_utilisation, hesitation_time, headway_excess | trade-off | 0.84 |
| ltf | recogdrive_rl | -6.89 [-8.60, -5.39] | +5.82 [+5.07, +6.72] | +0.00 [-0.43, +0.37] | +27.00 [+24.77, +29.70] | -0.20 [-0.88, +0.62] | limit_utilisation, unnecessary_decel, headway_excess | A better | 0.99 |
| ltf | transfuser | +0.50 [-0.85, +2.05] | +0.15 [-0.26, +0.51] | +0.22 [-0.29, +0.83] | +0.39 [-0.54, +1.28] | -0.24 [-0.60, +0.07] | limit_utilisation, unnecessary_decel, headway_excess | equal | 0.80 |
| recogdrive_il | recogdrive_rl | -4.17 [-5.28, -3.17] | +4.83 [+4.14, +5.62] | +0.66 [+0.22, +1.05] | +23.69 [+21.59, +25.70] | -1.48 [-2.25, -0.60] | limit_utilisation, unnecessary_decel, headway_excess | trade-off | 0.96 |
| recogdrive_il | transfuser | +3.22 [+1.58, +5.50] | +0.03 [-0.35, +0.45] | +1.41 [+0.76, +2.31] | -2.93 [-3.85, -2.19] | -1.44 [-1.85, -0.96] | limit_utilisation, unnecessary_decel, headway_excess | trade-off | 0.15 |
| recogdrive_rl | transfuser | +7.39 [+5.75, +9.67] | -4.81 [-5.43, -4.24] | +0.35 [-0.09, +0.84] | -26.61 [-28.96, -24.62] | +0.43 [-0.08, +0.87] | limit_utilisation, hesitation_time, headway_excess | B better | 0.03 |

## C. Rankings of the 8 planners (pairwise; Copeland: win 1, tie 0.5)

| rank | by PDMS | by competence | by robustness verdicts |
|---|---|---|---|
| 1 | diffusiondrive_v2 (6.5) | diffusiondrive (7.0) | diffusiondrive (4.5) |
| 2 | recogdrive_rl (6.5) | ltf (5.0) | ltf (4.0) |
| 3 | diffusiondrive (5.0) | transfuser (5.0) | transfuser (4.0) |
| 4 | recogdrive_il (4.0) | recogdrive_il (5.0) | diffusiondrive_v2 (4.0) |
| 5 | ltf (2.5) | ego_status_mlp (3.0) | ego_status_mlp (3.5) |
| 6 | transfuser (2.5) | diffusiondrive_v2 (2.0) | constant_velocity (3.5) |
| 7 | ego_status_mlp (1.0) | recogdrive_rl (1.0) | recogdrive_il (3.0) |
| 8 | constant_velocity (0.0) | constant_velocity (0.0) | recogdrive_rl (1.5) |
