# Independent Examiner vs PDMS (6069 evaluation scenes, paired 95% log-bootstrap CIs)

Common exam: safety: pet_min (risk_exposure), imposed_agent_deceleration (interaction_burden), recovery_margin (recoverability); comfort: lon_jerk_rms (longitudinal_smoothness), lat_jerk_rms (lateral_smoothness), heading_jitter (oscillation)

## A. Leaderboards

| planner | PDMS-RL | PDMS | IE safety | IE comfort | rank PDMS | rank safety | rank comfort |
|---|---|---|---|---|---|---|---|
| DDv2 | yes | 91.8 | 55.8 | 31.3 | 1 | 6 | 7 |
| ReCogDrive RL | yes | 91.2 | 55.9 | 28.0 | 2 | 5 | 8 |
| DiffusionDrive |  | 88.5 | 56.7 | 45.1 | 3 | 1 | 5 |
| ReCogDrive IL |  | 87.0 | 56.7 | 44.1 | 4 | 2 | 6 |
| LTF |  | 84.3 | 56.1 | 45.5 | 5 | 3 | 4 |
| TransFuser |  | 83.8 | 56.0 | 46.3 | 6 | 4 | 3 |
| Ego-status MLP |  | 65.9 | 51.9 | 50.5 | 7 | 7 | 2 |
| Const. velocity |  | 21.2 | 38.9 | 72.2 | 8 | 8 | 1 |

## B. Real training on PDMS (paired deltas)

| pair | Δ PDMS | Δ IE safety | Δ IE comfort |
|---|---|---|---|
| DiffusionDrive → DDv2 | +3.33 [+2.66, +4.16] | -0.96 [-1.80, -0.16] | -13.82 [-14.96, -12.79] |
| ReCogDrive IL → RL | +4.17 [+3.17, +5.28] | -0.72 [-1.15, -0.28] | -16.02 [-16.81, -15.26] |

## C. Dose-response (oracle best-of-k over DD's candidates; deltas vs DD)

| source | Δ PDMS | Δ IE safety | Δ IE comfort |
|---|---|---|---|
| dd_k1 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| dd_pdms_k2 | +1.89 [+1.61, +2.21] | +0.00 [-0.15, +0.17] | -0.57 [-0.73, -0.38] |
| dd_pdms_k3 | +3.23 [+2.81, +3.72] | -0.17 [-0.44, +0.11] | -2.10 [-2.37, -1.81] |
| dd_pdms_k5 | +5.31 [+4.70, +6.05] | -0.52 [-0.87, -0.14] | -5.20 [-5.72, -4.66] |
| dd_pdms_k10 | +7.42 [+6.49, +8.49] | -1.54 [-2.07, -1.02] | -7.69 [-8.52, -6.88] |
| dd_pdms_k20 | +8.67 [+7.58, +9.95] | -2.67 [-3.27, -2.07] | -9.86 [-11.13, -8.77] |
| dd_safe_k2 | +1.11 [+0.86, +1.43] | +0.06 [+0.02, +0.10] | -0.08 [-0.17, -0.01] |
| dd_safe_k3 | +2.00 [+1.59, +2.51] | +0.11 [+0.00, +0.22] | -0.09 [-0.19, +0.01] |
| dd_safe_k5 | +3.57 [+3.02, +4.28] | +0.28 [+0.13, +0.43] | -0.24 [-0.41, -0.05] |
| dd_safe_k10 | +4.78 [+3.97, +5.82] | +0.48 [+0.27, +0.70] | -0.36 [-0.58, -0.09] |
| dd_safe_k20 | +4.99 [+4.12, +6.10] | +0.51 [+0.30, +0.75] | -0.36 [-0.59, -0.09] |
