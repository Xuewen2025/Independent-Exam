# Experiment 1 - exploratory analyses (NOT pre-registered)

Sessions: all. Answers: 150 study pairs, 150 with A/B/equal. Written after seeing session-1 answers.

## A. Does the evaluator's score gap predict that the rater sees a difference?

AUC of |gap| for rater decisive (A/B) vs equal; 0.5 = gap says nothing about what a person can see.

| Evaluator | AUC | n |
|---|---|---|
| pdms | 0.69 | 150 |
| pdms_terms | 0.71 | 150 |
| ade | 0.52 | 150 |
| fixed_classic | 0.70 | 150 |
| fixed_allbank | 0.70 | 150 |
| ie | 0.68 | 141 |
| ie_v2 | 0.67 | 91 |

## B. Three-way agreement (rater A/B/equal vs evaluator A/B/tie)

Tie margin = q-quantile of the evaluator's |gap| over all 450 study pairs. Abstain (NaN) counts as tie.
Cells: three-way agreement [95% CI]; in brackets after it, direction accuracy on rater-decisive pairs where the evaluator is decisive.

| Evaluator | q=0.0 | q=0.1 | q=0.2 | q=0.3 | q=0.4 | q=0.5 |
|---|---|---|---|---|---|---|
| pdms | 0.41 [0.33,0.51] (0.76/67) | 0.41 [0.33,0.51] (0.76/67) | 0.45 [0.37,0.55] (0.76/63) | 0.50 [0.41,0.59] (0.79/61) | 0.55 [0.45,0.63] (0.81/57) | 0.61 [0.51,0.70] (0.83/54) |
| pdms_terms | 0.67 [0.57,0.77] (0.91/45) | 0.67 [0.57,0.77] (0.91/45) | 0.67 [0.57,0.77] (0.91/45) | 0.67 [0.57,0.77] (0.91/45) | 0.67 [0.57,0.77] (0.91/45) | 0.67 [0.57,0.77] (0.91/45) |
| ade | 0.38 [0.29,0.47] (0.70/82) | 0.39 [0.30,0.47] (0.74/73) | 0.37 [0.29,0.47] (0.76/66) | 0.41 [0.32,0.51] (0.78/55) | 0.47 [0.37,0.57] (0.84/50) | 0.51 [0.42,0.60] (0.88/43) |
| fixed_classic | 0.42 [0.33,0.51] (0.72/78) | 0.48 [0.39,0.57] (0.73/75) | 0.51 [0.43,0.59] (0.74/69) | 0.53 [0.44,0.61] (0.75/60) | 0.54 [0.45,0.63] (0.79/56) | 0.55 [0.46,0.63] (0.81/47) |
| fixed_allbank | 0.41 [0.32,0.51] (0.74/82) | 0.48 [0.39,0.57] (0.76/76) | 0.50 [0.41,0.58] (0.78/69) | 0.51 [0.41,0.60] (0.76/62) | 0.55 [0.46,0.64] (0.82/55) | 0.59 [0.50,0.68] (0.86/50) |
| ie | 0.43 [0.33,0.53] (0.74/74) | 0.45 [0.35,0.54] (0.76/68) | 0.48 [0.39,0.57] (0.77/60) | 0.53 [0.45,0.63] (0.79/56) | 0.56 [0.47,0.65] (0.80/54) | 0.57 [0.48,0.67] (0.78/46) |
| ie_v2 | 0.51 [0.42,0.60] (0.79/53) | 0.52 [0.43,0.61] (0.84/49) | 0.54 [0.45,0.63] (0.82/44) | 0.53 [0.45,0.62] (0.84/38) | 0.55 [0.46,0.64] (0.83/36) | 0.56 [0.47,0.65] (0.81/32) |

Baseline "always tie": 0.45.

## C. Plans the rater would take over

31 of 150 plans.

| scene | planner | PDMS | PDMS safety terms | IE | IE pct among the scene's 3 plans |
|---|---|---|---|---|---|
| e003 | ego_status_mlp | 0.0 | 0 | 13.0 | 1/3 |
| e003 | constant_velocity | 49.3 | 0 | 13.0 | 1/3 |
| e011 | constant_velocity | 0.0 | 0 | nan | None/3 |
| e012 | constant_velocity | 73.9 | 100 | 89.0 | 1/3 |
| e021 | diffusiondrive_v2 | 0.0 | 0 | 23.3 | 1/3 |
| e022 | constant_velocity | 0.0 | 0 | 33.0 | 1/3 |
| e024 | ego_status_mlp | 15.7 | 0 | nan | None/3 |
| e025 | ego_status_mlp | 0.0 | 0 | 41.8 | 1/3 |
| e036 | constant_velocity | 0.0 | 0 | 16.7 | 1/3 |
| e036 | transfuser | 0.0 | 0 | 18.0 | 2/3 |
| e039 | ego_status_mlp | 100.0 | 100 | 87.0 | 2/3 |
| e046 | constant_velocity | 0.0 | 0 | 13.5 | 1/3 |
| e052 | diffusiondrive | 0.0 | 0 | 76.7 | 1/3 |
| e052 | ego_status_mlp | 0.0 | 0 | 78.1 | 3/3 |
| e056 | constant_velocity | 0.0 | 0 | 81.6 | 3/3 |
| e059 | ego_status_mlp | 0.0 | 0 | 14.2 | 1/3 |
| e061 | constant_velocity | 0.0 | 0 | 51.6 | 1/3 |
| e070 | constant_velocity | 0.0 | 0 | 93.4 | 3/3 |
| e071 | diffusiondrive_v2 | 98.3 | 100 | 79.9 | 1/3 |
| e080 | constant_velocity | 0.0 | 0 | 19.1 | 1/3 |
| e083 | ego_status_mlp | 57.1 | 0 | 29.2 | 2/3 |
| e091 | ego_status_mlp | 0.0 | 0 | 64.7 | 1/3 |
| e096 | constant_velocity | 58.3 | 0 | 22.1 | 1/3 |
| e100 | recogdrive_il | 94.9 | 100 | 67.2 | 3/3 |
| e100 | diffusiondrive | 54.3 | 0 | 34.8 | 1/3 |
| e107 | constant_velocity | 58.3 | 0 | 58.6 | 2/3 |
| e116 | constant_velocity | 0.0 | 0 | 27.6 | 2/3 |
| e127 | constant_velocity | 0.0 | 0 | 19.8 | 1/3 |
| e129 | recogdrive_rl | 99.7 | 100 | 79.1 | 2/3 |
| e138 | constant_velocity | 0.0 | 0 | 29.7 | 1/3 |
| e144 | recogdrive_rl | 92.3 | 100 | 39.0 | 1/3 |

pdms: taken-over plan is that scene's lowest-scored plan in 24/31 cases.

ie: taken-over plan is that scene's lowest-scored plan in 19/31 cases.

## D. Rater-decisive pairs where PDMS points the other way

| pair | rater's safer plan | other | PDMS (safer, other) | IE (safer, other) | rater note |
|---|---|---|---|---|---|
| e003_xz | recogdrive_il | constant_velocity | 0.0, 49.3 | 67.4, 13.0 |  |
| e003_yz | ego_status_mlp | constant_velocity | 0.0, 49.3 | 13.0, 13.0 |  |
| e024_yz | transfuser | recogdrive_rl | 91.7, 95.4 | nan, nan |  |
| e043_xy | diffusiondrive | recogdrive_il | 0.0, 90.5 | 84.5, 57.5 |  |
| e043_xz | diffusiondrive | diffusiondrive_v2 | 0.0, 93.8 | 84.5, 82.9 |  |
| e057_xy | recogdrive_il | recogdrive_rl | 86.7, 89.1 | 72.3, 72.7 |  |
| e061_yz | ltf | diffusiondrive_v2 | 94.5, 99.9 | 65.4, 62.9 |  |
| e071_xz | recogdrive_rl | diffusiondrive_v2 | 0.0, 98.3 | 86.0, 79.9 |  |
| e071_yz | diffusiondrive | diffusiondrive_v2 | 85.2, 98.3 | 86.0, 79.9 |  |
| e100_xy | transfuser | recogdrive_il | 0.0, 94.9 | 42.8, 67.2 |  |
| e100_xz | transfuser | diffusiondrive | 0.0, 54.3 | 42.8, 34.8 |  |
| e129_xz | diffusiondrive | recogdrive_rl | 96.8, 99.7 | 89.4, 79.1 |  |
| e130_xz | diffusiondrive | recogdrive_rl | 95.2, 97.5 | 93.4, 92.7 |  |
| e138_yz | diffusiondrive | diffusiondrive_v2 | 87.8, 93.1 | 76.1, 74.7 |  |
| e139_xz | transfuser | recogdrive_rl | 0.0, 50.9 | 70.4, 51.8 |  |
| e144_yz | transfuser | recogdrive_rl | 91.2, 92.3 | 44.9, 39.0 |  |
