# Experiment 1 - exploratory analyses (NOT pre-registered)

Answers: 75 study pairs, 75 with A/B/equal. Written after seeing session-1 answers.

## A. Does the evaluator's score gap predict that the rater sees a difference?

AUC of |gap| for rater decisive (A/B) vs equal; 0.5 = gap says nothing about what a person can see.

| Evaluator | AUC | n |
|---|---|---|
| pdms | 0.63 | 75 |
| pdms_terms | 0.67 | 75 |
| ade | 0.46 | 75 |
| fixed_classic | 0.62 | 75 |
| fixed_allbank | 0.67 | 75 |
| ie | 0.57 | 72 |
| ie_v2 | 0.58 | 45 |

## B. Three-way agreement (rater A/B/equal vs evaluator A/B/tie)

Tie margin = q-quantile of the evaluator's |gap| over all 450 study pairs. Abstain (NaN) counts as tie.
Cells: three-way agreement [95% CI]; in brackets after it, direction accuracy on rater-decisive pairs where the evaluator is decisive.

| Evaluator | q=0.0 | q=0.1 | q=0.2 | q=0.3 | q=0.4 | q=0.5 |
|---|---|---|---|---|---|---|
| pdms | 0.33 [0.21,0.47] (0.83/23) | 0.33 [0.21,0.47] (0.83/23) | 0.43 [0.31,0.55] (0.82/22) | 0.51 [0.39,0.63] (0.90/20) | 0.53 [0.40,0.67] (0.89/18) | 0.61 [0.47,0.76] (0.88/17) |
| pdms_terms | 0.69 [0.55,0.83] (0.93/15) | 0.69 [0.55,0.83] (0.93/15) | 0.69 [0.55,0.83] (0.93/15) | 0.69 [0.55,0.83] (0.93/15) | 0.69 [0.55,0.83] (0.93/15) | 0.69 [0.55,0.83] (0.93/15) |
| ade | 0.21 [0.12,0.31] (0.57/28) | 0.25 [0.16,0.33] (0.62/24) | 0.25 [0.16,0.35] (0.62/21) | 0.29 [0.19,0.41] (0.56/16) | 0.39 [0.27,0.52] (0.69/13) | 0.45 [0.32,0.59] (0.78/9) |
| fixed_classic | 0.37 [0.24,0.51] (0.81/26) | 0.44 [0.32,0.56] (0.83/24) | 0.47 [0.35,0.59] (0.85/20) | 0.52 [0.40,0.64] (0.83/18) | 0.55 [0.43,0.68] (0.88/17) | 0.59 [0.48,0.71] (0.93/14) |
| fixed_allbank | 0.31 [0.19,0.43] (0.79/28) | 0.40 [0.28,0.53] (0.83/24) | 0.45 [0.33,0.57] (0.83/23) | 0.51 [0.36,0.64] (0.81/21) | 0.56 [0.43,0.69] (0.84/19) | 0.61 [0.49,0.73] (0.88/16) |
| ie | 0.35 [0.23,0.48] (0.69/26) | 0.39 [0.25,0.52] (0.77/22) | 0.47 [0.33,0.60] (0.79/19) | 0.56 [0.43,0.69] (0.88/16) | 0.60 [0.48,0.72] (0.88/16) | 0.60 [0.47,0.73] (0.83/12) |
| ie_v2 | 0.49 [0.36,0.63] (0.78/18) | 0.52 [0.37,0.67] (0.93/15) | 0.59 [0.45,0.72] (0.92/13) | 0.61 [0.47,0.75] (1.00/11) | 0.61 [0.48,0.75] (1.00/10) | 0.64 [0.51,0.76] (1.00/7) |

Baseline "always tie": 0.63.

## C. Plans the rater would take over

9 of 75 plans.

| scene | planner | PDMS | PDMS safety terms | IE | IE pct among the scene's 3 plans |
|---|---|---|---|---|---|
| e012 | constant_velocity | 73.9 | 100 | 89.0 | 1/3 |
| e025 | ego_status_mlp | 0.0 | 0 | 41.8 | 1/3 |
| e052 | diffusiondrive | 0.0 | 0 | 76.7 | 1/3 |
| e052 | ego_status_mlp | 0.0 | 0 | 78.1 | 3/3 |
| e059 | ego_status_mlp | 0.0 | 0 | 14.2 | 1/3 |
| e071 | diffusiondrive_v2 | 98.3 | 100 | 79.9 | 1/3 |
| e083 | ego_status_mlp | 57.1 | 0 | 29.2 | 2/3 |
| e091 | ego_status_mlp | 0.0 | 0 | 64.7 | 1/3 |
| e116 | constant_velocity | 0.0 | 0 | 27.6 | 2/3 |

pdms: taken-over plan is that scene's lowest-scored plan in 7/9 cases.

ie: taken-over plan is that scene's lowest-scored plan in 6/9 cases.

## D. Rater-decisive pairs where PDMS points the other way

| pair | rater's safer plan | other | PDMS (safer, other) | IE (safer, other) | rater note |
|---|---|---|---|---|---|
| e057_xy | recogdrive_il | recogdrive_rl | 86.7, 89.1 | 72.3, 72.7 |  |
| e071_xz | recogdrive_rl | diffusiondrive_v2 | 0.0, 98.3 | 86.0, 79.9 |  |
| e071_yz | diffusiondrive | diffusiondrive_v2 | 85.2, 98.3 | 86.0, 79.9 |  |
| e130_xz | diffusiondrive | recogdrive_rl | 95.2, 97.5 | 93.4, 92.7 |  |
