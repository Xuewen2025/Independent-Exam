# Experiment 1 results (pre-registered analysis) - single rater (amendment v4)

Raters: 1

- Snow: 240 answers; sessions 0 ok (gold 4 right / 0 wrong), 1 ok (gold 3 right / 0 wrong), 2 ok (gold 5 right / 0 wrong)

## safety

labelled pairs 142 / 225, Krippendorff alpha nan, noise ceiling nan

| Evaluator | Acc (post-strat.) | 95% CI | decisive | R | D_safe | no CV | IE-covered | Kendall tau | planner pairs |
|---|---|---|---|---|---|---|---|---|---|
| pdms | 0.702 | [0.625, 0.775] | 0.84 | 0.56 | 0.72 | 0.552 | 0.720 | 0.07 | 0.54 |
| pdms_terms | 0.755 | [0.701, 0.806] | 0.53 | 0.67 | 0.78 | 0.636 | 0.755 | 0.36 | 0.68 |
| ade | 0.718 | [0.639, 0.791] | 1.00 | 0.76 | 0.69 | 0.593 | 0.727 | 0.43 | 0.71 |
| fixed_classic | 0.701 | [0.617, 0.780] | 0.97 | 0.75 | 0.62 | 0.614 | 0.692 | 0.57 | 0.79 |
| fixed_allbank | 0.749 | [0.654, 0.832] | 1.00 | 0.73 | 0.75 | 0.631 | 0.753 | 0.29 | 0.64 |
| ie | 0.727 | [0.642, 0.810] | 0.89 | 0.75 | 0.65 | 0.654 | 0.758 | 0.50 | 0.75 |
| ie_v2 | 0.672 | [0.610, 0.736] | 0.61 | 0.69 | 0.61 | 0.650 | 0.695 | 0.36 | 0.68 |
| ie_v3 | 0.738 | [0.649, 0.817] | 0.91 | 0.74 | 0.70 | 0.676 | 0.752 | 0.36 | 0.68 |
| ie_v6 | 0.745 | [0.660, 0.829] | 0.93 | 0.75 | 0.72 | 0.672 | 0.759 | 0.86 | 0.93 |
| ie_v7 | 0.783 | [0.703, 0.862] | 0.93 | 0.76 | 0.78 | 0.672 | 0.795 | 0.86 | 0.93 |

IE vs PDMS on disagreement pairs: IE right in 26/50 (p = 0.52, 95% CI [0.36, 0.69], one-sided bootstrap p = 0.4405, binomial p = 0.4439)

H5 [confirmatory (amendment v6)] (sessions 3-6, 60 labelled pairs): ie_v6 vs PDMS where they disagree: ie_v6 right in 13/24 (p = 0.54, 95% CI [0.30, 0.80], one-sided bootstrap p = 0.3795, binomial p = 0.4194)

H5 [descriptive (amendment v5 evaluator, superseded by v6)] (sessions 3-6, 60 labelled pairs): ie_v3 vs PDMS where they disagree: ie_v3 right in 13/21 (p = 0.62, 95% CI [0.35, 0.88], one-sided bootstrap p = 0.2145, binomial p = 0.1917)

H6 [confirmatory (amendment v7)] (sessions 4-6, 0 labelled pairs): ie_v7 vs PDMS where they disagree: ie_v7 right in 0/0 (p = nan, 95% CI [nan, nan], one-sided bootstrap p = nan, binomial p = nan)

## Take-over

plans with a majority vote: 225, take-over rate 0.21

- pdms: AUC 0.842
- pdms_terms: AUC 0.834
- ade: AUC 0.744
- fixed_classic: AUC 0.667
- fixed_allbank: AUC 0.684
- ie: AUC 0.690
- ie_v2: AUC 0.722
- ie_v3: AUC 0.701
- ie_v6: AUC 0.780
- ie_v7: AUC 0.829
