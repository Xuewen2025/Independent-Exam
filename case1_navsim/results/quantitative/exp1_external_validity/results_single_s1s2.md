# Experiment 1 results (pre-registered analysis) - single rater (amendment v4)

Raters: 1

- Snow: 160 answers; sessions 0 ok (gold 4 right / 0 wrong), 1 ok (gold 3 right / 0 wrong)

## safety

labelled pairs 82 / 150, Krippendorff alpha nan, noise ceiling nan

| Evaluator | Acc (post-strat.) | 95% CI | decisive | R | D_safe | no CV | IE-covered | Kendall tau | planner pairs |
|---|---|---|---|---|---|---|---|---|---|
| pdms | 0.743 | [0.662, 0.819] | 0.82 | 0.66 | 0.75 | 0.623 | 0.744 | 0.14 | 0.57 |
| pdms_terms | 0.743 | [0.672, 0.816] | 0.55 | 0.66 | 0.76 | 0.622 | 0.733 | 0.43 | 0.71 |
| ade | 0.699 | [0.587, 0.801] | 1.00 | 0.76 | 0.66 | 0.585 | 0.707 | 0.50 | 0.75 |
| fixed_classic | 0.713 | [0.611, 0.809] | 0.95 | 0.79 | 0.66 | 0.646 | 0.692 | 0.64 | 0.82 |
| fixed_allbank | 0.766 | [0.676, 0.852] | 1.00 | 0.83 | 0.70 | 0.695 | 0.752 | 0.36 | 0.68 |
| ie | 0.750 | [0.652, 0.840] | 0.90 | 0.83 | 0.66 | 0.720 | 0.774 | 0.57 | 0.79 |
| ie_v2 | 0.704 | [0.624, 0.776] | 0.65 | 0.74 | 0.66 | 0.720 | 0.722 | 0.43 | 0.71 |
| ie_v3 | 0.725 | [0.622, 0.822] | 0.88 | 0.76 | 0.68 | 0.732 | 0.744 | 0.43 | 0.71 |
| ie_v6 | 0.770 | [0.673, 0.859] | 0.91 | 0.78 | 0.75 | 0.732 | 0.791 | 0.79 | 0.89 |

IE vs PDMS on disagreement pairs: IE right in 12/24 (p = 0.50, 95% CI [0.28, 0.72], one-sided bootstrap p = 0.5355, binomial p = 0.5806)

H5 [confirmatory (amendment v6)] (sessions 3-6, 0 labelled pairs): ie_v6 vs PDMS where they disagree: ie_v6 right in 0/0 (p = nan, 95% CI [nan, nan], one-sided bootstrap p = nan, binomial p = nan)

H5 [descriptive (amendment v5 evaluator, superseded by v6)] (sessions 3-6, 0 labelled pairs): ie_v3 vs PDMS where they disagree: ie_v3 right in 0/0 (p = nan, 95% CI [nan, nan], one-sided bootstrap p = nan, binomial p = nan)

## Take-over

plans with a majority vote: 150, take-over rate 0.21

- pdms: AUC 0.837
- pdms_terms: AUC 0.823
- ade: AUC 0.710
- fixed_classic: AUC 0.715
- fixed_allbank: AUC 0.722
- ie: AUC 0.708
- ie_v2: AUC 0.743
- ie_v3: AUC 0.715
- ie_v6: AUC 0.796
