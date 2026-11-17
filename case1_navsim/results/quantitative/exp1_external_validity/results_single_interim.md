# Experiment 1 results (pre-registered analysis) - single rater (amendment v4)

Raters: 1

**Interim preview: unfinished sessions included. Not the reported result.**

- Snow: 22 answers; sessions 0 ok (gold 1 right / 0 wrong)

## safety

labelled pairs 9 / 21, Krippendorff alpha nan, noise ceiling nan

| Evaluator | Acc (post-strat.) | 95% CI | decisive | R | D_safe | no CV | IE-covered | Kendall tau | planner pairs |
|---|---|---|---|---|---|---|---|---|---|
| pdms | 0.710 | [0.366, 0.961] | 0.89 | 1.00 | 0.69 | 0.548 | 0.710 | 0.36 | 0.68 |
| pdms_terms | 0.686 | [0.516, 0.846] | 0.33 | 0.50 | 0.69 | 0.659 | 0.686 | 0.50 | 0.75 |
| ade | 0.419 | [0.039, 0.936] | 1.00 | 1.00 | 0.38 | 0.366 | 0.419 | 0.57 | 0.79 |
| fixed_classic | 0.661 | [0.484, 0.923] | 0.89 | 0.50 | 0.62 | 0.634 | 0.661 | 0.57 | 0.79 |
| fixed_allbank | 0.532 | [0.202, 0.862] | 1.00 | 0.00 | 0.50 | 0.586 | 0.532 | 0.43 | 0.71 |
| ie | 0.452 | [0.165, 0.769] | 0.89 | 0.50 | 0.38 | 0.317 | 0.452 | 0.50 | 0.75 |
| ie_v2 | 0.452 | [0.183, 0.721] | 0.44 | 0.50 | 0.38 | 0.452 | 0.452 | 0.50 | 0.75 |

IE vs PDMS on disagreement pairs: IE right in 1/4 (p = 0.25, 95% CI [0.00, 0.75], one-sided bootstrap p = 0.9540, binomial p = 0.9375)

## Take-over

plans with a majority vote: 36, take-over rate 0.17

- pdms: AUC 0.856
- pdms_terms: AUC 0.800
- ade: AUC 0.622
- fixed_classic: AUC 0.478
- fixed_allbank: AUC 0.472
- ie: AUC 0.508
- ie_v2: AUC 0.579
