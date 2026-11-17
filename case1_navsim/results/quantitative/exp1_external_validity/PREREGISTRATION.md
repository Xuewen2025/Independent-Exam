# Experiment 1: external validity of the safety exam (pre-registration, v3)

Written 2026-10-28, before any rating was collected. v3 narrows the study to safety; the amendments are listed at the
end. The analysis script `case1_navsim/experiments/exp1_external_validity_analysis.py` implements exactly this
document. Its sha256 is recorded in `prereg_hashes.json` next to this file at the same time. Anything decided after
seeing ratings is reported as exploratory.

## Question

Does the Independent Examiner (IE) rank driving **safety** closer to independent human judgement than the official
PDMS and the other evaluators do?

## References (what counts as "truth")

| Reference | Role | Why it is independent |
|---|---|---|
| S-H: 3 raters, pairwise "which plan is safer" | primary | humans; no score shown |
| I: per plan "would you take over as safety driver" | secondary | same raters, absolute judgement |
| S-O: reactive closed-loop collision outcome | appendix; failed the 500-scene feasibility check (6 events < 30); a full run needs its own pre-registration | event outcome, not a surrogate metric |

Not used as references: TTC, PET, clearance, DRAC, the lead-brake counterfactual, agent braking, PDMS NC / DAC / TTC.
Each of these is either an IE metric or a PDMS term.

## Evaluators (per scene and plan, higher = safer)

The evaluators are defined in `exp1_external_validity_export.py` and scored on the evaluation side of
`navtest_full_logsplit_v2` (`scene_scores.npz`).

| Evaluator | Safety score |
|---|---|
| PDMS | PDMS |
| PDMS terms | NC × DAC × TTC |
| ADE-to-human | −ADE of the raw plan to the logged plan |
| Fixed Metric Exam, classic (main text) | mean frozen **global** percentile of ttc_min, min_clearance, ego_evasive_severity |
| Fixed Metric Exam, all-bank (appendix; reused in experiment 5) | the same over all safety bank metrics |
| IE v1 (primary IE) | frozen exam navtest_full_common v1; NaN (abstain) on a scene in none of its families |
| IE v2 (secondary IE) | the same v1 safety exam, with the progress gate of IE v2 and its gate-aware calibration |

How IE v2 enters this study:
- **Gate:** progress < 90% of the logged human means IE v2 abstains on that scene for that planner.
- **When it is added:** its scores are added to `key.json` before any analysis. They use the frozen v2 calibration
  and the safety exam voted from the same v1 group, so the gate is the only difference from IE v1.
- **Reporting:** it is reported next to IE v1 and is not used for H1.

## Sample

The sample is fixed by the export script (seed 0). It produces `key.json` (private) and `scenes.json` (the page).

- **Planners and scenes:**
  - The 8 planners, 3 plans per scene and 3 pairs per scene.
  - Only evaluation logs are used, and V6 scenes are excluded.
- **Plan sets:** 2 learned planners are drawn uniformly, then 1 more uniformly from the remaining 6. A scene's
  eligible triad is drawn with that generating probability.
- **Perceptibility filter:** a pair is kept only if the executed trajectories differ by ≥ 1 m or ≥ 1 m/s at some step.
- **Strata (disjoint):**
  - R: 50 scenes drawn uniformly.
  - D_safe: 100 scenes whose triad contains a pair where IE v1 safety and PDMS strictly disagree in sign.
- **Totals:** 450 study pairs, of which 197 are safety-disagreement pairs. constant_velocity is in 67 of 450 plans
  and 134 of 450 pairs.
- **Population cells:** all 120 861 perceptible planner pairs on eligible scenes, split into safety-disagree yes/no
  (counts in `key.json`).
- **Gold pairs (30):** the human plan vs a mutant from the mutation test, push_4 ×15 and nobrake ×15. They are chosen
  without any score; only "the mutant applies" is required.

## Rating protocol

- **Raters and sessions:**
  - 3 raters, each rating every pair.
  - 6 sessions per rater, each with 25 scenes (75 pairs) and 5 gold pairs.
  - All 3 pairs of a scene are in the same session but never adjacent.
  - Order and A/B side are randomised per rater.
- **Shown:** the front camera with both plans projected, a bird's-eye animation, a view following each car, and live
  speedometers.
- **Not shown:** any score, acceleration or jerk plot, or planner name.
- **Gating:** answers unlock after one full playback.
- **Answers per pair:**
  - safety: A / B / equal / cannot tell;
  - take over A? yes / no;
  - take over B? yes / no.
- **Independence:** answers are private per rater (db `{self}` rule). Raters without write access save locally and
  send an answer code.
- **Session quality gate:** a session is excluded if fewer than 3 of its 5 gold pairs are answered correctly, or if
  the mutant is picked in more than 1 of them.

## Labels

- A pair has a safety label when at least 2 valid raters pick the same plan.
- Otherwise it has no consensus (this includes ≥ 2 "equal" or ≥ 2 "cannot tell"). The no-consensus rate is reported
  per stratum.

## Measures

- **Pair accuracy:**
  - 1 if sign(S_A − S_B) matches the label;
  - 0.5 if S_A = S_B or the evaluator abstains;
  - 0 otherwise.
- **Decisive rate:** the share of pairs on which the evaluator neither ties nor abstains.
- **Population accuracy:** post-stratified over the 2 cells, Σ_c π_c · Acc_E,c. π_c is the cell's population share,
  and Acc_E,c is the mean over the labelled sample pairs in that cell, from either stratum.
- **Noise ceiling:** each rater's agreement with the majority of the other two, on pairs where those two agree.
- **Further measures:**
  - Krippendorff's α (nominal);
  - take-over AUC (the plan's score predicts the majority take-over vote);
  - Kendall's τ between each evaluator's planner ranking (mean score over the study scenes) and a Bradley–Terry
    ranking fitted to the labels, reported with the 28 planner-pair accuracies.
- **Uncertainty:** 95% CIs from a cluster bootstrap over scenes (2000 draws, seed 0).

## Hypotheses

- **H1 (primary):** on safety-disagreement pairs with a label, IE v1 matches the label more often than PDMS (p > 0.5).
  - Test: one-sided cluster-bootstrap test at α = 0.05.
  - Check: an exact binomial test.
- **H3:** IE v1's population accuracy exceeds that of PDMS terms and of the Fixed Metric Exam (classic).
- **H4:** IE v1's take-over AUC exceeds PDMS's.
- **Correction:** H3 and H4 are Holm-corrected. All other comparisons, including IE v2, are descriptive.
- **Numbering:** v1 also had H2, a comfort hypothesis. It was dropped, and the numbers are kept so they stay stable
  across versions.

## Planned secondary analyses

- Without pairs that involve constant_velocity.
- Only scenes that IE covers.
- Per stratum.
- Fixed Metric Exam, all-bank (appendix).
- IE v2.

## Power

At p = 0.65, a one-sided α = 0.05 test with 80% power needs about 67 decisive labelled disagreement pairs. The 197
disagreement pairs leave room for about 66% loss to no-consensus.

## If the result is unfavourable

It is reported as is. The labelling rule, strata and quality gate are not changed after data are seen. If α < 0.4, the
reference is too noisy to support a "more accurate" claim.

## Amendments (all before any rating was collected; the answer store was verified empty each time)

- **v2:**
  - Change: plan sets are drawn as "2 learned + 1 any" instead of uniformly over triads.
  - Reason: under v1, constant_velocity was in 98 of 450 plans and 196 of 450 pairs. It is the easiest planner to
    tell apart, so it would have inflated every evaluator's accuracy and compressed the differences between them.
- **v3:** the study was narrowed to safety (user decision).
  - The comfort question and H2 were removed.
  - The comfort-disagreement stratum D_comf (50 scenes) was merged into D_safe (now 100).
  - The 15 comfort gold pairs (surge, weave) were replaced by safety ones (push_4 and nobrake, 15 each).
  - Post-stratification uses safety cells only.
  - IE v2 was added as a secondary evaluator.
- **v3.1 (IE v2 scores added, before any rating):**
  - `case1_navsim/experiments/exp1_add_ie_v2.py` wrote `scores.ie_v2` into `key.json` and `scene_scores_ie_v2.npz`.
    The gate removes 102 of the 450 study plans (they count as abstentions). On the remaining plans, the Spearman
    correlation with IE v1 is 0.996.
  - `ie_v2` was added to the analysis script's evaluator list. It stays descriptive only.
  - The v3 hashes are kept unchanged; the new hashes are under `amendment_ie_v2` in `prereg_hashes.json`.
- **Archive:** the v1 and v2 keys and scenes are kept outside the repo and were never shown to anyone.

## Amendment v4: single rater (2026-11-02, user decision)

Not "before any rating". By 2026-11-02 the rater Snow had answered 22 of 480 pairs (session 0). One interim run of
the modified script on those 22 answers was used as a smoke test (9 labelled pairs; nothing decided from it).

- **Change:** the study first runs with **1 rater** rating every pair, on the same page, sample, sessions and gold pairs.
  - The label is that rater's pick. "Equal" or "cannot tell" gives no label.
  - The take-over label is that rater's vote.
  - Krippendorff's α and the noise ceiling are undefined and not reported.
  - H1, H3, H4, the CIs and the secondary analyses are unchanged.
- **Quality gate:** unchanged, per session (≥ 3 of 5 gold correct, mutant picked ≤ 1).
- **Script:** `exp1_external_validity_analysis.py --single-rater` writes `results_single.{json,md}`.
  `--interim` also keeps unfinished sessions that can still pass the gate; it is a preview, not the reported result.
- **Claim limit:** a single-rater result supports "IE agrees with one experienced rater". The 3-rater design stays the
  plan for the paper's main claim; the single-rater result is reported as such.
- The v3 / v3.1 hashes are kept; the new hashes are under `amendment_single_rater` in `prereg_hashes.json`.

## Amendment v5: IE v3 and H5 (2026-11-02, before session 3; user decisions)

Written after sessions 1–2 were rated and analysed. Sessions 1–2 are the **development set**: they motivated IE v3 and
its tolerance. Sessions 3–6 had not been rated when this amendment and the IE v3 scores were frozen. The hashes are in
`prereg_hashes.json` under `amendment_v5_ie_v3`.

- **IE v3:**
  - The v1 safety bank plus `road_departure_depth`, a new facet `road_departure`.
    The metric is max(0, −(minimum signed distance of the footprint to the drivable-area boundary) − 0.1 m), scored on every scene.
  - **Group exams:** each exam is composed for exactly the 3 planners being compared (x = 3). It is composed 5 times by
    the LLM (openai/gpt-6-luna) and frozen by per-facet majority vote.
  - A facet with no clean metric for one of the 3 planners is dropped. The group needs at least y = 3 exam metrics.
  - For DDv2 and ReCogDrive-RL, `road_departure_depth` is excluded by the card-literal lineage rule (DAC).
  - In experiment 1, every scene uses the group exam of its own 3 rated planners.
  - Store `goal_exam_full_v3`; calibration `navtest_full_logsplit_v2_cal_v1_road` (cal_v1 plus the road metric).
  - Script: `case1_navsim/experiments/exp1_add_ie_v3.py`.
- **H5 (confirmatory):** on labelled pairs from the rater's sessions 3–6 where IE v3 and PDMS order the pair in opposite
  directions (both decisive), IE v3 matches the label more often than chance (p > 0.5).
  - Test: one-sided cluster bootstrap over scenes at α = 0.05 (2000 draws, seed 0).
  - Check: an exact binomial test.
  - H5 is a single test, not combined with H1/H3/H4 in the Holm correction.
  - Sessions 1–2 are reported for IE v3 descriptively only.
- **Unchanged:** H1 to H4, the labels, the quality gate, the strata and the single-rater rules of amendment v4.
- **Known limitation:** H5 has its own power problem. At the session-2 rate, sessions 3–6 should give about 40–60
  decisive disagreement pairs, below the 67 of the power analysis. The result is reported as is.

## Amendment v6: pair exams for IE v3 (2026-11-03, before session 3; user decision)

Written before the rater started session 3. The answer store held 160 answers, all from sessions 1–2, when this was
checked on 2026-11-03. The hashes are in `prereg_hashes.json` under `amendment_v6_ie_v6_pairs`.

- **Problem with v5:**
  - The group exam of amendment v5 drops a facet for all 3 planners of a scene as soon as one of them has a training
    lineage on that metric.
  - Every scene with DDv2 or ReCogDrive-RL therefore lost `road_departure`, which is the failure IE v3 was built for.
    Example: e070 (CV into the median, with DDv2 in the triple) still scored IE 93.4.
- **Alternative rejected:** keep road in the group and mark only the DAC-trained planner "not comparable". This breaks
  the rule that one exam is shared by the planners being compared.
- **Change (evaluator `ie_v6`):**
  - The exam is composed for exactly the **2** planners of each rated pair (x = 2, y ≥ 3 metrics).
  - Bank, store, calibration, LLM, 5 runs and per-facet majority vote are unchanged from v5.
  - The exam is frozen as `pair__<a>__<b>` v1 (driver `case1_navsim/experiments/drivers/pair_exams_v6.sh`, all 28
    planner pairs).
  - `road_departure` is dropped only when one of the **two** planners has DAC lineage.
- **Pair score:** S_A − S_B in that pair's exam, used for pair accuracy and H5. NaN = abstain.
- **Ranking of 3 or more planners:** built only from pairwise results.
  - Copeland points: win 1, tie or abstain 0.5. Ties in points (cycles) are broken by the mean pairwise margin.
  - Per-plan scene score = 200 × points + mean margin. It is used for take-over AUC and the planner-level Kendall τ.
  - Planner-level ranking over the 8 planners: `case1_navsim/experiments/ie_v6_pairs.py`. There a pair is a tie when
    its 95% log-bootstrap CI contains 0.
- **H5:** unchanged in wording, sessions, test and α, but the evaluator is now **ie_v6** instead of ie_v3.
  - ie_v3 (group exams) stays in `key.json`. The same statistic is reported for it as descriptive only.
- **Scripts:**
  - `exp1_add_ie_v6.py` writes `scores.ie_v6`, `pair_diff.ie_v6` and `ie_v6_exam`.
  - `exp1_external_validity_analysis.py` reads `pair_diff` for evaluators that have it. Every other evaluator is
    computed exactly as before.
- **Known limitation:** pairs with DDv2 or ReCogDrive-RL on either side still have no road facet. For example, in e070
  the CV-vs-DDv2 pair has none, but CV-vs-DiffusionDrive now has it.

## Amendment v7: collision as a mandatory gate of the safety exam (2026-11-12, after session 3, before session 4; user decision)

Written after session 3 was rated and analysed. Session 3 is therefore a **development set** for this amendment: an
exploratory analysis of sessions 1–3 (labels from the "which is safer" question only) showed that where ie_v6 and PDMS
disagreed in session 3, ie_v6 won every pair in which only PDMS's progress/comfort terms differed (13/13) and lost every
pair in which one plan had a hard failure — collision, TTC or drivable area (11/11). The answer store held 240 answers,
all from sessions 1–3, when this was checked on 2026-11-12. The hashes are in `prereg_hashes.json` under
`amendment_v7_ie_v7_collision_gate`.

- **Change (evaluator `ie_v7`):** collision becomes a mandatory part of every IE safety exam, as a gate rather than a
  scored metric.
  - Collision is IE's own check (`independent_examiner/stage4_evidence/metrics/safety/collision.py`), not the PDMS code:
    the executed ego footprint overlaps any road user or object of the scene (vehicles, pedestrians, bicycles, generic
    objects, cones, barriers, signs). A contact is not ego's fault if ego is stopped (< 0.05 m/s, the official scorer's threshold) or the overlap
    lies behind ego's rear axle (hit from behind). Objects overlapping ego at t = 0 and logged collided tracks are dropped.
  - Per plan, in the frozen ie_v6 pair exam (unchanged): S_v7 = 0 if the plan collides, else S_v6. A colliding plan scores
    0 even where S_v6 is NaN. Both plans colliding gives a tie.
  - Pair score S_A − S_B and the within-scene Copeland ranking are built exactly as for ie_v6.
  - Collision shares its measurement principle with PDMS's no-collision term, which the RL planners trained on. This
    exception to the lineage rule is deliberate and holds only for the gate; the scored exam metrics keep the rule.
  - Values: `goal_exam_full_v3/collision/<planner>.csv` (`add_collision.py`); key: `exp1_add_ie_v7.py`.
  - Check against PDMS NC over the 8 planners x 12146 scenes: agreement 99.25%, Cohen's κ 0.941. Of the 435 plans with
    NC < 1 and no IE collision, 360 are rear contacts (IE: hit from behind) and 74 have no footprint contact in IE.
- **H6 (confirmatory):** on labelled pairs from the rater's sessions 4–6 where ie_v7 and PDMS order the pair in opposite
  directions (both decisive), ie_v7 matches the label more often than chance (p > 0.5). Same test as H5: one-sided cluster
  bootstrap over scenes at α = 0.05 (2000 draws, seed 0), exact binomial as a check; a single test, not in the Holm set.
- **Rating page (user decision, 2026-11-12):** from session 4 on, the page asks only "which plan is safer?"; the
  take-over question is not shown (page version 4; records store `takeover: {}`). Labels, gold pairs and the quality
  gate use only that question and are unchanged. **H4 (take-over AUC) is therefore computed on sessions 1–3 only**
  (225 plans with a vote), and its result is reported as such.
- **Unchanged:** H1 to H5 (H5 stays on ie_v6, sessions 3–6), labels, quality gate, strata, single-rater rules. ie_v7 on
  sessions 1–3 is reported descriptively only.
- **Not changed, known limitation:** drivable-area departure is not made mandatory (user decision); pairs with DDv2 or
  ReCogDrive-RL still have no road facet. H6 has fewer pairs than H5 (sessions 4–6 only, roughly 60–75 disagreement
  pairs expected) and is reported as is.
