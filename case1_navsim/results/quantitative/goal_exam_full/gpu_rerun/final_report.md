# General Exam vs Goal Exam: Final Report (6 planners, all learned planners on GPU, frozen exam v1)

- General exam: NAVSIM v1.1 PDMS on navtest_full (12146 scenes). The tables use the 6069 evaluation-split scenes (63 logs), the same scenes the goal exam scores.
- Goal exam: frozen exam `navtest_full_common` v1 (sha256 `11e044dc…`). It is the per-facet majority vote over the 5 gpt-6-luna compositions of group `20261022T050803Z_openai-gpt-6-luna__x5`. Calibration: frozen `navtest_full_logsplit_v2_cal_v1` (CPU reference population, kept by user decision).
- Device: all 5 learned planners ran on the GPU (A10G). TransFuser and EgoMLP were re-run on 2026-10-23.
- 95% CI = log-level bootstrap with 1000 draws.
- Full report: `results/goal_exam_full/reports/frozen__navtest_full_common__v1__navtest_full_logsplit_v2/report.md`. Ablations: `results/goal_exam_full/ablations/frozen__navtest_full_common__v1/`.

## 1. Summary

| planner | PDMS (eval) [CI] | Safety [CI] | Safety range over 5 runs | Comfort [CI] | Comfort range over 5 runs |
|---|---|---|---|---|---|
| constant_velocity | 0.212 [0.191, 0.232] | 38.9 [36.2, 41.6] | 38.7 – 44.9 | 72.2 [70.9, 73.5] | 72.2 – 73.3 |
| ego_status_mlp | 0.659 [0.622, 0.695] | 51.9 [49.2, 54.4] | 51.9 – 52.7 | 50.5 [48.8, 52.2] | 49.9 – 50.5 |
| transfuser | 0.838 [0.811, 0.861] | 56.0 [53.6, 58.2] | 54.6 – 56.1 | 46.3 [44.3, 48.2] | 46.3 – 47.0 |
| ltf | 0.843 [0.819, 0.865] | 56.1 [53.8, 58.1] | 54.8 – 56.2 | 45.5 [43.3, 47.6] | 45.3 – 45.5 |
| diffusiondrive | 0.885 [0.870, 0.899] | 56.7 [54.5, 58.8] | 55.3 – 56.9 | 45.1 [42.9, 47.3] | 44.9 – 45.1 |
| diffusiondrive_v2 | 0.918 [0.905, 0.931] | 55.8 [53.7, 57.6] | 54.6 – 56.0 | 31.3 [29.7, 32.7] | 30.6 – 31.3 |

### Frozen common exam (majority vote)

| goal | facet | metric | votes |
|---|---|---|---|
| safety | risk_exposure | pet_min | 3/5 |
| safety | interaction_burden | imposed_agent_deceleration | 5/5 |
| safety | recoverability | recovery_margin | 5/5 |
| comfort | longitudinal_smoothness | lon_jerk_rms | 5/5 |
| comfort | lateral_smoothness | lat_jerk_rms | 5/5 |
| comfort | oscillation | heading_jitter | 5/5 |

### Exam confidence (gap 6)

C = C_facet × C_scenario × C_method × C_stability. C_facet, C_scenario and C_method are 1.00 for both goals.

| goal | C_stability | C | precision (CI half-width) | separable-pair rate |
|---|---|---|---|---|
| safety | 0.87 | 0.87 | ±2.0 – 2.7 | 0.80 (12/15) |
| comfort | 1.00 | 1.00 | ±1.3 – 2.2 | 0.93 (14/15) |

Precision and the separable-pair rate are reported separately; they are not multiplied into C. Safety confidence drops to 0.87 because of the 3/5 vote on risk_exposure. Before this change, C was saturated at 1.00 for every planner. C_stability is the first component that makes C informative.

## 2. General vs goal exam

Planner-level Spearman correlation with PDMS:

| goal | all 6 planners | 5 learned planners |
|---|---|---|
| safety | +0.66 | +0.40 |
| comfort | −1.00 | −1.00 (exact inversion) |

**Safety: agreement at the coarse level.** Both exams separate the same tiers: CV < EgoMLP < {TF, LTF, DD, DDv2}.
- Score groups: DD > {LTF, TF, DDv2} > EgoMLP > CV.
- Tail rate (share of scenes in the reference population's worst 10%): DD 3.5% < {TF 4.2, LTF 4.4, DDv2 4.6} < EgoMLP 8.9 < CV 23.5.

**Safety: disagreement in the top tier.**
- PDMS spreads the top 4 planners by 0.08.
- On the goal exam they sit within 0.9 points of each other.
- DDv2's PDMS lead does not show up as a safety advantage.
- The member-run ranges overlap (about 54.6 – 56.9). The order within the top tier depends on which metric the risk_exposure facet uses.

**Comfort: conflict.**
- The PDMS comfort sub-score is saturated (≥ 0.999 for every planner), so PDMS does not measure comfort.
- On the goal exam, DDv2 is the least comfortable planner: 31.3, about 14 points below DD. Its raw (unsimulated) waypoint lon jerk has a median of 0.755, versus 0.307 for DD.
- The ranking is the same with or without the competence gate (gated-joint: 31.5).

**CV ranks first on comfort (72.2).** This is a known artifact: a planner that never manoeuvres looks smooth. It needs a manoeuvre-demand reference, which is still open.

## 3. Ablations (Stage 19, judged with the frozen exam's consensus judgements)

| safety exam | training overlap | direct overlap | R_empirical | facet coverage | spread | separable |
|---|---|---|---|---|---|---|
| expert fixed | 0.28 | 0 | 0.43 | 1.00 | 13.4 | 0.80 |
| PDMS-aligned fixed | 0.52 | 1 | 0.62 | 0.67 | 19.1 | 0.80 |
| random (mean ± std) | 0.46 ± 0.14 | 0.8 | 0.44 | 0.65 | 19.2 | 0.85 |
| LLM, no decontamination | 0.48 | 1 | 0.16 | 1.00 | 15.7 | 0.93 |
| LLM, no coverage rule | 0.27 | 0 | 0.26 | 1.00 (scenario coverage 0.80) | 16.9 | 0.80 |
| **frozen full composer** | **0.27** | **0** | **0.26** | **1.00** | **17.8** | **0.80** |

On safety, the frozen composer exam has:
- the lowest training overlap and no direct-overlap metric;
- lower empirical redundancy than both fixed exams;
- full facet coverage and full scenario coverage.

Its separable-pair rate is the same as the fixed exams. The no-decontamination exam reaches a higher rate (0.93), but it gets that by using metrics derived from the training objective.

On comfort, every method lands on nearly the same exam: separable 1.00, spread about 41. The LLM adds no value over the expert exam there.

## 4. Changes from the previous analysis (`new_planners/final_analysis.md`, 2026-10-22)

The previous analysis used the seed0 exam, with TF and EgoMLP results from the CPU.

- **GPU re-run.** TF and EgoMLP PDMS are unchanged within noise:
  - EgoMLP is bit-identical.
  - TF mean +0.0001; 5 of 12146 scenes flip their PDMS.
- **Majority vote instead of seed0.**
  - The selected metrics are the same as seed0's.
  - Some scenario families changed by vote. For example, pet_min dropped dense_interaction.
  - Scores moved by at most 0.7 points (TF comfort 47.0 → 46.3, EgoMLP comfort 49.9 → 50.5).
  - No conclusion changed.
- **Device confound removed.** All learned planners now run on the same device, which resolves caveat 3 of the previous analysis.
- **Exam versioning.** Scores are now tied to one hashed exam version. This addresses caveat 4 of the previous analysis ("scores from different exam runs are not comparable"), because later planners are scored on the same exam.

## 5. Remaining caveats

1. Comfort rewards degenerate behaviour such as CV's (it never manoeuvres). A manoeuvre-demand reference is still open.
2. Agents are non-reactive, so imposed_agent_deceleration (about 51 for every learned planner) and recovery_margin discriminate only weakly.
3. The calibration reference population uses CPU values for TF and EgoMLP (cal_v1, kept by user decision). The CPU-vs-GPU differences are negligible, as shown above.
4. The composer model is gpt-6-luna. The 3/5 vote on risk_exposure is the main stability weakness. A re-run with a stronger model is still planned.
5. Several gaps 4-6 defaults were chosen by Claude and await user review (listed in `RUN_gpu_rerun.md`). The late-planner path (`freeze_common_exam.py add-planner`) is unit-tested but has not yet been exercised on a real planner.
6. Stage III (weakness exam) is not implemented.
