# Experiments (case 1)

All scripts run from the repo root: `source case1_navsim/dataset/setup_navsim_env.sh; PYTHONPATH=. $PY case1_navsim/experiments/<script>`.
`Q` = `case1_navsim/results/quantitative`, `L` = `case1_navsim/results/qualitative`.

| Experiment | Script(s) | Output |
|---|---|---|
| IE vs PDMS leaderboards, RL pairs (DD -> DDv2, ReCogDrive IL -> RL) | `independent_examiner_vs_pdms.py` | `Q/independent_examiner/ie_vs_pdms.{json,md}`, `fig_*.png` |
| Goodhart best-of-k: pick the best of DiffusionDrive's 20 candidates by PDMS (or by its safety terms), k = 1..20 | `goodhart_bestofn.py` (dump / score / select), then IE stages 2-4 with `--results-dir Q/goal_exam_full_goodhart`; `analyze_goodhart.py` | `Q/goal_exam_full_goodhart/analysis/dose_response.*`, `summary_report.md` |
| V2 mutation test: known-bad defects injected into the human plan | `ie_mutation_test.py` (score / evidence / analyze), `ie_mutation_analysis.py` | `Q/goal_exam_full_mutation/analysis/mutation.{json,md,png}` |
| V4 recovery-margin parameter sweep | `ie_param_sensitivity.py` | `Q/goal_exam_full_goodhart/analysis/param_sensitivity.*` |
| Qualitative cases (BEV, camera triptychs, GIFs) | `viz_goodhart_cases.py`, `viz_goodhart_qualitative.py` | `L/goodhart_cases/`, `L/goodhart_triptychs/` |
| V5 IE report cards | `viz_ie_report_cards.py [goodhart\|mutation]` | `L/goodhart_report_cards/`, `L/mutation_report_cards/` |
| V6 human blind rating | `blind_rating_export.py` (pairs + private key), `blind_rating_analysis.py <export dir>` (pre-registered) | `Q/goal_exam_full_goodhart/analysis/blind_rating/` (`key.json` is the answer key, never publish it). Page: https://claude.ai/artifact/VCfRJ9fzFxRRJQeo6aoJBx |
| Exp 1 external validity: blind pairwise safety / take-over ratings (v3, safety only), evaluators incl. IE v1 and IE v2 (pre-registered) | `exp1_external_validity_export.py` (sample + private key), `exp1_add_ie_v2.py` (secondary evaluator), `exp1_external_validity_analysis.py <export dir or answer code>` | `Q/exp1_external_validity/` (`PREREGISTRATION.md`, `prereg_hashes.json`; `key.json` never publish). Page: https://claude.ai/artifact/RAiPkvqPfabhgHXPTGcnUv |
| Exp 1 objective branch S-O: reactive-agent rollouts (IDM on logged paths) | `exp1_reactive_rollout.py --n 500` (feasibility) | `Q/exp1_external_validity/reactive_feasibility/` |
| IE v2 (v1 safety exam + progress gate) vs IE v1: leaderboard, RL pairs, Goodhart dose, safety mutants | `IE_CONFIG=v2 ... compute_goal_evidence.py` / `add_progress_gate.py`, then `ie_v2_safety.py` | `Q/independent_examiner_v2/ie_v2_safety.{json,md}` |

`drivers/` contains the resumable shell drivers of the paper's runs (`gpu_rerun.sh`, `gpu_rerun_partB.sh`,
`recogdrive_run.sh`, `goodhart_run.sh`, `mutation_run.sh`). Re-running one after a shutdown resumes from its `.done`
markers. `gpu_rerun.sh` backed up the earlier CPU results to a directory that was removed in the 2026-10-27 clean-up.
| IE v3: v1 safety bank + `road_departure_depth`; group exams (x = 3 planners composed together, y >= 3 metrics, LLM 5x + vote per group) | `independent_examiner/stage4_evidence/add_road_departure.py <store>`, `drivers/group_exams_v3.sh` (49 groups in `group_exams_v3.txt`), `ie_v3_groups.py` | `Q/<store>_v3/`, `Q/goal_exam/group_exams_v3/`, `Q/independent_examiner_v3/ie_v3_groups.{json,md}` |
| Exp 1 amendment v5: IE v3 per scene (the scene's own 3-planner group exam), H5 on sessions 3-6 | `exp1_add_ie_v3.py`; exploratory: `exp1_exploratory.py`, `viz_exp1_dac_cases.py` | `Q/exp1_external_validity/` (`scene_scores_ie_v3.json`), `L/exp1_dac_cases/` |
| "Learned the score, not the capability": DD -> DDv2 and ReCogDrive IL -> RL scene by scene (safety: recovery margin; comfort: lon jerk vs the jerk PDMS computes); Exp 1 scenes excluded | `viz_rl_score_vs_capability.py` | `L/rl_score_cases/` (`overview.png`, `safety_cases.png`, `comfort_cases.png`, `cases.json`) |
| IE v7 = IE v6 pair exams + mandatory collision gate (S_v7 = 0 if IE's own at_fault_collision = 1); Exp 1 amendment v7, H6 on sessions 4-6 (page asks only "which is safer" from session 4) | `independent_examiner/stage4_evidence/add_collision.py goal_exam_full_v3`, `exp1_add_ie_v7.py` | `Q/goal_exam_full_v3/collision/`, `Q/exp1_external_validity/scene_scores_ie_v7.json` |
| IE v4 Driving Competence: efficiency goal (bank v3; v2 results in `competence_eff_v2.*`) + PDMS-form composite (collision gate x (5 eff + 5 safety + 2 comfort)/12), dominance / weight-robust check; 28 pairs, RL pairs, rankings | `independent_examiner/stage4_evidence/add_efficiency.py goal_exam_full_v3` (IE_CONFIG=v4), `drivers/eff_pair_exams_v4.sh` (EXAM_VERSION=v3), `ie_competence.py`, `viz_competence_cases.py` | `Q/independent_examiner_v4/competence.{json,md}`, `L/competence_cases/` |
