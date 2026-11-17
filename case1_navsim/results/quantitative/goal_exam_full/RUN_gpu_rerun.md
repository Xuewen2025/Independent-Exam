# RUN: GPU re-run of transfuser + ego_status_mlp (gaps 4-6 follow-up)

Living run log. **Read this first after any disconnect / workspace auto-stop.** Newest entries at the bottom of the log.

## Goal
All learned planners on the GPU (user decision 2026-10-22). ltf / diffusiondrive / diffusiondrive_v2 already ran on
GPU; this run re-runs **transfuser** and **ego_status_mlp** on GPU, then rebuilds evidence for all sources and
produces the final general + goal exam report.
Calibration stays **navtest_full_logsplit_v2_cal_v1** (CPU reference population, user chose to keep it).

## Pipeline & status

| # | Step | Driver | Done marker | Status |
|---|---|---|---|---|
| 0 | Back up CPU results | gpu_rerun.sh | `cpu_backup_20261022/.done` | ✅ 2026-10-22 07:08 |
| 1 | general_eval (GPU) x2 | gpu_rerun.sh | `general_eval_full/<p>/sanity_report.json` | ✅ 2026-10-23 05:46 (GPU PDMS transfuser .8340, ego_status_mlp .6552; sanity passed) |
| 2 | extraction (trajectories) | gpu_rerun.sh | `gpu_rerun/extraction.done` | ✅ 2026-10-23 18:18 |
| 3 | perturbation re-sim | gpu_rerun.sh | `gpu_rerun/perturbation.done` | ✅ 2026-10-23 18:28 |
| 4 | evidence (all 8 sources, no per-scene checkpoint) | gpu_rerun.sh | `gpu_rerun/evidence.done` | ✅ 2026-10-25 04:56 |
| 5 | Implement gaps 4-6 (frozen versioned exam, majority vote N=5, C_stability) | code | `goal_exam/tests/test_frozen_exam.py` | ✅ 2026-10-25 (34 tests pass; smoke-tested on a throwaway `devtest` exam) |
| 6 | Part B: freeze -> report -> stability -> ablations | `gpu_rerun_partB.sh` (auto-run at end of part A) | `gpu_rerun/partB_<step>.done` | ✅ 2026-10-25 04:59 |
| 7 | Final general + goal exam report | — | `gpu_rerun/final_report.md` | ✅ 2026-10-25 |

Rough durations from the previous run (3 planners): general_eval ~55 min, extraction ~56 min, perturbation ~13 min,
evidence ~70 min. Part A total ≈ 3 h.

## How to resume
```bash
cd /home/ubuntu/evaluation
ps aux | grep -E "gpu_rerun|run_general_eval|extract_|compute_goal_evidence" | grep -v grep   # anything alive?
tail -5 results/goal_exam_full/gpu_rerun.log                                               # last step reached
# if nothing is alive and part A is not finished -> restart (idempotent, per-scene checkpoints resume):
nohup setsid bash results/goal_exam_full/gpu_rerun.sh >> results/goal_exam_full/gpu_rerun.log 2>&1 < /dev/null &
```
Progress checks:
- general_eval: `wc -l results/general_eval_full/<p>/partial_results.jsonl` (12146 scenes per planner)
- per-step logs: `results/goal_exam_full/gpu_rerun/*.log`
- `gpu_rerun.sh` runs `gpu_rerun_partB.sh` automatically at the end **if that file exists**.

## Gaps 4-6 implementation (2026-10-25)
- `goal_exam/composer/frozen_exam.py` + `scripts/freeze_common_exam.py` (`freeze`, `add-planner`); spec v3 in `schema.py`;
  `scorer.py` (C_stability, not-comparable flag); `run_goal_exam.py` (hash check, member-run score range, precision, separable-pair rate).
- Vote input = existing group `20261022T050803Z_openai-gpt-6-luna__x5` (no new LLM calls; bank/card hashes verified unchanged).
  Frozen exam: `navtest_full_common` v1 -> manifest `results/goal_exam/frozen_exams/navtest_full_common/v1.json`, exam dir
  `results/goal_exam/exams/frozen__navtest_full_common__v1`. Expected picks: safety pet_min (3/5) / imposed_agent_deceleration / recovery_margin;
  comfort lon_jerk_rms / lat_jerk_rms / heading_jitter (all 5/5).
- Defaults I chose (user to review): consensus lineage tie -> exclude; semantic tie -> more severe relation; coverage = mean over runs;
  scenarios = families in a majority of runs; C_stability = mean over facets of the vote frequency; late planner gets no extension.

## Caveats
- Step 0 **moved** the CPU transfuser/ego_status_mlp results out of `general_eval_full/` into
  `cpu_backup_20261022/general_eval/`; until step 1 finishes, `general_eval_full/` only holds 4 planners.
- Evidence step restarts from scratch if interrupted (no per-scene checkpoint).
- Decisions for gaps 4-6: see memory `goal-exam-phase2-decisions.md` (2026-10-22 entry). Ask the user before
  deviating.

## Log
- 2026-10-22 07:08:54 UTC — first start; step 0 done; machine auto-stopped 07:09 during general_eval log loading (no checkpoint written).
- 2026-10-23 04:55:55 UTC — restarted `gpu_rerun.sh` (nohup setsid); general_eval for both planners started from scratch on GPU (A10G).
- 2026-10-23 05:46:50 UTC — step 1 general_eval done for both (transfuser .8340, ego_status_mlp .6552, sanity passed). Extraction started 05:47.
- 2026-10-23 06:20 UTC — machine shut down (auto-stop) during extraction at ~6780/12146; `.partial_transfuser_ego_status_mlp.pkl` kept.
- 2026-10-23 17:51:00 UTC — restarted `gpu_rerun.sh` after reboot (17:27); step 1 skipped, extraction resumed from 6780/12146 (ETA ~30 min).
- 2026-10-23 18:18 UTC — extraction done; 18:28 perturbation done; evidence started.
- CPU vs GPU check: ego_status_mlp bit-level identical (traj max diff 3e-5, 0 PDMS/perturbation changes); transfuser mean PDMS +0.0001 (95% CI [-0.0002,+0.0004]), 5/12146 scenes flip PDMS, 15 scenes change perturbation outcomes, waypoint max diff 2.2 cm.
- 2026-10-23 ~19:02 UTC — 6th shutdown killed the evidence step (last evidence.log write 19:02; no checkpoint).
- 2026-10-25 03:46 UTC — machine back up 03:15; restarted `gpu_rerun.sh`; steps 1-3 skipped, evidence restarted from scratch.
- 2026-10-25 ~04:30 UTC — gaps 4-6 code + `gpu_rerun_partB.sh` written; part B runs automatically after evidence.
- 2026-10-25 04:56 UTC — evidence done; part B: freeze (sha 11e044dc…) -> report -> stability -> ablations, ALL DONE 04:59.
- 2026-10-25 — final report written: `gpu_rerun/final_report.md`. **Run complete.**
