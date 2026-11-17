# Other

- `requirements.txt`: minimal pip requirements of the pure-Python parts (the NAVSIM parts need the `navsim` conda env).
- `README_legacy_framework.md`: README of the earlier "planner behavioral profiling" framework (general eval +
  strength exam + weakness exam). It is kept for its NAVSIM install notes; the framework itself was removed.

## 2026-10-27 clean-up

A full backup of the repo before the clean-up is at `/home/ubuntu/evaluation_backup_20261027.tgz` (1.8 GB).
Everything removed below can be restored from it.

Removed code (unrelated to the Independent Examiner or never implemented):
- `weakness_exam/`, `profiling/`, `planner/__init__.py`. The interface moved to `case1_navsim/planners/planner_interface.py`.
- From `goal_exam/`: the `idea.tex` skeletons `goal_registry.py`, `metric_bank.py`, `strength_evaluator.py`,
  `independence_estimator.py`, and the 630-scene calibrations `reference/navtest630_v1.json` and `navtest630_v2.json`.
- `general_eval/epdms.py` (NAVSIM v2 stub).
- `configs/{goals,metrics,failure_types}.yaml`, the generic taxonomies of the old framework.
- Scripts: `generate_profile.py`, `run_strength_exam.py`, `run_weakness_exam.py`, `check_navtest_readiness.py`,
  `download_navsim_3planner_data.sh`, `run_metric_caching_3planner.sh`, `run_navtest_full_pipeline.sh`.
- `idea.tex`.

Removed results (superseded):
- `general_eval/` (630-scene subset), `general_eval_debug/`, `general_eval_full_cpu_backup/`, `goal_exam_debug/`.
- From `goal_exam/`: the 630-scene inputs, evidence, logs, reports, ablations and redundancy; `data_expansion/` logs;
  all exam compositions from before 2026-10-22, including the free-model runs and the 2026-10-15 5-run group;
  the interrupted run of 2026-10-21; the 2026-10-15 stability analysis and cost ledger.
- From `goal_exam_full/`:
  - `cpu_backup_20261022/`, `evidence_mvp_backup/`, `phase2_gpt6luna/`, `new_planners/`;
  - the matching drivers and logs, and `compose_full.log`;
  - the pre-freeze reports and ablations, and the 6-planner frozen report.
- `goal_exam_full_goodhart/_float32_backup_20261026/`.

Moved:
- `new_idea.tex` to `paper/notes/`.
- The scene token -> log map to `case1_navsim/dataset/`.
- Everything else into `independent_examiner/` and `case1_navsim/`.

After the move, the main outputs were re-run with the new code and compared with the stored results:
- The frozen-exam report, the IE-vs-PDMS tables, the dose-response and the mutation analysis are byte-identical. In
  the report JSONs, the only change is the recorded spec path.
- The stability analysis is identical.
- The ablations reproduce the stored scores for the 6 common-exam planners. The stored 6-planner file was kept.
