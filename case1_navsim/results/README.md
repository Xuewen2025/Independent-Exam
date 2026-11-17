# Results (case 1)

## quantitative/

| Directory | Contents |
|---|---|
| `general_eval_full/<planner>/` | official PDMS per scene (`per_scene.csv`), summary, metadata, sanity report; `comparison.csv`, `paired_comparison.csv`, `figures/` |
| `goal_exam/exams/` | the 5 compositions of group `20261022T050803Z_openai-gpt-6-luna__x5` (with every LLM call logged under `<goal>/llm_calls/`), the two ablation compositions, the frozen exam `frozen__navtest_full_common__v1/`, `groups/`, the LLM cost ledgers `budget/` |
| `goal_exam/frozen_exams/navtest_full_common/v1.json` | frozen exam manifest (sha256 `11e044dc…`) |
| `goal_exam/stability/` | selection stability of the 5-run group |
| `goal_exam_full/inputs/`, `evidence/`, `scene_tags.json`, `redundancy/` | IE stages 2-4 for the 8 planners + human + PDM-Closed |
| `goal_exam_full/reports/frozen__navtest_full_common__v1__navtest_full_logsplit_v2/` | **final IE report** (8 planners; `report.md`, per-planner JSON, `robustness.json`) |
| `goal_exam_full/ablations/frozen__navtest_full_common__v1/` | ablations (run 2026-10-25 with the 6 common-exam planners) |
| `goal_exam_full/gpu_rerun/` | `final_report.md` / `final_report_zh.md` and step logs of the GPU re-run |
| `goal_exam_full/recogdrive/`, `recogdrive_cache/` | logs of adding ReCogDrive IL/RL to the frozen exam; trajectory cache |
| `goal_exam_full/RUN_*.md`, `*.log` | run documentation and driver logs (paths in them predate the restructure) |
| `goal_exam_full_goodhart/` | best-of-k candidates, selections, PDMS (`general/`), IE inputs + evidence, `analysis/` (dose-response, parameter sweep, summary report, blind rating) |
| `goal_exam_full_mutation/` | mutated human plans, PDMS, IE evidence, `analysis/mutation.*` |
| `independent_examiner/` | IE vs PDMS tables and figures, **`validity_report.md`** (V1-V6) |

## qualitative/

| Directory | Contents |
|---|---|
| `goodhart_cases/` | selected cases where PDMS rose and the trajectory got worse (BEV overview, dose scene) |
| `goodhart_triptychs/` | camera projection + BEV + brake test per case, GIF animations DD vs k=20 with the human plan |
| `goodhart_report_cards/` | V5 report cards: top-4 IE drops, 4 random, 2 counter-examples |
| `mutation_report_cards/` | V5 report cards for the mutation test |
