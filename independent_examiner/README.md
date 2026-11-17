# Independent Examiner

For each driving goal (safety, comfort) the examiner composes its own exam from a metric bank, excludes every metric
that shares a definition, signal or measurement principle with a planner's training objective, covers each facet of
the goal with distinct measurement methods, freezes the exam with a fixed calibration, and scores every planner,
including planners added later, on the same versioned test.

The module is benchmark-agnostic. Case-specific inputs (planner training cards, scene token -> log map) and the
results location default to the NAVSIM case study and can be redirected with environment variables
(`paths.py`: `IE_RESULTS_ROOT`, `IE_QUALITATIVE_ROOT`, `IE_PLANNER_CARDS`, `IE_TOKEN_LOG_MAP`).
Stage 2 is the only stage that talks to the benchmark (it runs the planners and the official simulator).

## Pipeline

| Stage | Directory | What it does | Main entry point |
|---|---|---|---|
| 1 | `stage1_goal_definition/` | Goals and their facets (`goals.yaml`), metric bank per goal (`banks/*.yaml`), scenario families (`scenarios.yaml`). Planner training cards live with the case (`case1_navsim/planners/training_cards/`). | (configuration) |
| 2 | `stage2_trajectory_extraction/` | Each source's raw waypoints and the same plan executed by the official LQR + bicycle simulator; planner-independent scene context; small perturbations of the raw plan re-simulated officially. | `extract_goal_exam_inputs.py`, `extract_perturbation_inputs.py` |
| 3 | `stage3_scenario_tagging/` | Rule-based scenario families from the logged scene only (never from an evaluated planner). | run inside stage 4 |
| 4 | `stage4_evidence/` | Deterministic implementations of every bank metric; per-scene evidence for every source; empirical redundancy (\|Spearman\|) on the reference population. | `compute_goal_evidence.py`, `compute_empirical_redundancy.py` |
| 5 | `stage5_calibration/` | Frozen calibration/evaluation split by log; frozen reference distributions per metric and scenario family (mid-rank percentile). | `make_log_split.py`, `build_reference_calibration.py` |
| 6 | `stage6_exam_composition/` | Lineage decontamination, semantic redundancy, facet coverage C(f,m), scenario assignment, exam composition. The LLM proposes; code verifies the hard rules and rejects (never repairs) any violation; every call is logged. | `compose_goal_exam.py` |
| 7 | `stage7_freeze/` | Per-facet majority vote over N compositions, sha256-hashed versioned manifest, adding planners after freezing (contaminated facets marked not comparable). | `freeze_common_exam.py` |
| 8 | `stage8_scoring/` | Goal score (100 x mean normalized metric score), exam confidence C, log-bootstrap CIs, tail risk, competence-gated comfort, reports. | `run_goal_exam.py` |
| 9 | `stage9_exam_quality/` | Selection stability over repeated compositions and ablations (no decontamination, no coverage constraints, fixed and random exams). | `analyze_selection_stability.py`, `run_ablations.py` |

Shared: `registry.py` (strict loaders for the stage-1 inputs, split -> results-dir map), `paths.py`, `tests/`.

## Running it (case 1, as used in the paper)

```bash
source case1_navsim/dataset/setup_navsim_env.sh; PY=/home/ubuntu/miniconda3/envs/navsim/bin/python; export PYTHONPATH=.
CAL="--split navtest_full --calibration-id navtest_full_logsplit_v2_cal_v1 --scene-split navtest_full_logsplit_v2"

# stage 2  (planner PDMS must exist first: case1_navsim/benchmark/run_general_eval.py)
$PY independent_examiner/stage2_trajectory_extraction/extract_goal_exam_inputs.py --split navtest_full
$PY independent_examiner/stage2_trajectory_extraction/extract_perturbation_inputs.py --split navtest_full --workers 8
# stages 3 + 4
$PY independent_examiner/stage4_evidence/compute_goal_evidence.py --split navtest_full --workers 8
$PY independent_examiner/stage4_evidence/compute_empirical_redundancy.py --split navtest_full --scene-split navtest_full_logsplit_v2
# stage 5  (done once; both outputs are frozen, never rebuild them for a published exam)
$PY independent_examiner/stage5_calibration/make_log_split.py --split-id navtest_full_logsplit_v2
$PY independent_examiner/stage5_calibration/build_reference_calibration.py $CAL
# stage 6  (needs OPENROUTER_API_KEY; 5 repeated compositions)
$PY independent_examiner/stage6_exam_composition/compose_goal_exam.py --model openai/gpt-6-luna --repeats 5 \
    --empirical-redundancy case1_navsim/results/quantitative/goal_exam_full/redundancy/empirical__navtest_full_logsplit_v2.json
# stage 7
$PY independent_examiner/stage7_freeze/freeze_common_exam.py freeze --group <group id> --exam-id navtest_full_common --version v1
# stage 8
$PY independent_examiner/stage8_scoring/run_goal_exam.py $CAL --exam-run frozen__navtest_full_common__v1
# stage 9
$PY independent_examiner/stage9_exam_quality/analyze_selection_stability.py --group <group id>
$PY independent_examiner/stage9_exam_quality/run_ablations.py $CAL --full-run frozen__navtest_full_common__v1 \
    --no-decontam-run <run id> --no-coverage-run <run id>
```

The frozen exam of the paper: `navtest_full_common` v1 (sha256 `11e044dc…`), group `20261022T050803Z_openai-gpt-6-luna__x5`,
manifest `case1_navsim/results/quantitative/goal_exam/frozen_exams/navtest_full_common/v1.json`,
calibration `stage5_calibration/reference/navtest_full_logsplit_v2_cal_v1.json`.

## Things that must not be edited

- `stage1_goal_definition/banks/*.yaml`: the frozen exam and the calibration record hashes of the bank entries; any
  byte change makes scoring refuse. Their `implementation_path` fields still name the pre-2026-10-27 locations
  (`goal_exam/metrics/...`); the code now lives in `stage4_evidence/metrics/`.
- `stage5_calibration/reference/*.json`, `stage5_calibration/scene_splits/*.yaml`, the frozen manifest: frozen inputs.

Docstrings inside the modules keep the composer's original step numbering (e.g. "Stage 3: lineage", "Stage 5:
coverage"); the stage directories above follow the pipeline order.
