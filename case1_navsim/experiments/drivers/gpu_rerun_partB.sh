#!/usr/bin/env bash
# Part B of the GPU re-run (called by gpu_rerun.sh after part A; idempotent, re-run after any shutdown).
#   1. freeze: per-facet majority vote over the 5 compositions of the 2026-10-22 gpt-6-luna group
#      (gap 5) -> frozen, hashed exam navtest_full_common v1 (gap 4). No new LLM calls: the group's
#      inputs (bank, planner cards, empirical redundancy on the CPU reference population) are
#      unchanged by the GPU re-run; freeze_common_exam.py refuses if a bank/card hash changed.
#   2. report on the frozen exam (C_stability, precision, separable-pair rate, member-run score range; gap 6)
#   3. selection stability of the group, 4. Stage 19 ablations judged with the frozen exam's consensus.
set -euo pipefail
cd /home/ubuntu/evaluation
source case1_navsim/dataset/setup_navsim_env.sh
PY=/home/ubuntu/miniconda3/envs/navsim/bin/python
O=case1_navsim/results/quantitative/goal_exam_full/gpu_rerun
NP=case1_navsim/results/quantitative/goal_exam_full/new_planners
GROUP=20261022T050803Z_openai-gpt-6-luna__x5
EXAM_ID=navtest_full_common; VER=v1
FROZEN=frozen__${EXAM_ID}__${VER}
CAL="--split navtest_full --calibration-id navtest_full_logsplit_v2_cal_v1 --scene-split navtest_full_logsplit_v2"
ts() { date -u +%FT%TZ; }
step() {  # step <name> cmd...: skipped once $O/partB_<name>.done exists
  local name=$1; shift
  if [ -f $O/partB_$name.done ]; then echo "$(ts) partB $name: done, skipped"; return; fi
  echo "$(ts) partB $name"; PYTHONPATH=. "$@" > $O/partB_$name.log 2>&1; touch $O/partB_$name.done
}
run_of() { grep -o 'wrote .*' "$1" | tail -1 | awk '{print $2}' | xargs basename; }
NODEC=$(run_of $NP/compose_no_decontam.log); NOCOV=$(run_of $NP/compose_no_coverage.log)

step freeze $PY independent_examiner/stage7_freeze/freeze_common_exam.py freeze --group $GROUP --exam-id $EXAM_ID --version $VER
step report $PY independent_examiner/stage8_scoring/run_goal_exam.py $CAL --exam-run $FROZEN
step stability $PY independent_examiner/stage9_exam_quality/analyze_selection_stability.py --group $GROUP
step ablations $PY independent_examiner/stage9_exam_quality/run_ablations.py $CAL --full-run $FROZEN --no-decontam-run $NODEC --no-coverage-run $NOCOV
echo "$(ts) partB ALL DONE (report: case1_navsim/results/quantitative/goal_exam_full/reports/${FROZEN}__navtest_full_logsplit_v2/report.md)"
