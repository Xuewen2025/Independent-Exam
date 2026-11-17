#!/usr/bin/env bash
# Goodhart dose-response (best-of-k by the official score over DiffusionDrive's 20 candidates), see
# case1_navsim/experiments/goodhart_bestofn.py and case1_navsim/results/quantitative/goal_exam_full/RUN_goodhart.md. Idempotent: re-run after any shutdown.
set -euo pipefail
cd /home/ubuntu/evaluation
source case1_navsim/dataset/setup_navsim_env.sh
export HF_HUB_OFFLINE=1 PLANNER_DEVICE=cuda
PY=/home/ubuntu/miniconda3/envs/navsim/bin/python
G=case1_navsim/results/quantitative/goal_exam_full_goodhart; L=$G/logs; mkdir -p $L
ts() { date -u +%FT%TZ; }
echo "$(ts) dump";   PYTHONPATH=. $PY case1_navsim/experiments/goodhart_bestofn.py dump >> $L/dump.log 2>&1
echo "$(ts) score";  PYTHONPATH=. $PY case1_navsim/experiments/goodhart_bestofn.py score --workers 7 >> $L/score.log 2>&1
echo "$(ts) select"; PYTHONPATH=. $PY case1_navsim/experiments/goodhart_bestofn.py select > $L/select.log 2>&1
SRC=$(ls $G/inputs/trajectories | sed 's/\.npz$//' | grep -v '^human$' | paste -sd,)
if [ ! -f $L/perturbation.done ]; then
  echo "$(ts) perturbation"; PYTHONPATH=. $PY independent_examiner/stage2_trajectory_extraction/extract_perturbation_inputs.py --split navtest_full --results-dir $G --workers 7 --sources $SRC >> $L/perturb.log 2>&1
  touch $L/perturbation.done
fi
if [ ! -f $L/evidence.done ]; then
  echo "$(ts) evidence"; PYTHONPATH=. $PY independent_examiner/stage4_evidence/compute_goal_evidence.py --split navtest_full --results-dir $G --workers 7 > $L/evidence.log 2>&1
  touch $L/evidence.done
fi
echo "$(ts) ALL DONE"
