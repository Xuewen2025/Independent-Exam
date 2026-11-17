#!/usr/bin/env bash
# Mutation test of the Independent Examiner (case1_navsim/experiments/ie_mutation_test.py). Re-run after any shutdown (score is redone).
set -euo pipefail
cd /home/ubuntu/evaluation
source case1_navsim/dataset/setup_navsim_env.sh
PY=/home/ubuntu/miniconda3/envs/navsim/bin/python
M=case1_navsim/results/quantitative/goal_exam_full_mutation; L=$M/logs; mkdir -p $L
ts() { date -u +%FT%TZ; }
[ -f $L/score.done ] || { echo "$(ts) score"; PYTHONPATH=. $PY case1_navsim/experiments/ie_mutation_test.py score --workers 7 > $L/score.log 2>&1; touch $L/score.done; }
[ -f $L/evidence.done ] || { echo "$(ts) evidence"; PYTHONPATH=. $PY case1_navsim/experiments/ie_mutation_test.py evidence --workers 7 > $L/evidence.log 2>&1; touch $L/evidence.done; }
echo "$(ts) ALL DONE"
