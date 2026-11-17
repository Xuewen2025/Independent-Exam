#!/usr/bin/env bash
# IE v3 group exams (user decision 2026-11-02): for every planner triple in group_exams_v3.txt (exp 1 scene triples +
# the two RL comparisons with LTF), compose the safety exam for exactly those 3 planners 5x with the LLM (y = 3 metrics
# required), then freeze it by per-facet majority vote as exam id grp3__<a>__<b>__<c>, version v1.
# Resumable: a group with a .done marker (or a .lock dir of a live run) is skipped; remove stale .lock dirs after a shutdown; re-run this script after any shutdown. Parallel: N_JOBS groups.
set -u
cd /home/ubuntu/evaluation
export OPENROUTER_API_KEY=$(cat ~/.openrouter_key.goal-exam) IE_CONFIG=v3 PYTHONPATH=.
PY=/home/ubuntu/miniconda3/envs/navsim/bin/python
Q=case1_navsim/results/quantitative
D=$Q/goal_exam/group_exams_v3; mkdir -p $D/logs
LEDGER=$Q/goal_exam/exams/budget/gpt6luna_groups_v3_20261102.jsonl
N_JOBS=${N_JOBS:-16}

one() {
  planners=$1; name=grp3__${planners//,/__}
  [ -f $D/$name.done ] && return 0
  mkdir $D/$name.lock 2>/dev/null || return 0   # another driver instance owns this group
  trap "rmdir $D/$name.lock" RETURN
  [ -f $D/$name.failed ] && rm -f $D/$name.failed
  log=$D/logs/$name.log
  echo "[$(date -u +%FT%TZ)] start $name" >> $log
  if [ ! -f $D/$name.group ]; then
    $PY independent_examiner/stage6_exam_composition/compose_goal_exam.py --goals safety --planners $planners --group-exam \
      --min-exam-metrics 3 --model openai/gpt-6-luna --seed 0 --repeats 5 --tag $name \
      --empirical-redundancy $Q/goal_exam_full_v3/redundancy/empirical__navtest_full_logsplit_v2.json \
      --budget-usd 25 --budget-ledger $LEDGER >> $log 2>&1 || { echo "compose failed" >> $log; touch $D/$name.failed; return 1; }
    grep -o "stability group [^:]*" $log | tail -1 | awk '{print $3}' > $D/$name.group
  fi
  $PY independent_examiner/stage7_freeze/freeze_common_exam.py freeze --group $(cat $D/$name.group) --exam-id $name --version v1 >> $log 2>&1 \
    || { echo "freeze failed" >> $log; touch $D/$name.failed; return 1; }
  touch $D/$name.done; echo "[$(date -u +%FT%TZ)] done $name" >> $log
}
export -f one; export D Q PY LEDGER
cat case1_navsim/experiments/drivers/group_exams_v3.txt | xargs -P $N_JOBS -I{} bash -c 'one {}'
echo "[$(date -u +%FT%TZ)] all: $(ls $D/*.done 2>/dev/null | wc -l) done, $(ls $D/*.failed 2>/dev/null | wc -l) failed" | tee -a $D/driver.log
