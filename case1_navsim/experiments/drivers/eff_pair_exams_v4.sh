#!/usr/bin/env bash
# IE v4 EFFICIENCY pair exams (user decision 2026-11-12): for every planner pair in pair_exams_v6.txt (all 28 of the 8 planners), compose the
# efficiency exam for exactly those 2 planners 5x with the LLM (y = 3 metrics
# required), then freeze it by per-facet majority vote as exam id effpair__<a>__<b>, version $EXAM_VERSION. Same composer, model, repeats and vote as v6.
# EXAM_VERSION=v1: first bank (2026-11-12); v2: unnecessary_decel needs a reference speed; v3: speedup_utilisation replaces
# limit_utilisation (user decisions 2026-11-12), see banks/efficiency.yaml.
# Resumable: a group with a .done marker (or a .lock dir of a live run) is skipped; remove stale .lock dirs after a shutdown; re-run this script after any shutdown. Parallel: N_JOBS groups.
set -u
cd /home/ubuntu/evaluation
export OPENROUTER_API_KEY=$(cat ~/.openrouter_key.goal-exam) IE_CONFIG=v4 PYTHONPATH=.
PY=/home/ubuntu/miniconda3/envs/navsim/bin/python
Q=case1_navsim/results/quantitative
EXAM_VERSION=${EXAM_VERSION:-v1}
D=$Q/goal_exam/eff_pair_exams_v4$([ $EXAM_VERSION = v1 ] || echo _$EXAM_VERSION); mkdir -p $D/logs
LEDGER=$Q/goal_exam/exams/budget/gpt6luna_effpairs_v4_${EXAM_VERSION}_20261112.jsonl
N_JOBS=${N_JOBS:-16}

one() {
  planners=$1; name=effpair__${planners//,/__}
  [ -f $D/$name.done ] && return 0
  mkdir $D/$name.lock 2>/dev/null || return 0   # another driver instance owns this group
  trap "rmdir $D/$name.lock" RETURN
  [ -f $D/$name.failed ] && rm -f $D/$name.failed
  log=$D/logs/$name.log
  echo "[$(date -u +%FT%TZ)] start $name" >> $log
  if [ ! -f $D/$name.group ]; then
    $PY independent_examiner/stage6_exam_composition/compose_goal_exam.py --goals efficiency --planners $planners --group-exam \
      --min-exam-metrics 3 --model openai/gpt-6-luna --seed 0 --repeats 5 --tag ${name}__$EXAM_VERSION \
      --empirical-redundancy $Q/goal_exam_full_v4/redundancy/empirical__navtest_full_logsplit_v2.json \
      --budget-usd 10 --budget-ledger $LEDGER >> $log 2>&1 || { echo "compose failed" >> $log; touch $D/$name.failed; return 1; }
    grep -o "stability group [^:]*" $log | tail -1 | awk '{print $3}' > $D/$name.group
  fi
  $PY independent_examiner/stage7_freeze/freeze_common_exam.py freeze --group $(cat $D/$name.group) --exam-id $name --version $EXAM_VERSION >> $log 2>&1 \
    || { echo "freeze failed" >> $log; touch $D/$name.failed; return 1; }
  touch $D/$name.done; echo "[$(date -u +%FT%TZ)] done $name" >> $log
}
export -f one; export D Q PY LEDGER EXAM_VERSION
cat ${PAIRS_FILE:-case1_navsim/experiments/drivers/pair_exams_v6.txt} | xargs -P $N_JOBS -I{} bash -c 'one {}'
echo "[$(date -u +%FT%TZ)] all: $(ls $D/*.done 2>/dev/null | wc -l) done, $(ls $D/*.failed 2>/dev/null | wc -l) failed" | tee -a $D/driver.log
