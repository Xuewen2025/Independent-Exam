#!/usr/bin/env bash
# ReCogDrive IL/RL (controlled pair: same frozen VLM + init, RL = DiffGRPO with PDMS reward) through the full
# pipeline, added to the frozen exam navtest_full_common v1 as LATE planners (gap 4 path).
# Idempotent: re-run after any shutdown (general_eval resumes per scene; plans are cached per input in
# case1_navsim/results/quantitative/goal_exam_full/recogdrive_cache, so extraction reuses general_eval's inference). See RUN_goodhart.md.
set -euo pipefail
cd /home/ubuntu/evaluation
source case1_navsim/dataset/setup_navsim_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PLANNER_DEVICE=cuda RECOGDRIVE_TRAJ_CACHE_DIR=case1_navsim/results/quantitative/goal_exam_full/recogdrive_cache
RPY=/home/ubuntu/miniconda3/envs/recogdrive/bin/python   # navsim env clone + transformers 4.37.2
PY=/home/ubuntu/miniconda3/envs/navsim/bin/python
O=case1_navsim/results/quantitative/goal_exam_full/recogdrive; mkdir -p $O
NEW="recogdrive_il recogdrive_rl"
GE=case1_navsim/results/quantitative/general_eval_full
IN=case1_navsim/results/quantitative/goal_exam_full/inputs
FROZEN=frozen__navtest_full_common__v1
REP=case1_navsim/results/quantitative/goal_exam_full/reports/${FROZEN}__navtest_full_logsplit_v2
CAL="--split navtest_full --calibration-id navtest_full_logsplit_v2_cal_v1 --scene-split navtest_full_logsplit_v2"
ts() { date -u +%FT%TZ; }
has_source() { $PY -c "import json,sys; sys.exit(0 if '$2' in json.load(open('$1'))['sources'] else 1)" 2>/dev/null; }
par() {  # par <tag> <planners> cmd...
  local tag=$1 list=$2; shift 2; local pids=()
  for p in $list; do PYTHONPATH=. "$@" $p >> $O/${tag}_$p.log 2>&1 & pids+=($!); done
  local rc=0; for pid in "${pids[@]}"; do wait $pid || rc=1; done; return $rc
}

# 1. general_eval (both in parallel on the GPU; resumes from partial_results.jsonl)
todo=""; for p in $NEW; do [ -f $GE/$p/sanity_report.json ] || todo="$todo $p"; done
if [ -n "$todo" ]; then echo "$(ts) general_eval:$todo"; par general_eval "$todo" $RPY case1_navsim/benchmark/run_general_eval.py --split navtest_full --planner
else echo "$(ts) general_eval: done, skipped"; fi

# 2. extraction (plans from the cache), merged into the main inputs
todo=""; for p in $NEW; do has_source $IN/extraction_metadata.json $p && [ -f $IN/trajectories/$p.npz ] || todo="$todo $p"; done
if [ -n "$todo" ]; then echo "$(ts) extraction:$todo"; par extract "$todo" $RPY independent_examiner/stage2_trajectory_extraction/extract_goal_exam_inputs.py --split navtest_full --sources
else echo "$(ts) extraction: done, skipped"; fi

# 3. perturbation for the new sources (merged)
todo=""; for p in $NEW; do has_source $IN/perturbation/perturbation_metadata.json $p || todo="$todo,$p"; done
if [ -n "$todo" ]; then echo "$(ts) perturbation:$todo"
  PYTHONPATH=. $PY independent_examiner/stage2_trajectory_extraction/extract_perturbation_inputs.py --split navtest_full --workers 7 --sources ${todo#,} >> $O/perturb.log 2>&1
else echo "$(ts) perturbation: done, skipped"; fi

# 4. evidence (all sources)
if [ ! -f $O/evidence.done ]; then echo "$(ts) evidence"; PYTHONPATH=. $PY independent_examiner/stage4_evidence/compute_goal_evidence.py --split navtest_full --workers 7 > $O/evidence.log 2>&1; touch $O/evidence.done
else echo "$(ts) evidence: done, skipped"; fi

# 5. late planners on the frozen exam: 5 lineage analyses each (gpt-6-luna), consensus, substitutes if contaminated
export OPENROUTER_API_KEY=$(cat ~/.openrouter_key)
for p in $NEW; do
  if [ -f case1_navsim/results/quantitative/goal_exam/exams/$FROZEN/safety/ExamSpecification_$p.json ]; then echo "$(ts) add-planner $p: done, skipped"; continue; fi
  echo "$(ts) add-planner $p"
  PYTHONPATH=. $PY independent_examiner/stage7_freeze/freeze_common_exam.py add-planner --exam-id navtest_full_common --version v1 --planner $p \
    --model openai/gpt-6-luna --repeats 5 --budget-usd 2 --budget-ledger case1_navsim/results/quantitative/goal_exam/exams/budget/gpt6luna_recogdrive_20261025.jsonl >> $O/add_planner.log 2>&1
done

# 6. report on the frozen exam with all 8 planners (the 6-planner report is kept as a backup)
[ -d ${REP}__6planners ] || cp -r $REP ${REP}__6planners
if [ ! -f $O/report.done ]; then echo "$(ts) report"; PYTHONPATH=. $PY independent_examiner/stage8_scoring/run_goal_exam.py $CAL --exam-run $FROZEN > $O/report.log 2>&1; touch $O/report.done; fi
echo "$(ts) ALL DONE"
