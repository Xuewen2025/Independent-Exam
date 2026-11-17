#!/usr/bin/env bash
# 2026-10-22: every learned planner on the GPU. ltf / diffusiondrive / diffusiondrive_v2 already ran on
# the GPU (run-to-run diff 0), so only the two remaining CPU planners are re-run here:
# transfuser, ego_status_mlp (their CPU results move to *_cpu_backup). Calibration stays
# navtest_full_logsplit_v2_cal_v1 (user decision: reference population keeps its CPU values).
# Idempotent: re-run after any shutdown; finished steps are skipped, per-scene checkpoints resume.
#   part A (this file): general_eval -> extraction -> perturbation -> evidence
#   part B (gpu_rerun_partB.sh): majority-vote frozen exam -> report -> stability -> ablations
set -euo pipefail
cd /home/ubuntu/evaluation
source case1_navsim/dataset/setup_navsim_env.sh
export HF_HUB_OFFLINE=1 PLANNER_DEVICE=cuda
PY=/home/ubuntu/miniconda3/envs/navsim/bin/python
O=case1_navsim/results/quantitative/goal_exam_full/gpu_rerun; mkdir -p $O
RERUN="transfuser ego_status_mlp"
GE=case1_navsim/results/quantitative/general_eval_full
IN=case1_navsim/results/quantitative/goal_exam_full/inputs
BK=case1_navsim/results/quantitative/goal_exam_full/cpu_backup_20261022
ts() { date -u +%FT%TZ; }
par() {  # par <tag> <planners> cmd...: run cmd <planner> for each planner in parallel; fail if any fails
  local tag=$1 list=$2; shift 2; local pids=()
  for p in $list; do PYTHONPATH=. "$@" $p >> $O/${tag}_$p.log 2>&1 & pids+=($!); done
  local rc=0; for pid in "${pids[@]}"; do wait $pid || rc=1; done; return $rc
}

# 0. back up the CPU results once
if [ ! -f $BK/.done ]; then
  echo "$(ts) backup CPU results -> $BK"
  mkdir -p $BK/general_eval $BK/trajectories $BK/perturbation $BK/evidence
  for p in $RERUN; do
    mv $GE/$p $BK/general_eval/
    cp $IN/trajectories/$p.npz $BK/trajectories/
    cp $IN/perturbation/$p.npz $BK/perturbation/
  done
  cp $IN/extraction_metadata.json $IN/perturbation/perturbation_metadata.json $BK/
  cp case1_navsim/results/quantitative/goal_exam_full/evidence/*.csv $BK/evidence/
  touch $BK/.done
fi

# 1. general_eval on the GPU (resumes from <planner>/partial_results.jsonl)
todo=""; for p in $RERUN; do [ -f $GE/$p/sanity_report.json ] || todo="$todo $p"; done
if [ -n "$todo" ]; then echo "$(ts) general_eval (GPU):$todo"; par general_eval "$todo" $PY case1_navsim/benchmark/run_general_eval.py --split navtest_full --planner
else echo "$(ts) general_eval: done, skipped"; fi
echo "$(ts) general_eval comparison"
PYTHONPATH=. $PY - > $O/general_comparison.log 2>&1 <<'EOF'
import csv, json
from pathlib import Path
from general_eval import general_eval_runner as ger
from planners.registry import available_planners
d = Path("case1_navsim/results/quantitative/general_eval_full")
names = [p for p in available_planners() if (d / p / "summary.json").exists()]
summaries = {p: json.load(open(d / p / "summary.json")) for p in names}
ger.save_comparison_csv(summaries, d / "comparison.csv")
tokens = {p: sorted(r["scene_token"] for r in csv.DictReader(open(d / p / "per_scene.csv"))) for p in names}
issues = [f"{p}: token set differs from {names[0]}" for p in names if tokens[p] != tokens[names[0]]]
per = {p: json.load(open(d / p / "sanity_report.json"))["issues"] for p in names}
report = {"split": "navtest_full", "planners": names, "passed": not issues and not any(per.values()), "per_planner": per, "cross_planner": issues}
ger.save_json(report, d / "sanity_report.json")
for p in names:
    s = summaries[p]
    print(f"{p:<20}{s['number_of_scenes']:>7}{s['mean_pdms']:>10.4f}  NC {s['mean_nc']:.4f}  DAC {s['mean_dac']:.4f}  EP {s['mean_ep']:.4f}")
print("sanity passed:", report["passed"])
EOF
cat $O/general_comparison.log
PYTHONPATH=. $PY case1_navsim/benchmark/analyze_general_eval.py --split navtest_full > $O/general_analysis.log 2>&1

# 2. extraction (overwrites the two sources' trajectories, merges metadata; resumes from .partial_*.pkl)
if [ ! -f $O/extraction.done ]; then
  echo "$(ts) extraction (GPU): $RERUN"
  PYTHONPATH=. $PY independent_examiner/stage2_trajectory_extraction/extract_goal_exam_inputs.py --split navtest_full --sources ${RERUN// /,} >> $O/extract.log 2>&1
  touch $O/extraction.done
else echo "$(ts) extraction: done, skipped"; fi

# 3. perturbation re-simulation for the two sources (merged; resumes from .partial_*.npz)
if [ ! -f $O/perturbation.done ]; then
  echo "$(ts) perturbation: $RERUN"
  PYTHONPATH=. $PY independent_examiner/stage2_trajectory_extraction/extract_perturbation_inputs.py --split navtest_full --workers 8 --sources ${RERUN// /,} >> $O/perturb.log 2>&1
  touch $O/perturbation.done
else echo "$(ts) perturbation: done, skipped"; fi

# 4. evidence (all sources)
if [ ! -f $O/evidence.done ]; then
  echo "$(ts) evidence"; PYTHONPATH=. $PY independent_examiner/stage4_evidence/compute_goal_evidence.py --split navtest_full --workers 8 > $O/evidence.log 2>&1
  touch $O/evidence.done
else echo "$(ts) evidence: done, skipped"; fi

echo "$(ts) part A done"
if [ -f case1_navsim/experiments/drivers/gpu_rerun_partB.sh ]; then bash case1_navsim/experiments/drivers/gpu_rerun_partB.sh; fi
