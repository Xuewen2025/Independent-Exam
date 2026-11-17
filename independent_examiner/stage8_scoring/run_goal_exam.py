"""
independent_examiner/stage8_scoring/run_goal_exam.py

Deterministic Goal Exam execution (Stages 10-13 + report): loads the
validated ExamSpecifications of an exam run, maps every planner's raw
evidence onto the FROZEN reference calibration, and writes the capability
report. No LLM is involved at this point.

Usage:
    PYTHONPATH=. python independent_examiner/stage8_scoring/run_goal_exam.py --split navtest
    PYTHONPATH=. python independent_examiner/stage8_scoring/run_goal_exam.py --split debug --exam-run <run_id>

Outputs: case1_navsim/results/quantitative/goal_exam[_debug]/reports/<run_id>/{<planner>.json, report.md, report_meta.json, robustness.json}
(robustness.json / the "Robustness" report section: competence-gated comfort, safety tail,
log-bootstrap CIs -- supplementary, see goal_exam/evaluator/robustness.py)

Frozen exams (independent_examiner/stage7_freeze/freeze_common_exam.py, spec v3): every spec is checked against the
frozen manifest's sha256 before scoring; the report adds the goal-score range over the
group's member runs (each run's own exam), C_stability, and -- reported SEPARATELY, never
multiplied into C -- precision (log-bootstrap 95% CI half-width) and the exam's
separable-pair rate (share of planner pairs with P(a > b) outside [2.5%, 97.5%]).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402

from case1_navsim.planners.registry import available_planners  # noqa: E402

from independent_examiner.stage7_freeze.frozen_exam import check_frozen_spec  # noqa: E402
from independent_examiner.stage6_exam_composition.schema import validate_exam_spec  # noqa: E402
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402
from independent_examiner.stage8_scoring.robustness import robustness_analysis  # noqa: E402
from independent_examiner.stage8_scoring.scorer import diagnostics, score_exam  # noqa: E402
from independent_examiner.registry import BANKS_DIR, split_tokens, SPLITS, general_eval_results_dir, goal_exam_results_dir, load_bank, load_goals, scenario_families  # noqa: E402
from independent_examiner.stage8_scoring.profile_builder import write_reports  # noqa: E402

EXAMS_DIR = RESULTS_ROOT / "goal_exam" / "exams"
PLANNERS = tuple(available_planners())  # every planner registered in case1_navsim/planners/planners.yaml


def general_pdms(split: str, planner: str) -> float:
    path = general_eval_results_dir(split) / planner / "summary.json"
    with open(path) as f:
        return float(json.load(f)["mean_pdms"])


SUBSCORES = ("no_collision", "drivable_area_compliance", "ego_progress")


def general_per_scene(split: str, planner: str, tokens) -> tuple:
    """(PDMS sub-scores aligned with tokens, log name per token) from general_eval per_scene.csv."""
    with open(general_eval_results_dir(split) / planner / "per_scene.csv") as f:
        rows = {r["scene_token"]: r for r in csv.DictReader(f)}
    sub = {c: np.array([float(rows[t][c]) for t in tokens]) for c in SUBSCORES}
    return sub, [rows[t]["log_name"] for t in tokens]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--exam-run", default=None, help="default: case1_navsim/results/quantitative/goal_exam/exams/LATEST")
    parser.add_argument("--calibration-id", default="navtest_full_logsplit_v2_cal_v1", help="frozen calibration in stage5_calibration/reference/")
    parser.add_argument("--scene-split", default=None, help="frozen log split id; only its EVALUATION side is scored")
    parser.add_argument("--bootstrap", type=int, default=1000, help="log-bootstrap draws for the robustness section (0 = no CIs)")
    parser.add_argument("--gate-ep-min", type=float, default=0.5, help="comfort competence gate: NC = 1, DAC = 1, EP >= this")
    parser.add_argument("--tail-q", type=float, default=0.10, help="safety tail share (CVaR / tail rate)")
    parser.add_argument("--joint-gate-exclude", default="constant_velocity", help="comma list left out of the joint comfort gate")
    args = parser.parse_args()

    run_id = args.exam_run or (EXAMS_DIR / "LATEST").read_text().strip()
    exam_dir = EXAMS_DIR / run_id
    results = goal_exam_results_dir(args.split)
    calib = FrozenCalibration.load(args.calibration_id)
    calib_split = calib.data["scene_set"].get("scene_split_id")
    if calib_split != args.scene_split:
        sys.exit(f"calibration {calib.calibration_id} was built with scene split {calib_split!r}; pass --scene-split {calib_split}")
    if args.scene_split:
        store = EvidenceStore(results, tokens=split_tokens(args.scene_split, "evaluation", EvidenceStore(results).all_tokens))
    else:
        store = EvidenceStore(results)
    goals = load_goals()

    profiles = []
    specs = {}
    composer_model = None
    frozen_ref = None
    # planners with an ExamSpecification in this exam run (older runs cover fewer planners)
    planners = [p for p in PLANNERS if any((exam_dir / g / f"ExamSpecification_{p}.json").exists() for g in goals)]
    for planner in planners:
        profile = {"planner": planner, "general": {"pdms": general_pdms(args.split, planner)}, "goals": {}}
        for goal in goals:
            spec_path = exam_dir / goal / f"ExamSpecification_{planner}.json"
            if not spec_path.exists():
                continue
            with open(spec_path) as f:
                spec = json.load(f)
            bank = load_bank(goal, goals)
            validate_exam_spec(spec, {i.metric_name for i in bank}, set(scenario_families(goal)), goals[goal].facets)
            if "frozen_exam" in spec:
                check_frozen_spec(spec, hashlib.sha256((BANKS_DIR / f"{goal}.yaml").read_bytes()).hexdigest())
            calib.check_bank(bank)
            composer_model = spec["provenance"]["served_models"]
            frozen_ref = {k: spec["frozen_exam"][k] for k in ("exam_id", "version", "sha256", "manifest")} if "frozen_exam" in spec else frozen_ref
            mfam = {i.metric_name: i.measurement_family for i in bank}
            profile["goals"][goal] = score_exam(store, calib, spec, goals[goal].facets, list(scenario_families(goal)), mfam)
            profile["goals"][goal]["exam_spec"] = str(spec_path)
            if spec.get("frozen_exam", {}).get("member_runs"):
                per_run = {}
                for r in spec["frozen_exam"]["member_runs"]:
                    with open(EXAMS_DIR / r / goal / f"ExamSpecification_{planner}.json") as f:
                        rs = json.load(f)
                    per_run[r] = score_exam(store, calib, rs, goals[goal].facets, list(scenario_families(goal)), mfam)["goal_score"]
                profile["goals"][goal]["seed_score_range"] = {"min": min(per_run.values()), "max": max(per_run.values()), "per_run": per_run}
            specs.setdefault(goal, {})[planner] = spec
        profile["diagnostics"] = diagnostics(store, planner)
        jerk = store.values(planner).get("lon_jerk_rms")  # absent when the active config has no comfort goal
        profile["sim_lon_jerk_rms_mean"] = float(np.nanmean(jerk)) if jerk is not None else float("nan")
        profiles.append(profile)

    meta = {
        "split": args.split,
        "is_debug": args.split == "debug",
        "number_of_scenes": len(store.tokens),
        "exam_run": run_id,
        "composer_model": composer_model,
        "frozen_exam": frozen_ref,
        "calibration_id": calib.calibration_id,
        "scene_split": args.scene_split,
        "scored_side": "evaluation" if args.scene_split else "all (in-sample calibration)",
    }
    subscores, logs = {}, None
    for planner in planners:
        subscores[planner], logs = general_per_scene(args.split, planner, store.tokens)
    excluded = set(args.joint_gate_exclude.split(",")) if args.joint_gate_exclude else set()
    robustness = robustness_analysis(
        store, calib, specs, subscores, logs,
        ep_min=args.gate_ep_min, tail_q=args.tail_q, gate_planners=[p for p in planners if p not in excluded], n_boot=args.bootstrap,
    )
    if args.bootstrap > 0:
        meta["exam_separability"] = {}
        for goal, r in robustness.items():
            if goal == "params":
                continue
            for p in profiles:
                ci = r["goal_score"].get(p["planner"])
                if ci and goal in p["goals"]:
                    p["goals"][goal]["precision"] = {"ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "ci_half_width": (ci["ci_high"] - ci["ci_low"]) / 2}
            pw = r["goal_score_pairwise"]
            sep = {k: v >= 0.975 or v <= 0.025 for k, v in pw.items()}
            meta["exam_separability"][goal] = {"separable_pair_rate": sum(sep.values()) / len(sep), "n_pairs": len(sep), "separable": sep,
                                               "rule": "log bootstrap P(a > b) >= 0.975 or <= 0.025"}
    out = results / "reports" / (run_id + (f"__{args.scene_split}" if args.scene_split else ""))
    write_reports(profiles, meta, out, robustness)
    print((out / "report.md").read_text())


if __name__ == "__main__":
    main()
