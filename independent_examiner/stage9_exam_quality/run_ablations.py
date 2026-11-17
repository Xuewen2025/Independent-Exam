"""
independent_examiner/stage9_exam_quality/run_ablations.py

Stage 19: compares, per goal, the common exams produced by

    fixed_metric_exam (expert, primary) | benchmark_aligned_fixed_exam |
    random_selection | llm_no_decontamination | llm_no_coverage | full_composer

on Training Objective Overlap, Metric Redundancy (semantic and empirical,
separately), Facet Coverage, Scenario Coverage and Planner Discrimination
(goal_exam/evaluator/exam_quality.py). All methods are judged with the
reference judgements (lineage, coverage map, semantic redundancy) of the
FULL composer run and with the same frozen calibration and scene set.
The LLM ablation runs are produced beforehand with
independent_examiner/stage6_exam_composition/compose_goal_exam.py --ablation ...; a method whose run is not
given is reported as "not run".

Usage:
    PYTHONPATH=. python independent_examiner/stage9_exam_quality/run_ablations.py --split navtest_full --scene-split navtest_full_logsplit_v2 --calibration-id navtest_full_logsplit_v2_cal_v1 \\
        --full-run <run id> [--no-decontam-run <run id>] [--no-coverage-run <run id>]
Outputs: case1_navsim/results/quantitative/goal_exam[_*]/ablations/<full run id>/{ablations.json, ablations.md}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402

from case1_navsim.planners.registry import available_planners  # noqa: E402

from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage9_exam_quality.exam_quality import discrimination, static_criteria  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402
from independent_examiner.registry import SPLITS, goal_exam_results_dir, load_bank, load_goals, scenario_families, split_tokens  # noqa: E402

EXAMS_DIR = RESULTS_ROOT / "goal_exam" / "exams"
PLANNERS = tuple(available_planners())  # every planner registered in case1_navsim/planners/planners.yaml
METHODS = ("fixed_metric_exam", "benchmark_aligned_fixed_exam", "random_selection", "llm_no_decontamination", "llm_no_coverage", "full_composer")


def common_exam_of_run(run_id: str, goal: str):
    path = EXAMS_DIR / run_id / goal / "composition_record.json"
    with open(path) as f:
        rec = json.load(f)
    return [{k: s[k] for k in ("metric", "facet", "scenarios")} for s in rec["common_exam"]["selection"]], rec


def bank_exam(names, bank):
    return [{"metric": m, "facet": bank[m].facet, "scenarios": list(bank[m].applicable_scenarios)} for m in names]


def summarize(rows):
    """Mean (and std over random draws) of the numeric criteria."""
    keys = ("training_overlap_mean", "semantic_redundancy_mean", "empirical_redundancy_mean", "facet_coverage", "scenario_coverage", "spread", "separable_pair_rate")
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))} if vals else None
    out["direct_overlap_count"] = {"mean": float(np.mean([len(r["direct_overlap_metrics"]) for r in rows]))}
    out["hard_conflict_pairs"] = {"mean": float(np.mean([len(r["semantic_hard_conflict_pairs"]) for r in rows]))}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--calibration-id", required=True)
    parser.add_argument("--scene-split", default=None, help="frozen log split id; only its EVALUATION side is used")
    parser.add_argument("--full-run", required=True)
    parser.add_argument("--no-decontam-run", default=None)
    parser.add_argument("--no-coverage-run", default=None)
    parser.add_argument("--goals", default="safety,comfort")
    args = parser.parse_args()

    with open(Path(__file__).resolve().parent / "ablations.yaml") as f:
        acfg = yaml.safe_load(f)
    calib = FrozenCalibration.load(args.calibration_id)
    if calib.data["scene_set"].get("scene_split_id") != args.scene_split:
        sys.exit(f"calibration {calib.calibration_id} was built with scene split {calib.data['scene_set'].get('scene_split_id')!r}")
    results = goal_exam_results_dir(args.split)
    store = EvidenceStore(results, tokens=split_tokens(args.scene_split, "evaluation", EvidenceStore(results).all_tokens)) if args.scene_split else EvidenceStore(results)
    with open(EXAMS_DIR / args.full_run / "composer_config.json") as f:
        tau = float(json.load(f)["config"]["thresholds"]["facet_coverage"])
    goals = load_goals()
    # ranked planners = those the full composer run composed exams for
    ranked = [p for p in PLANNERS if any((EXAMS_DIR / args.full_run / g / f"ExamSpecification_{p}.json").exists() for g in goals)]
    runs = {"llm_no_decontamination": args.no_decontam_run, "llm_no_coverage": args.no_coverage_run, "full_composer": args.full_run}

    out = {"split": args.split, "calibration_id": calib.calibration_id, "scene_split": args.scene_split, "number_of_scenes": len(store.tokens), "planners": ranked, "runs": runs, "config": acfg, "goals": {}}
    for goal in args.goals.split(","):
        bank = {i.metric_name: i for i in load_bank(goal, goals) if i.implemented}
        calib.check_bank(bank.values())
        facets, fams = goals[goal].facets, list(scenario_families(goal))
        full_exam, full_rec = common_exam_of_run(args.full_run, goal)
        if not full_rec.get("lineage") or not full_rec.get("redundancy"):
            sys.exit(f"--full-run {args.full_run} must be a full (non-ablation) phase-2 composer run")
        judge = {
            "lineage": {p: full_rec["lineage"][p] for p in full_rec["lineage"]},
            "coverage": full_rec["coverage"],
            "semantic": full_rec["redundancy"]["semantic"],
            "empirical": full_rec["redundancy"]["empirical"],
        }
        missing = set(bank) - set(judge["coverage"])
        if missing:
            sys.exit(f"reference run lacks judgements for {sorted(missing)}")

        def evaluate(exam, seed_offset=0):
            row = static_criteria(exam, facets, fams, judge, tau)
            row.update(
                discrimination(
                    store, calib, goal, exam, ranked, int(acfg["bootstrap_samples"]), int(acfg["bootstrap_seed"]) + seed_offset, float(acfg["confidence_level"])
                )
            )
            return row

        gout = {}
        for m in ("fixed_metric_exam", "benchmark_aligned_fixed_exam"):
            gout[m] = {"exams": [evaluate(bank_exam(acfg[m][goal], bank))]}
        k = len(goals[goal].active_facets)
        rows = []
        for r in range(int(acfg["random_seeds"])):
            names = list(np.random.default_rng(r).choice(sorted(bank), size=k, replace=False))
            rows.append(evaluate(bank_exam(names, bank), r))
        gout["random_selection"] = {"exams": rows}
        for method in ("llm_no_decontamination", "llm_no_coverage", "full_composer"):
            if runs[method] is None:
                gout[method] = {"status": "not run"}
                continue
            exam, _ = common_exam_of_run(runs[method], goal)
            gout[method] = {"run": runs[method], "exams": [evaluate(exam)]}
        for m, v in gout.items():
            if "exams" in v:
                v["summary"] = summarize(v["exams"])
        out["goals"][goal] = gout
        print(f"[ablation] {goal} done")

    out_dir = results / "ablations" / args.full_run
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "ablations.json", "w") as f:
        json.dump(out, f, indent=2)
    md = render(out)
    (out_dir / "ablations.md").write_text(md)
    print(md)


def _cell(s, key, nd=2, pct=False):
    v = s.get(key)
    if v is None:
        return "n/a"
    m = v["mean"] * (100 if pct else 1)
    sd = v.get("std", 0.0) * (100 if pct else 1)
    return f"{m:.{nd}f}" + (f" ± {sd:.{nd}f}" if sd > 0 else "")


def render(out) -> str:
    lines = [
        f"# Stage 19 ablations ({out['split']}, {out['number_of_scenes']} scenes, calibration `{out['calibration_id']}`)",
        "",
        "Judged with the full composer run's lineage / coverage / semantic-redundancy judgements. "
        "Random = mean ± std over draws. Lower is better for overlap and redundancy; higher for coverage and discrimination.",
        "",
    ]
    for goal, g in out["goals"].items():
        lines += [
            f"## {goal}",
            "",
            "| method | training overlap | direct-overlap metrics | R_semantic | hard-conflict pairs | R_empirical | facet coverage | scenario coverage | score spread | separable pairs |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for m in METHODS:
            v = g[m]
            if "summary" not in v:
                lines.append(f"| {m} | {v['status']} |" + " |" * 9)
                continue
            s = v["summary"]
            lines.append(
                f"| {m} | {_cell(s, 'training_overlap_mean')} | {s['direct_overlap_count']['mean']:.2f} | {_cell(s, 'semantic_redundancy_mean')} | "
                f"{s['hard_conflict_pairs']['mean']:.2f} | {_cell(s, 'empirical_redundancy_mean')} | {_cell(s, 'facet_coverage')} | "
                f"{_cell(s, 'scenario_coverage')} | {_cell(s, 'spread', 1)} | {_cell(s, 'separable_pair_rate')} |"
            )
        lines.append("")
        for m in ("fixed_metric_exam", "benchmark_aligned_fixed_exam", "llm_no_decontamination", "llm_no_coverage", "full_composer"):
            if "exams" in g[m]:
                e = g[m]["exams"][0]
                lines.append(f"- {m}: {e['metrics']} -> scores " + ", ".join(f"{p} {s:.1f}" for p, s in e["goal_scores"].items()))
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
