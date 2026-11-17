"""
independent_examiner/stage6_exam_composition/compose_goal_exam.py

LLM Semantic Evidence Composer (Stages 3-9, 14). Composes, per goal, the
common exam (identical for all planners) and each planner's independent
extension, and writes validated ExamSpecification JSON files. Needs the
API key in the environment variable named in independent_examiner/stage6_exam_composition/composer.yaml
(default OPENROUTER_API_KEY). Pure stdlib + PyYAML: runs in either env.

Usage:
    export OPENROUTER_API_KEY=...
    PYTHONPATH=. python independent_examiner/stage6_exam_composition/compose_goal_exam.py --goals safety,comfort
    PYTHONPATH=. python independent_examiner/stage6_exam_composition/compose_goal_exam.py --goals safety --model <openrouter model id>
    # Stage 4 empirical redundancy (soft constraint), from independent_examiner/stage4_evidence/compute_empirical_redundancy.py:
    PYTHONPATH=. python independent_examiner/stage6_exam_composition/compose_goal_exam.py --empirical-redundancy case1_navsim/results/quantitative/goal_exam/redundancy/empirical__all.json
    # Stage 14 selection stability: N repeated compositions (seeds s..s+N-1), one run dir each, one group id
    PYTHONPATH=. python independent_examiner/stage6_exam_composition/compose_goal_exam.py --repeats 5 --seed 0
    # Stage 19 ablations
    PYTHONPATH=. python independent_examiner/stage6_exam_composition/compose_goal_exam.py --ablation skip_decontamination

Outputs: case1_navsim/results/quantitative/goal_exam/exams/<run_id>/<goal>/
    ExamSpecification_<planner>.json, composition_record.json, llm_calls/*.json
and case1_navsim/results/quantitative/goal_exam/exams/LATEST (the newest successful FULL-composer run id; ablation
runs never update it). Repeated runs are listed in case1_navsim/results/quantitative/goal_exam/exams/groups/<group>.json.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402

from independent_examiner.stage6_exam_composition.exam_composer import compose_goal  # noqa: E402
from independent_examiner.registry import available_planner_cards, load_composer_config  # noqa: E402

EXAMS_DIR = RESULTS_ROOT / "goal_exam" / "exams"
ABLATIONS = ("skip_decontamination", "skip_coverage_constraints")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--goals", default="safety,comfort")
    parser.add_argument("--planners", default="all")
    parser.add_argument("--model", default=None, help="override composer.yaml llm.model")
    parser.add_argument("--empirical-redundancy", default=None, help="JSON from independent_examiner/stage4_evidence/compute_empirical_redundancy.py")
    parser.add_argument("--seed", type=int, default=None, help="override composer.yaml llm.seed")
    parser.add_argument("--repeats", type=int, default=1, help="Stage 14: repeated compositions with seeds seed..seed+N-1")
    parser.add_argument("--ablation", default="", help=f"comma list of {ABLATIONS}")
    parser.add_argument("--budget-usd", type=float, default=None, help="hard spending cap over the shared --budget-ledger")
    parser.add_argument("--budget-ledger", default=None, help="JSONL cost ledger shared by all runs of one experiment")
    parser.add_argument("--group-exam", action="store_true", help="compose the exam for exactly --planners (x planners); facets with no clean metric are dropped")
    parser.add_argument("--min-exam-metrics", type=int, default=3, help="group exam: the group needs at least this many exam metrics (y)")
    parser.add_argument("--tag", default="", help="extra run-id tag (e.g. the group name)")
    args = parser.parse_args()

    cfg = copy.deepcopy(load_composer_config())
    if args.model:
        cfg["llm"]["model"] = args.model
    if args.seed is not None:
        cfg["llm"]["seed"] = args.seed
    if (args.budget_usd is None) != (args.budget_ledger is None):
        sys.exit("--budget-usd and --budget-ledger go together")
    if args.budget_usd is not None:
        cfg["llm"]["budget"] = {"usd": args.budget_usd, "ledger": str(Path(args.budget_ledger).resolve())}
    if args.empirical_redundancy:
        cfg["empirical_redundancy_path"] = str(Path(args.empirical_redundancy).resolve())
    flags = [a for a in args.ablation.split(",") if a]
    unknown = set(flags) - set(ABLATIONS)
    if unknown:
        sys.exit(f"unknown ablation(s) {sorted(unknown)}; choose from {ABLATIONS}")
    cfg["ablation"] = {a: (a in flags) for a in ABLATIONS}
    if args.group_exam:
        if args.planners == "all":
            sys.exit("--group-exam needs an explicit --planners list")
        cfg["group_exam"] = {"min_exam_metrics": args.min_exam_metrics}
    planners = available_planner_cards() if args.planners == "all" else args.planners.split(",")
    slug = re.sub(r"[^A-Za-z0-9]+", "-", cfg["llm"]["model"]).strip("-")
    base_seed = cfg["llm"].get("seed") or 0
    stamp = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    run_ids = []
    for r in range(args.repeats):
        run_cfg = copy.deepcopy(cfg)
        if args.repeats > 1:
            run_cfg["llm"]["seed"] = base_seed + r
        tag = (f"__{args.tag}" if args.tag else "") + "".join(f"__abl-{a}" for a in flags) + (f"__seed{run_cfg['llm']['seed']}" if args.repeats > 1 else "")
        run_id = f"{stamp}_{slug}{tag}"
        out = EXAMS_DIR / run_id
        out.mkdir(parents=True)
        with open(out / "composer_config.json", "w") as f:
            json.dump({"config": run_cfg, "planners": planners, "goals": args.goals.split(","), "command": " ".join(sys.argv)}, f, indent=2)
        for goal in args.goals.split(","):
            specs = compose_goal(goal, planners, run_cfg, out)
            common = [(s["metric"], s["facet"]) for s in next(iter(specs.values()))["common_exam"]]
            print(f"[compose] {run_id} {goal}: common exam = {common}")
            for p, spec in specs.items():
                print(f"[compose] {goal}/{p}: excluded={[e['metric'] for e in spec['excluded_metrics']]} "
                      f"extension={[s['metric'] for s in spec['independent_extension']]}")
        if not flags and not args.group_exam:
            (EXAMS_DIR / "LATEST").write_text(run_id + "\n")
        print(f"[compose] wrote {out}")
        run_ids.append(run_id)
    if args.repeats > 1:
        groups = EXAMS_DIR / "groups"
        groups.mkdir(exist_ok=True)
        group_id = f"{stamp}_{slug}" + (f"__{args.tag}" if args.tag else "") + "".join(f"__abl-{a}" for a in flags) + f"__x{args.repeats}"
        with open(groups / f"{group_id}.json", "w") as f:
            json.dump({"group_id": group_id, "runs": run_ids, "seeds": [base_seed + r for r in range(args.repeats)], "command": " ".join(sys.argv)}, f, indent=2)
        print(f"[compose] stability group {group_id}: {run_ids}")


if __name__ == "__main__":
    main()
