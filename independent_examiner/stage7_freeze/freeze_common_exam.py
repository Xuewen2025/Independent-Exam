"""
independent_examiner/stage7_freeze/freeze_common_exam.py

Frozen, versioned common exam (gaps 4 + 5; goal_exam/composer/frozen_exam.py).

  freeze       per-facet majority vote over the N runs of a stability group
               (independent_examiner/stage6_exam_composition/compose_goal_exam.py --repeats N), checked against the
               composer's hard rules on consensus judgements, written as
                 case1_navsim/results/quantitative/goal_exam/frozen_exams/<exam id>/<version>.json   (manifest, sha256-hashed)
                 case1_navsim/results/quantitative/goal_exam/exams/frozen__<exam id>__<version>/<goal>/
                     ExamSpecification_<planner>.json (spec v3), composition_record.json (consensus)
               so that independent_examiner/stage8_scoring/run_goal_exam.py / run_ablations.py take it as an exam run.
               A version is immutable: re-running with identical content is a no-op,
               different content under the same version is refused.
  add-planner  score a planner added after freezing on the SAME exam: N lineage
               analyses (LLM, seeds s..s+N-1) -> consensus -> contaminated common
               metrics become "not comparable" for that planner with a same-facet
               substitute. Only that planner's spec is written; the others are untouched.
               Its independent extension is left empty (not composed for late planners).

Usage:
    PYTHONPATH=. python independent_examiner/stage7_freeze/freeze_common_exam.py freeze --group <group id> --exam-id navtest_full_common --version v1
    PYTHONPATH=. python independent_examiner/stage7_freeze/freeze_common_exam.py add-planner --exam-id navtest_full_common --version v1 --planner <p> \\
        --model openai/gpt-6-luna --repeats 5 [--budget-usd 5 --budget-ledger <jsonl>]
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402

from independent_examiner.stage6_exam_composition.exam_composer import empirical_audit, examinable_goal  # noqa: E402
from independent_examiner.stage7_freeze.frozen_exam import (  # noqa: E402
    FrozenExamError,
    canonical_sha256,
    consensus_judgements,
    consensus_lineage,
    load_manifest,
    majority_vote_common,
    majority_vote_extension,
    manifest_core,
    substitute_common,
    survivors,
)
from independent_examiner.stage6_exam_composition.redundancy_analyzer import subset  # noqa: E402
from independent_examiner.stage6_exam_composition.schema import FROZEN_EXAM_SPEC_VERSION, validate_exam_spec  # noqa: E402
from independent_examiner.registry import BANKS_DIR, PLANNER_CARDS_DIR, load_bank, load_composer_config, load_goals, scenario_families  # noqa: E402

EXAMS_DIR = RESULTS_ROOT / "goal_exam" / "exams"
FROZEN_DIR = RESULTS_ROOT / "goal_exam" / "frozen_exams"


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exam_dir_of(exam_id: str, version: str) -> Path:
    return EXAMS_DIR / f"frozen__{exam_id}__{version}"


def manifest_path(exam_id: str, version: str) -> Path:
    return FROZEN_DIR / exam_id / f"{version}.json"


def build_spec(goal, planner, common, ext, cons, candidates, bank_names, families, frozen_ref, provenance):
    tau = float(provenance["thresholds"]["facet_coverage"])
    selected = [s["metric"] for s in common] + [s["metric"] for s in ext]
    lin = cons["lineage"][planner]
    spec = {
        "exam_spec_version": FROZEN_EXAM_SPEC_VERSION,
        "goal": goal.name,
        "planner": planner,
        "excluded_metrics": [
            {"metric": m, "reason": ";".join(a["exclusion_rules_triggered"]), "training_overlap_score": a["training_overlap_score"], "overlap_type": a["overlap_type"]}
            for m, a in lin.items()
            if a["final_decision"] == "exclude"
        ],
        "common_exam": common,
        "independent_extension": ext,
        "coverage": {f: ("deferred" if f in goal.deferred_facets else any(cons["coverage"][s["metric"]][f] >= tau for s in common)) for f in goal.facets},
        "coverage_map": {m: cons["coverage"][m] for m in selected},
        "redundancy": subset(cons["semantic"], cons["empirical"], selected),
        "provenance": provenance,
        "frozen_exam": frozen_ref,
    }
    validate_exam_spec(spec, bank_names, families, goal.facets)
    return spec


def freeze(args) -> None:
    with open(EXAMS_DIR / "groups" / f"{args.group}.json") as f:
        group = json.load(f)
    runs = group["runs"]
    if len(runs) < 3 or len(runs) % 2 == 0:
        sys.exit(f"majority vote needs an odd number >= 3 of runs, group has {len(runs)}")
    with open(EXAMS_DIR / runs[0] / "composer_config.json") as f:
        ccfg = json.load(f)
    goals = load_goals()
    # IE v2: a goal may be voted from another group (e.g. safety from the v1 group: same bank bytes, same cards),
    # so that a goal the new version does not change keeps exactly its earlier selection.
    goal_runs = {g: runs for g in ccfg["goals"]}
    for item in args.goal_group or []:
        gname, gid = item.split("=", 1)
        with open(EXAMS_DIR / "groups" / f"{gid}.json") as f:
            goal_runs[gname] = json.load(f)["runs"]
    core_goals, out_goals = {}, {}
    for gname in [g for g in goals if g in goal_runs]:
        runs = goal_runs[gname]
        goal = goals[gname]
        bank = load_bank(gname, goals)
        bank_sha = _sha256(BANKS_DIR / f"{gname}.yaml")
        records, specs0 = [], {}
        for r in runs:
            with open(EXAMS_DIR / r / gname / "composition_record.json") as f:
                rec = json.load(f)
            if not rec.get("lineage") or any(rec["ablation"].values()):
                sys.exit(f"{r}: only full (non-ablation) composer runs can be voted")
            records.append(rec)
            for p in ccfg["planners"]:
                with open(EXAMS_DIR / r / gname / f"ExamSpecification_{p}.json") as f:
                    pv = json.load(f)["provenance"]
                stale = [q for q, h in pv["card_sha256"].items() if h != _sha256(PLANNER_CARDS_DIR / f"{q}.yaml")]
                if pv["bank_sha256"] != bank_sha or stale:
                    sys.exit(f"{r}/{gname}/{p}: bank or cards {stale} changed since composition; re-compose before freezing")
                specs0.setdefault(p, pv)
        cfg = ccfg["config"]
        tau = float(cfg["thresholds"]["facet_coverage"])
        candidates = [it for it in bank if it.metric_name in records[0]["coverage"]]
        cons = consensus_judgements(records)
        # group exam (2026-11-02): exam for exactly the composed planners, facets without a clean metric dropped
        common_planners = ccfg["planners"] if cfg.get("group_exam") else cfg["common_exam_planners"]
        exam_goal, dropped = goal, []
        if cfg.get("group_exam"):
            exam_goal, dropped = examinable_goal(goal, survivors(candidates, cons["lineage"], common_planners), cons["coverage"], tau,
                                                 int(cfg["group_exam"]["min_exam_metrics"]))
        vote = majority_vote_common(records, exam_goal, candidates, cons, tau, common_planners)
        common = vote["common_exam"]
        audit = empirical_audit(common, exam_goal, survivors(candidates, cons["lineage"], common_planners), cons["coverage"], tau, cons["semantic"], cons["empirical"])
        core_goals[gname] = {
            "common_exam": common,
            "facet_vote_frequency": vote["facet_vote_frequency"],
            "bank_sha256": bank_sha,
            "candidates": sorted(it.metric_name for it in candidates),
            "consensus": {k: cons[k] for k in ("coverage", "semantic", "empirical", "scenario_assignment")},
            "consensus_lineage": cons["lineage"],
            "tau_f": tau,
        }
        if cfg.get("group_exam"):
            core_goals[gname]["group_exam"] = {"planners": list(common_planners), "min_exam_metrics": int(cfg["group_exam"]["min_exam_metrics"]),
                                               "dropped_facets": dropped}
        if runs is not group["runs"]:
            core_goals[gname]["voted_from_group"] = next(i.split("=", 1)[1] for i in args.goal_group if i.startswith(gname + "="))
        out_goals[gname] = (goal, bank, candidates, cons, vote, audit, specs0, records, runs)
        print(f"[freeze] {gname}: " + ", ".join(f"{s['facet']}={s['metric']} ({vote['facet_vote_frequency'][s['facet']]:.2f})" for s in common)
              + (f"  FALLBACK: {vote['fallback']['reason']}" if vote["fallback"] else ""))

    runs = group["runs"]
    core = manifest_core(args.exam_id, args.version, core_goals)
    sha = canonical_sha256(core)
    mpath = manifest_path(args.exam_id, args.version)
    if mpath.exists():
        old = load_manifest(mpath)
        if old["sha256"] != sha:
            sys.exit(f"{mpath} exists with different content (sha {old['sha256']}); frozen versions are immutable -- use a new --version")
        print(f"[freeze] {mpath} already frozen with identical content (sha {sha}); rewriting specs only")
    else:
        mpath.parent.mkdir(parents=True, exist_ok=True)
        with open(mpath, "w") as f:
            json.dump({"sha256": sha, "core": core, "group": args.group, "member_runs": runs, "frozen_utc": datetime.datetime.utcnow().isoformat() + "Z",
                       "command": " ".join(sys.argv)}, f, indent=2)
        print(f"[freeze] wrote {mpath} (sha256 {sha})")

    edir = exam_dir_of(args.exam_id, args.version)
    edir.mkdir(parents=True, exist_ok=True)
    with open(edir / "composer_config.json", "w") as f:
        json.dump({**ccfg, "goals": list(out_goals), "frozen_exam": {"exam_id": args.exam_id, "version": args.version, "manifest": str(mpath), "sha256": sha, "group": args.group}}, f, indent=2)
    for gname, (goal, bank, candidates, cons, vote, audit, specs0, records, runs) in out_goals.items():
        cfg = ccfg["config"]
        tau = float(cfg["thresholds"]["facet_coverage"])
        common = vote["common_exam"]
        common_names = [s["metric"] for s in common]
        gdir = edir / gname
        gdir.mkdir(exist_ok=True)
        record = {
            "goal": gname,
            "ablation": {"skip_decontamination": False, "skip_coverage_constraints": False},
            "frozen_from_group": args.group,
            "member_runs": runs,
            "lineage": cons["lineage"],
            "redundancy": {"semantic": cons["semantic"], "empirical": cons["empirical"]},
            "coverage": cons["coverage"],
            "scenario_assignment": cons["scenario_assignment"],
            "common_exam": {"selection": common, "rationale": "per-facet majority vote over the group's runs", "empirical_audit": audit, "vote": vote},
            "independent_extension": {},
        }
        for p in ccfg["planners"]:
            ext = [] if cfg.get("group_exam") else majority_vote_extension(records, p, candidates, cons, common_names, tau, int(cfg["independent_extension_max_metrics"]))
            record["independent_extension"][p] = {"selection": ext, "rationale": "majority vote over the group's runs"}
            prov = copy.deepcopy(specs0[p])
            prov.update(seed=[json.load(open(EXAMS_DIR / r / "composer_config.json"))["config"]["llm"]["seed"] for r in runs], empirical_audit=audit,
                        llm_call_log_dir=[str(EXAMS_DIR / r / gname / "llm_calls") for r in runs], composed_utc=datetime.datetime.utcnow().isoformat() + "Z")
            prov["served_models"] = sorted({m for r in runs for m in json.load(open(EXAMS_DIR / r / gname / f"ExamSpecification_{p}.json"))["provenance"]["served_models"]})
            ref = {"exam_id": args.exam_id, "version": args.version, "manifest": str(mpath), "sha256": sha, "facet_vote_frequency": vote["facet_vote_frequency"],
                   "not_comparable_facets": [], "group": args.group, "member_runs": runs}
            spec = build_spec(goal, p, common, ext, cons, candidates, {i.metric_name for i in bank}, set(scenario_families(gname)), ref, prov)
            with open(gdir / f"ExamSpecification_{p}.json", "w") as f:
                json.dump(spec, f, indent=2)
        with open(gdir / "composition_record.json", "w") as f:
            json.dump(record, f, indent=2)
    print(f"[freeze] wrote {edir}")


def add_planner(args) -> None:
    from independent_examiner.stage6_exam_composition.lineage_analyzer import analyze_lineage
    from independent_examiner.stage6_exam_composition.llm_client import LLMClient
    from independent_examiner.registry import load_training_card

    mpath = manifest_path(args.exam_id, args.version)
    man = load_manifest(mpath)
    edir = exam_dir_of(args.exam_id, args.version)
    with open(edir / "composer_config.json") as f:
        ccfg = json.load(f)
    if args.planner in ccfg["planners"]:
        sys.exit(f"{args.planner} was part of the voted composition; nothing to add")
    cfg = copy.deepcopy(ccfg["config"])
    cfg["llm"]["model"] = args.model or cfg["llm"]["model"]
    if args.budget_usd is not None:
        cfg["llm"]["budget"] = {"usd": args.budget_usd, "ledger": str(Path(args.budget_ledger).resolve())}
    goals = load_goals()
    card = load_training_card(args.planner)
    for gname, g in man["core"]["goals"].items():
        goal = goals[gname]
        bank_items = load_bank(gname, goals)
        if _sha256(BANKS_DIR / f"{gname}.yaml") != g["bank_sha256"]:
            sys.exit(f"{gname}: evidence bank changed since the exam was frozen")
        candidates = [it for it in bank_items if it.metric_name in g["candidates"]]
        gdir = edir / gname / "late_planners" / args.planner
        runs = []
        for r in range(args.repeats):
            run_cfg = copy.deepcopy(cfg["llm"])
            run_cfg["seed"] = args.seed + r
            client = LLMClient(run_cfg, gdir / f"seed{run_cfg['seed']}" / "llm_calls")
            runs.append(analyze_lineage(client, goal, card, candidates, float(cfg["thresholds"]["exclude_overlap_score"])))
        lineage = consensus_lineage(runs)
        sub = substitute_common(g, lineage, {it.metric_name: it for it in candidates}, float(g["tau_f"]))
        cons = dict(g["consensus"], lineage={args.planner: lineage})
        prov = {"requested_model": cfg["llm"]["model"], "temperature": cfg["llm"]["temperature"], "seed": [args.seed + r for r in range(args.repeats)],
                "thresholds": cfg["thresholds"], "late_planner": True, "substitutes": sub["substitutes"], "lineage_log_dir": str(gdir),
                "card_sha256": {args.planner: _sha256(PLANNER_CARDS_DIR / f"{args.planner}.yaml")}, "bank_sha256": g["bank_sha256"],
                "composed_utc": datetime.datetime.utcnow().isoformat() + "Z",
                "served_models": sorted({json.load(open(x))["response"].get("model", "unknown") for x in gdir.rglob("llm_calls/*.json")})}
        ref = {"exam_id": args.exam_id, "version": args.version, "manifest": str(mpath), "sha256": man["sha256"],
               "facet_vote_frequency": g["facet_vote_frequency"], "not_comparable_facets": sub["not_comparable_facets"]}
        spec = build_spec(goal, args.planner, sub["common_exam"], [], cons, candidates, {i.metric_name for i in bank_items}, set(scenario_families(gname)), ref, prov)
        with open(edir / gname / f"ExamSpecification_{args.planner}.json", "w") as f:
            json.dump(spec, f, indent=2)
        with open(gdir / "lineage_consensus.json", "w") as f:
            json.dump({"runs": runs, "consensus": lineage, **sub}, f, indent=2)
        print(f"[add-planner] {gname}/{args.planner}: not comparable {sub['not_comparable_facets'] or '-'}; substitutes {sub['substitutes'] or '-'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--group", required=True)
    f.add_argument("--exam-id", required=True)
    f.add_argument("--version", required=True)
    f.add_argument("--goal-group", action="append", help="goal=<group id>: vote this goal from another group (IE v2: safety from v1)")
    a = sub.add_parser("add-planner")
    a.add_argument("--exam-id", required=True)
    a.add_argument("--version", required=True)
    a.add_argument("--planner", required=True)
    a.add_argument("--model", default=None)
    a.add_argument("--repeats", type=int, default=5)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--budget-usd", type=float, default=None)
    a.add_argument("--budget-ledger", default=None)
    args = parser.parse_args()
    try:
        freeze(args) if args.cmd == "freeze" else add_planner(args)
    except FrozenExamError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
