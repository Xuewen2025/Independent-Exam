"""
independent_examiner/stage6_exam_composition/exam_composer.py

Stages 3 -> 9 for one goal:

    lineage (per planner)  -> deterministic exclusion
    redundancy             -> semantic (LLM, every candidate pair) + empirical
                              (|Spearman| on the reference population, precomputed)
    coverage map C(f, m)   -> planner-independent (sees the redundancy matrix)
    scenario assignment    -> planner-independent
    common exam            -> composed against the UNION of all
                              `common_exam_planners` cards (identical for all)
    independent extension  -> per planner, after its own card
    ExamSpecification      -> assembled in code, schema-validated, saved

The LLM proposes every selection; code only VERIFIES the hard rules
(one metric per active facet, coverage >= tau_f, no semantic hard-conflict
pair, distinct measurement families whenever feasible under those rules, no
excluded metric, scenarios within the assigned families). Any violation
rejects the output -- nothing is repaired or substituted.

Empirical redundancy is a SOFT constraint: code only AUDITS whether the
chosen exam is empirically the least redundant among the feasible exams of
the same priority level (training decontamination > facet coverage > method
diversity > empirical non-redundancy) and records the result.

Ablations (Stage 19) switch parts off via cfg["ablation"]:
    skip_decontamination       no Stage 3; every candidate survives
    skip_coverage_constraints  common exam = any K metrics (K = #active facets),
                               no per-facet / tau_f / family rule
"""

from __future__ import annotations

import dataclasses

import datetime
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from independent_examiner.stage6_exam_composition.coverage_analyzer import analyze_coverage
from independent_examiner.stage6_exam_composition.lineage_analyzer import analyze_lineage
from independent_examiner.stage6_exam_composition.llm_client import LLMClient, parse_json_object
from independent_examiner.stage6_exam_composition.prompt_builder import (
    compose_common_free_messages,
    compose_common_messages,
    compose_extension_messages,
    redundancy_payload,
)
from independent_examiner.stage6_exam_composition.redundancy_analyzer import analyze_semantic_redundancy, load_empirical_redundancy, subset
from independent_examiner.stage6_exam_composition.scenario_assigner import assign_scenarios
from independent_examiner.stage6_exam_composition.schema import (
    EXAM_SPEC_VERSION,
    HARD_REDUNDANCY_RELATIONS,
    SchemaError,
    pair_key,
    validate_exam_spec,
    validate_selection,
)
from independent_examiner.registry import (
    BANKS_DIR,
    PLANNER_CARDS_DIR,
    EvidenceItem,
    load_bank,
    load_goals,
    load_training_card,
    scenario_families,
)


class CompositionError(RuntimeError):
    """The evidence bank cannot satisfy the composition rules (not an LLM error)."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _eligible(items: Sequence[EvidenceItem], facet: str, coverage, tau: float) -> List[EvidenceItem]:
    return [it for it in items if it.facet == facet and coverage[it.metric_name][facet] >= tau]


def hard_conflicts(names: Sequence[str], semantic) -> List[tuple]:
    return [
        (a, b, semantic[pair_key(a, b)]["relation"])
        for a, b in itertools.combinations(sorted(names), 2)
        if semantic[pair_key(a, b)]["relation"] in HARD_REDUNDANCY_RELATIONS
    ]


def empirical_penalty(names: Sequence[str], coverage, empirical, tau: float) -> Optional[float]:
    """max |rho| over selected pairs that cover a common facet (C >= tau for the same facet); 0 if none."""
    if not empirical["source"]:
        return None
    worst = 0.0
    for a, b in itertools.combinations(sorted(names), 2):
        shared = [f for f in coverage[a] if coverage[a][f] >= tau and coverage[b].get(f, 0.0) >= tau]
        r = empirical["pairs"].get(pair_key(a, b))
        if shared and r is not None:
            worst = max(worst, r)
    return worst


def feasible_common_exams(goal, survivors, coverage, tau, semantic) -> List[tuple]:
    """All one-per-facet combinations satisfying coverage + the semantic hard rule."""
    eligible = [_eligible(survivors, f, coverage, tau) for f in goal.active_facets]
    return [combo for combo in itertools.product(*eligible) if not hard_conflicts([c.metric_name for c in combo], semantic)]


def examinable_goal(goal, survivors, coverage, tau, min_metrics: int):
    """Group exams (user decision 2026-11-02): only the facets that still have a coverage-eligible metric after the
    group's decontamination are examined (one metric each); the group is examinable only if that gives at least
    `min_metrics` metrics. Returns (goal restricted to those facets, dropped facets)."""
    keep = [f for f in goal.active_facets if _eligible(survivors, f, coverage, tau)]
    dropped = [f for f in goal.active_facets if f not in keep]
    if len(keep) < min_metrics:
        raise CompositionError(f"{goal.name}: group examinable on {len(keep)} metric(s) {keep} < min_exam_metrics={min_metrics} (dropped {dropped})")
    return dataclasses.replace(goal, facets=[f for f in goal.facets if f in keep or f in goal.deferred_facets]), dropped


def check_common_rules(selection, goal, survivors, coverage, tau, semantic) -> None:
    by_name = {it.metric_name: it for it in survivors}
    facets = [s["facet"] for s in selection]
    if sorted(facets) != sorted(goal.active_facets):
        raise SchemaError(f"common_exam must hold exactly one metric per facet {goal.active_facets}, got {facets}")
    for s in selection:
        item = by_name[s["metric"]]
        if s["facet"] != item.facet:
            raise SchemaError(f"common_exam: {s['metric']} listed under {s['facet']!r} but its bank facet is {item.facet!r}")
        if coverage[s["metric"]][s["facet"]] < tau:
            raise SchemaError(f"common_exam: {s['metric']} covers {s['facet']} at {coverage[s['metric']][s['facet']]} < tau_f={tau}")
    conflicts = hard_conflicts([s["metric"] for s in selection], semantic)
    if conflicts:
        raise SchemaError(f"common_exam holds semantically (near-)identical metrics: {conflicts}")
    feasible = feasible_common_exams(goal, survivors, coverage, tau, semantic)
    distinct_possible = any(len({it.measurement_family for it in combo}) == len(combo) for combo in feasible)
    chosen_families = [by_name[s["metric"]].measurement_family for s in selection]
    if distinct_possible and len(set(chosen_families)) != len(chosen_families):
        raise SchemaError(f"common_exam repeats a measurement family {chosen_families} although a distinct-family exam is feasible")


def check_common_free_rules(selection, survivors, k, semantic) -> None:
    """Ablation `skip_coverage_constraints`: any k distinct metrics under their bank facet; semantic hard rule kept."""
    by_name = {it.metric_name: it for it in survivors}
    if len(selection) != k:
        raise SchemaError(f"common_exam must hold exactly {k} metrics, got {len(selection)}")
    for s in selection:
        if s["facet"] != by_name[s["metric"]].facet:
            raise SchemaError(f"common_exam: {s['metric']} facet {s['facet']!r} != bank facet {by_name[s['metric']].facet!r}")
    conflicts = hard_conflicts([s["metric"] for s in selection], semantic)
    if conflicts:
        raise SchemaError(f"common_exam holds semantically (near-)identical metrics: {conflicts}")


def empirical_audit(selection, goal, survivors, coverage, tau, semantic, empirical) -> Dict[str, Any]:
    """Soft constraint: is the choice the empirically least redundant at its priority level?"""
    names = [s["metric"] for s in selection]
    chosen = empirical_penalty(names, coverage, empirical, tau)
    if chosen is None:
        return {"status": "no_empirical_redundancy_supplied"}
    by_name = {it.metric_name: it for it in survivors}
    distinct = len({by_name[n].measurement_family for n in names}) == len(names)
    feasible = feasible_common_exams(goal, survivors, coverage, tau, semantic)
    same_level = [c for c in feasible if (len({it.measurement_family for it in c}) == len(c)) == distinct]
    penalties = {tuple(sorted(it.metric_name for it in c)): empirical_penalty([it.metric_name for it in c], coverage, empirical, tau) for c in same_level}
    best = min(penalties.values(), default=chosen)
    return {
        "status": "audited",
        "definition": "max |Spearman rho| over selected pairs covering a common facet (C >= tau_f); 0 if no such pair",
        "chosen_penalty": chosen,
        "best_feasible_penalty_same_priority_level": best,
        "chosen_is_empirically_optimal": chosen <= best + 1e-12,
        "empirically_optimal_exams": sorted(list(k) for k, v in penalties.items() if v <= best + 1e-12),
        "feasible_exams_at_level": len(same_level),
    }


def compose_goal(goal_name: str, planners: Sequence[str], cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Dict[str, Any]]:
    goals = load_goals()
    goal = goals[goal_name]
    bank = load_bank(goal_name, goals)
    families = scenario_families(goal_name)
    thresholds = cfg["thresholds"]
    tau = float(thresholds["facet_coverage"])
    ablation = {"skip_decontamination": False, "skip_coverage_constraints": False, **(cfg.get("ablation") or {})}
    # group exam (user decision 2026-11-02): the exam is composed for exactly the planners being compared
    group_exam = cfg.get("group_exam")
    common_planners = list(planners) if group_exam else list(cfg["common_exam_planners"])
    all_planners = list(dict.fromkeys(common_planners + list(planners)))
    cards = {p: load_training_card(p) for p in all_planners}

    candidates = [it for it in bank if it.implemented and it.facet in goal.active_facets]
    not_candidates = [
        {"metric": it.metric_name, "reason": "deferred_not_implemented" if not it.implemented else "facet_deferred"}
        for it in bank
        if it not in candidates
    ]
    for f in goal.active_facets:
        if not any(it.facet == f for it in candidates):
            raise CompositionError(f"{goal_name}: no implemented candidate for active facet {f!r}")

    run_dir = out_dir / goal_name
    client = LLMClient(cfg["llm"], run_dir / "llm_calls")
    record: Dict[str, Any] = {"goal": goal_name, "ablation": ablation, "started_utc": datetime.datetime.utcnow().isoformat() + "Z"}

    # Stage 3
    if ablation["skip_decontamination"]:
        lineage = None
    else:
        lineage = {p: analyze_lineage(client, goal, cards[p], candidates, float(thresholds["exclude_overlap_score"])) for p in all_planners}
    record["lineage"] = lineage
    # Stage 4
    semantic = analyze_semantic_redundancy(client, goal, candidates)
    empirical_path = cfg.get("empirical_redundancy_path")
    empirical = load_empirical_redundancy(Path(empirical_path) if empirical_path else None, goal_name, candidates)
    record["redundancy"] = {"semantic": semantic, "empirical": empirical}
    cand_names = [c.metric_name for c in candidates]
    # Stages 5 + 6
    coverage = analyze_coverage(client, goal, candidates, redundancy_payload(semantic, empirical, cand_names))
    scenarios = assign_scenarios(client, goal, candidates, families, int(cfg.get("min_scenarios_per_metric", 1)))
    record["coverage"], record["scenario_assignment"] = coverage, scenarios

    def survivors_for(ps: Sequence[str]) -> List[EvidenceItem]:
        if lineage is None:
            return list(candidates)
        return [it for it in candidates if all(lineage[p][it.metric_name]["final_decision"] == "include" for p in ps)]

    def lineage_notes(ps: Sequence[str]) -> Dict[str, Any]:
        if lineage is None:
            return {}
        return {
            it.metric_name: {p: {k: lineage[p][it.metric_name][k] for k in ("training_overlap_score", "overlap_type")} for p in ps}
            for it in candidates
        }

    def red_for(names: Sequence[str]):
        return redundancy_payload(semantic, empirical, sorted(names))

    # Stage 7/8: common exam
    common_surv = survivors_for(common_planners)
    full_goal, dropped_facets = goal, []
    if group_exam:
        goal, dropped_facets = examinable_goal(goal, common_surv, coverage, tau, int(group_exam["min_exam_metrics"]))
        record["group_exam"] = {"planners": common_planners, "min_exam_metrics": int(group_exam["min_exam_metrics"]), "dropped_facets": dropped_facets}
    k = len(goal.active_facets)
    if ablation["skip_coverage_constraints"]:
        if len(common_surv) < k:
            raise CompositionError(f"{goal_name}: only {len(common_surv)} survivors for a {k}-metric exam")
        messages = compose_common_free_messages(
            goal, common_surv, coverage, scenarios, lineage_notes(common_planners), [cards[p] for p in common_planners], k,
            red_for([it.metric_name for it in common_surv]),
        )
    else:
        for f in goal.active_facets:
            if not _eligible(common_surv, f, coverage, tau):
                raise CompositionError(f"{goal_name}: after decontamination no metric covers facet {f!r} at tau_f={tau}")
        if not feasible_common_exams(goal, common_surv, coverage, tau, semantic):
            raise CompositionError(f"{goal_name}: every coverage-feasible common exam contains a semantic hard-conflict pair")
        messages = compose_common_messages(
            goal, common_surv, coverage, scenarios, lineage_notes(common_planners), [cards[p] for p in common_planners], tau,
            red_for([it.metric_name for it in common_surv]),
        )
    resp = client.chat(messages, call_name=f"compose_common_{goal_name}")
    common_obj = parse_json_object(resp.content, "compose_common")
    common = validate_selection(common_obj, "common_exam", {it.metric_name for it in common_surv}, scenarios, "compose_common")
    if ablation["skip_coverage_constraints"]:
        check_common_free_rules(common, common_surv, k, semantic)
        audit = {"status": "not_applicable_ablation_skip_coverage_constraints"}
    else:
        check_common_rules(common, goal, common_surv, coverage, tau, semantic)
        audit = empirical_audit(common, goal, common_surv, coverage, tau, semantic, empirical)
    record["common_exam"] = {"selection": common, "rationale": common_obj["rationale"], "empirical_audit": audit}
    common_names = {s["metric"] for s in common}

    # Stage 8: per-planner independent extension
    specs = {}
    for p in planners:
        surv = [it for it in survivors_for([p]) if it.metric_name not in common_names]
        if surv and not group_exam:
            resp_p = client.chat(
                compose_extension_messages(
                    goal, surv, coverage, scenarios, lineage_notes([p]), cards[p],
                    [{"metric": s["metric"], "facet": s["facet"]} for s in common],
                    int(cfg["independent_extension_max_metrics"]), tau,
                    red_for([it.metric_name for it in surv] + sorted(common_names)),
                ),
                call_name=f"compose_extension_{goal_name}_{p}",
            )
            ext_obj = parse_json_object(resp_p.content, "compose_extension")
            ext = validate_selection(ext_obj, "independent_extension", {it.metric_name for it in surv}, scenarios, f"extension[{p}]")
            check_extension_rules(ext, common_names, surv, coverage, tau, int(cfg["independent_extension_max_metrics"]))
            ext_rationale = ext_obj["rationale"]
        else:
            ext, ext_rationale = [], "group exam: no independent extension" if group_exam else "no surviving candidate outside the common exam"
        record.setdefault("independent_extension", {})[p] = {"selection": ext, "rationale": ext_rationale}

        covered = {f: any(coverage[s["metric"]][f] >= tau for s in common) for f in full_goal.active_facets}
        selected = [s["metric"] for s in common] + [s["metric"] for s in ext]
        spec = {
            "exam_spec_version": EXAM_SPEC_VERSION,
            "goal": goal_name,
            "planner": p,
            "excluded_metrics": [
                {
                    "metric": m,
                    "reason": ";".join(a["exclusion_rules_triggered"]),
                    "training_overlap_score": a["training_overlap_score"],
                    "overlap_type": a["overlap_type"],
                }
                for m, a in (lineage[p].items() if lineage is not None else [])
                if a["final_decision"] == "exclude"
            ],
            "common_exam": [{key: s[key] for key in ("metric", "facet", "scenarios", "reason")} for s in common],
            "independent_extension": [{key: s[key] for key in ("metric", "facet", "scenarios", "reason")} for s in ext],
            "coverage": {f: ("deferred" if f in full_goal.deferred_facets else covered[f]) for f in full_goal.facets},
            "coverage_map": {m: coverage[m] for m in selected},
            "redundancy": subset(semantic, empirical, selected),
            "provenance": {
                "requested_model": cfg["llm"]["model"],
                "served_models": sorted({json.load(open(x))["response"].get("model", "unknown") for x in sorted((run_dir / "llm_calls").glob("*.json"))}),
                "temperature": cfg["llm"]["temperature"],
                "seed": cfg["llm"].get("seed"),
                "thresholds": thresholds,
                "ablation": ablation,
                "common_exam_planners": common_planners,
                "group_exam": record.get("group_exam"),
                "excluded_from_common_exam": sorted(it.metric_name for it in candidates if it not in common_surv),
                "not_candidates": not_candidates,
                "empirical_audit": audit,
                "llm_call_log_dir": str(run_dir / "llm_calls"),
                "bank_sha256": _sha256(BANKS_DIR / f"{goal_name}.yaml"),
                "card_sha256": {q: _sha256(PLANNER_CARDS_DIR / f"{q}.yaml") for q in sorted(set(common_planners + [p]))},
                "composed_utc": datetime.datetime.utcnow().isoformat() + "Z",
            },
        }
        validate_exam_spec(spec, {it.metric_name for it in bank}, set(families), full_goal.facets)
        specs[p] = spec

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "composition_record.json", "w") as f:
        json.dump(record, f, indent=2)
    for p, spec in specs.items():
        with open(run_dir / f"ExamSpecification_{p}.json", "w") as f:
            json.dump(spec, f, indent=2)
    return specs


def check_extension_rules(selection, common_names, survivors, coverage, tau, max_metrics) -> None:
    by_name = {it.metric_name: it for it in survivors}
    if len(selection) > max_metrics:
        raise SchemaError(f"independent_extension: {len(selection)} metrics > max {max_metrics}")
    for s in selection:
        if s["metric"] in common_names:
            raise SchemaError(f"independent_extension: {s['metric']} is already in the common exam")
        item = by_name[s["metric"]]
        if s["facet"] != item.facet:
            raise SchemaError(f"independent_extension: {s['metric']} facet {s['facet']!r} != bank facet {item.facet!r}")
        if coverage[s["metric"]][s["facet"]] < tau:
            raise SchemaError(f"independent_extension: {s['metric']} coverage below tau_f")
