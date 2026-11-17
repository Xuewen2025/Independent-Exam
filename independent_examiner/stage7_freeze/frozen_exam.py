"""
independent_examiner/stage7_freeze/frozen_exam.py -- frozen, versioned common exam (gaps 4 + 5, user decisions 2026-10-22).

Gap 5  official exam = per-facet MAJORITY VOTE over the N compositions of one
       stability group (independent_examiner/stage6_exam_composition/compose_goal_exam.py --repeats N). Ties are
       broken deterministically: higher mean coverage C(f, m), then lower
       empirical redundancy with the other voted metrics, then name. The
       voted exam must pass the composer's hard rules (one metric per facet,
       coverage >= tau_f, no semantic hard-conflict pair, distinct
       measurement families when feasible, no metric excluded for a
       common-exam planner), judged on CONSENSUS judgements over the N runs:
           lineage     modal final decision per (planner, metric); tie -> exclude
           semantic    modal relation (tie -> the more severe one), mean score
           coverage    mean C(f, m)
           scenarios   families assigned in a majority of runs
       If the voted exam fails, the feasible exam with the most votes is
       used instead (recorded as a fallback).
Gap 4  the frozen exam is written to a manifest whose sha256 covers the
       common exams AND the consensus judgements; every ExamSpecification of
       the frozen exam carries that hash and is checked against the manifest
       before scoring. A version is never overwritten. A planner added later
       is scored on the same exam: if its lineage excludes a common metric,
       only that planner's facet is marked "not comparable" and a same-facet
       substitute is used for it; the other planners' specs are unchanged.
Gap 6  C_stability = mean over active facets of the voted metric's vote
       frequency (stored per facet as `facet_vote_frequency`).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

from independent_examiner.stage6_exam_composition.exam_composer import check_common_rules, check_extension_rules, feasible_common_exams, hard_conflicts
from independent_examiner.stage6_exam_composition.schema import HARD_REDUNDANCY_RELATIONS, REDUNDANCY_RELATIONS, SchemaError, pair_key
from independent_examiner.registry import EvidenceItem, GoalSpec


class FrozenExamError(RuntimeError):
    pass


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# --- consensus judgements -------------------------------------------------------
def consensus_lineage(runs: Sequence[Dict[str, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """runs[i][metric] = one planner's lineage assessment -> modal final decision (tie -> exclude), mean overlap score."""
    n = len(runs)
    out = {}
    for m in runs[0]:
        entries = [r[m] for r in runs]
        votes = Counter(e["final_decision"] for e in entries)
        decision = "exclude" if votes["exclude"] * 2 >= n else "include"
        rep = next(e for e in entries if e["final_decision"] == decision)
        out[m] = {
            "training_overlap_score": sum(e["training_overlap_score"] for e in entries) / n,
            "overlap_type": Counter(e["overlap_type"] for e in entries).most_common(1)[0][0],
            "final_decision": decision,
            "decision_votes": dict(votes),
            "exclusion_rules_triggered": rep["exclusion_rules_triggered"],
        }
    return out


def consensus_judgements(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Majority / mean of the N runs' lineage, semantic redundancy, coverage and scenario assignment."""
    n = len(records)
    lineage = {p: consensus_lineage([r["lineage"][p] for r in records]) for p in records[0]["lineage"]}
    semantic = {}
    for k in records[0]["redundancy"]["semantic"]:
        entries = [r["redundancy"]["semantic"][k] for r in records]
        counts = Counter(e["relation"] for e in entries)
        top = max(counts.values())
        relation = min((rel for rel, c in counts.items() if c == top), key=REDUNDANCY_RELATIONS.index)  # tie -> more severe
        semantic[k] = {
            "redundancy": sum(e["redundancy"] for e in entries) / n,
            "relation": relation,
            "relation_votes": dict(counts),
            "hard_conflict": relation in HARD_REDUNDANCY_RELATIONS,
            "reason": next(e["reason"] for e in entries if e["relation"] == relation),
        }
    coverage = {m: {f: sum(r["coverage"][m][f] for r in records) / n for f in records[0]["coverage"][m]} for m in records[0]["coverage"]}
    scenarios = {}
    for m in records[0]["scenario_assignment"]:
        fams = Counter(f for r in records for f in r["scenario_assignment"][m])
        kept = sorted(f for f, c in fams.items() if c * 2 > n)
        scenarios[m] = kept or [fams.most_common(1)[0][0]]
    return {
        "lineage": lineage,
        "semantic": semantic,
        "empirical": records[0]["redundancy"]["empirical"],  # precomputed file, identical in every run
        "coverage": coverage,
        "scenario_assignment": scenarios,
    }


def survivors(candidates: Sequence[EvidenceItem], lineage: Dict[str, Dict[str, Any]], planners: Sequence[str]) -> List[EvidenceItem]:
    return [it for it in candidates if all(lineage[p][it.metric_name]["final_decision"] == "include" for p in planners)]


def _max_rho(name: str, others: Sequence[str], empirical: Dict[str, Any]) -> float:
    vals = [empirical["pairs"].get(pair_key(name, o)) for o in others if o != name]
    vals = [v for v in vals if v is not None]
    return max(vals, default=0.0)


def _voted_scenarios(records, part_of, metric: str, assigned: Sequence[str]) -> List[str]:
    """Families listed for `metric` in a majority of the runs that selected it, within its consensus assignment."""
    picks = [s["scenarios"] for r in records for s in part_of(r) if s["metric"] == metric]
    fams = Counter(f for p in picks for f in p)
    kept = sorted(f for f, c in fams.items() if c * 2 > len(picks) and f in assigned)
    return kept or list(assigned)


# --- gap 5: majority vote -------------------------------------------------------------
def majority_vote_common(
    records: Sequence[Dict[str, Any]], goal: GoalSpec, candidates: Sequence[EvidenceItem], cons: Dict[str, Any], tau: float, common_planners: Sequence[str]
) -> Dict[str, Any]:
    n = len(records)
    picks = {f: [next((s["metric"] for s in r["common_exam"]["selection"] if s["facet"] == f), None) for r in records] for f in goal.active_facets}
    votes = {f: Counter(m for m in ps if m is not None) for f, ps in picks.items()}
    cov, emp = cons["coverage"], cons["empirical"]
    winners: Dict[str, str] = {}
    tie_breaks: Dict[str, Any] = {}
    for f in goal.active_facets:  # untied facets first, so tied ones can be judged against them
        if not votes[f]:  # group exam: no run examined this facet -> resolved by the feasible-exam fallback below
            winners[f] = None
            continue
        top = max(votes[f].values())
        tied = sorted(m for m, c in votes[f].items() if c == top)
        if len(tied) == 1:
            winners[f] = tied[0]
    for f in goal.active_facets:
        if f in winners:
            continue
        top = max(votes[f].values())
        tied = sorted(m for m, c in votes[f].items() if c == top)
        key = lambda m: (-cov[m][f], _max_rho(m, list(winners.values()), emp), m)  # noqa: E731
        winners[f] = min(tied, key=key)
        tie_breaks[f] = {"tied": tied, "keys": {m: list(key(m)[:2]) for m in tied}, "rule": "coverage desc, empirical redundancy asc, name"}

    surv = survivors(candidates, cons["lineage"], common_planners)
    by_name = {it.metric_name: it for it in surv}
    selection = [{"metric": winners[f], "facet": f} for f in goal.active_facets]
    fallback = None
    try:
        missing = [s["metric"] for s in selection if s["metric"] not in by_name]  # None = facet never voted
        if missing:
            raise SchemaError(f"voted metrics excluded by consensus lineage: {missing}")
        check_common_rules(selection, goal, surv, cov, tau, cons["semantic"])
    except SchemaError as e:
        feasible = []
        for combo in feasible_common_exams(goal, surv, cov, tau, cons["semantic"]):
            sel = [{"metric": it.metric_name, "facet": it.facet} for it in combo]
            try:
                check_common_rules(sel, goal, surv, cov, tau, cons["semantic"])
            except SchemaError:
                continue
            names = [it.metric_name for it in combo]
            score = (-sum(votes[it.facet].get(it.metric_name, 0) for it in combo), -sum(cov[it.metric_name][it.facet] for it in combo),
                     max((_max_rho(a, names, emp) for a in names), default=0.0), sorted(names))
            feasible.append((score, sel))
        if not feasible:
            raise FrozenExamError(f"{goal.name}: no feasible common exam under the consensus judgements ({e})")
        selection = min(feasible, key=lambda x: x[0])[1]
        fallback = {"reason": str(e), "voted": winners}
    freq = {s["facet"]: votes[s["facet"]].get(s["metric"], 0) / n for s in selection}
    common = [
        {"metric": s["metric"], "facet": s["facet"],
         "scenarios": _voted_scenarios(records, lambda r: r["common_exam"]["selection"], s["metric"], cons["scenario_assignment"][s["metric"]]),
         "reason": f"majority vote {votes[s['facet']].get(s['metric'], 0)}/{n} runs for facet {s['facet']}"}
        for s in selection
    ]
    return {
        "common_exam": common,
        "facet_votes": {f: dict(v) for f, v in votes.items()},
        "facet_picks": picks,
        "facet_vote_frequency": freq,
        "tie_breaks": tie_breaks,
        "fallback": fallback,
    }


def majority_vote_extension(
    records, planner: str, candidates: Sequence[EvidenceItem], cons: Dict[str, Any], common_names: Sequence[str], tau: float, max_metrics: int
) -> List[Dict[str, Any]]:
    n = len(records)
    surv = [it for it in survivors(candidates, cons["lineage"], [planner]) if it.metric_name not in common_names]
    part = lambda r: r["independent_extension"][planner]["selection"]  # noqa: E731
    votes = Counter(s["metric"] for r in records for s in part(r))
    keep = [it for it in surv if votes[it.metric_name] * 2 > n and cons["coverage"][it.metric_name][it.facet] >= tau]
    keep.sort(key=lambda it: (-votes[it.metric_name], -cons["coverage"][it.metric_name][it.facet], it.metric_name))
    ext = [
        {"metric": it.metric_name, "facet": it.facet,
         "scenarios": _voted_scenarios(records, part, it.metric_name, cons["scenario_assignment"][it.metric_name]),
         "reason": f"majority vote {votes[it.metric_name]}/{n} runs"}
        for it in keep[:max_metrics]
    ]
    check_extension_rules(ext, set(common_names), surv, cons["coverage"], tau, max_metrics)
    return ext


# --- gap 4: manifest + late planners -----------------------------------------------------
def manifest_core(exam_id: str, version: str, goals: Dict[str, Any]) -> Dict[str, Any]:
    """The hashed part of a frozen exam: per goal the common exam, vote frequencies, bank hash and consensus judgements."""
    return {"exam_id": exam_id, "version": version, "goals": goals}


def load_manifest(path: Path) -> Dict[str, Any]:
    with open(path) as f:
        man = json.load(f)
    sha = canonical_sha256(man["core"])
    if sha != man["sha256"]:
        raise FrozenExamError(f"{path}: content hash {sha} != recorded {man['sha256']} (frozen exam was modified)")
    return man


def check_frozen_spec(spec: Dict[str, Any], bank_sha256: str) -> Dict[str, Any]:
    """Verify an ExamSpecification against its frozen manifest; returns the manifest's goal entry."""
    fz = spec["frozen_exam"]
    path = Path(fz["manifest"])
    if not path.exists():  # recorded before a repo move: locate by exam id + version (integrity = the sha256 checks)
        from independent_examiner.paths import RESULTS_ROOT

        path = RESULTS_ROOT / "goal_exam" / "frozen_exams" / fz["exam_id"] / f"{fz['version']}.json"
    man = load_manifest(path)
    if man["sha256"] != fz["sha256"]:
        raise FrozenExamError(f"{spec['planner']}/{spec['goal']}: spec hash {fz['sha256']} != manifest {man['sha256']}")
    g = man["core"]["goals"][spec["goal"]]
    if g["bank_sha256"] != bank_sha256:
        raise FrozenExamError(f"{spec['goal']}: evidence bank changed since the exam was frozen")
    frozen = {(it["metric"], it["facet"], tuple(it["scenarios"])) for it in g["common_exam"]}
    for it in spec["common_exam"]:
        if it.get("comparable", True) and (it["metric"], it["facet"], tuple(it["scenarios"])) not in frozen:
            raise FrozenExamError(f"{spec['planner']}/{spec['goal']}: common item {it['metric']} is not part of the frozen exam")
    substituted = {it["facet"] for it in spec["common_exam"] if not it.get("comparable", True)}
    kept = {it["facet"] for it in spec["common_exam"] if it.get("comparable", True)}
    if {it["facet"] for it in g["common_exam"]} - kept - substituted - set(fz.get("not_comparable_facets", [])):
        raise FrozenExamError(f"{spec['planner']}/{spec['goal']}: frozen common items missing without a not-comparable mark")
    return g


def substitute_common(
    frozen_goal: Dict[str, Any], planner_lineage: Dict[str, Dict[str, Any]], bank: Dict[str, EvidenceItem], tau: float
) -> Dict[str, Any]:
    """Common exam for a planner added after freezing: contaminated frozen metrics are replaced by a same-facet substitute.

    Substitute = a same-facet bank metric that survives the planner's lineage, covers the facet at
    tau_f (consensus coverage), forms no semantic hard conflict with the remaining frozen metrics;
    preferring a measurement family distinct from them, then higher coverage, then lower empirical
    redundancy with them, then name. No substitute -> the facet is left out (not comparable, uncovered).
    """
    cons = frozen_goal["consensus"]
    keep = [it for it in frozen_goal["common_exam"] if planner_lineage[it["metric"]]["final_decision"] == "include"]
    bad = [it for it in frozen_goal["common_exam"] if planner_lineage[it["metric"]]["final_decision"] != "include"]
    common = [dict(it) for it in keep]
    not_comparable, substitutes = [], {}
    for it in bad:
        f = it["facet"]
        others = [c["metric"] for c in common]
        fams = {bank[o].measurement_family for o in others}
        cands = [
            m for m, b in bank.items()
            if b.facet == f and m in cons["coverage"] and m != it["metric"] and m not in others
            and planner_lineage.get(m, {}).get("final_decision") == "include"
            and cons["coverage"][m][f] >= tau
            and not hard_conflicts(others + [m], cons["semantic"])
        ]
        not_comparable.append(f)
        if not cands:
            substitutes[f] = None
            continue
        sub = min(cands, key=lambda m: (bank[m].measurement_family in fams, -cons["coverage"][m][f], _max_rho(m, others, cons["empirical"]), m))
        substitutes[f] = sub
        common.append({"metric": sub, "facet": f, "scenarios": list(cons["scenario_assignment"][sub]),
                       "reason": f"substitute for {it['metric']} (excluded by this planner's lineage)", "comparable": False, "replaces": it["metric"]})
    order = [it["facet"] for it in frozen_goal["common_exam"]]
    common.sort(key=lambda c: order.index(c["facet"]))
    return {"common_exam": common, "not_comparable_facets": sorted(not_comparable), "substitutes": substitutes}


def c_stability(frozen: Dict[str, Any], active_facets: Sequence[str]) -> float:
    freq = frozen["facet_vote_frequency"]
    return sum(freq.get(f, 0.0) for f in active_facets) / len(active_facets)


