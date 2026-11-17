"""
independent_examiner/stage6_exam_composition/schema.py

Strict validators for every LLM output and for the final
ExamSpecification (Stages 9 + 14). A violation raises `SchemaError`; the
output is rejected, never repaired. Validation checks both SHAPE (keys,
types, ranges) and CLOSED-WORLD membership (metric names must come from
the bank's candidate set, scenario names from the scenario registry).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence, Set

OVERLAP_TYPES = (
    "none",  # unrelated to any training signal
    "conceptual",  # same broad goal, different signal and measurement
    "shared_signal",  # uses a signal that is also supervised/optimized, but measures something else
    "deterministic_transformation",  # a (near-)deterministic function of an optimized quantity
    "identical",  # the optimized quantity itself
    "reward_term",  # used in reward computation
)
DIRECT_OVERLAP_TYPES = ("deterministic_transformation", "identical", "reward_term")
DECISIONS = ("include", "exclude")
# Stage 4 semantic relation between two metrics. The first three are
# "direct or near-direct transformations" (same definition / underlying
# signal / measurement principle): such a pair may NOT both enter the
# common exam (hard rule, enforced in code).
REDUNDANCY_RELATIONS = (
    "identical",  # the same quantity
    "deterministic_transformation",  # one is a deterministic function of the other
    "near_deterministic_transformation",  # same signal + measurement principle, near-monotone relation
    "shared_principle",  # same measurement principle, different signal or statistic
    "partial_overlap",  # some shared signals / failure modes, different principle
    "distinct",  # different questions
)
HARD_REDUNDANCY_RELATIONS = REDUNDANCY_RELATIONS[:3]
# v1: MVP. v2 (phase 2): + `redundancy` (semantic + empirical among the
# selected metrics) and `coverage_map` (C(f, m) of the selected metrics).
# v3 (frozen exam, goal_exam/composer/frozen_exam.py): + `frozen_exam`
# (manifest path + sha256, vote frequencies); common items may carry
# `comparable: false` + `replaces` (same-facet substitute for a late planner).
EXAM_SPEC_VERSION = 2
FROZEN_EXAM_SPEC_VERSION = 3
SUPPORTED_EXAM_SPEC_VERSIONS = (1, 2, 3)


class SchemaError(ValueError):
    pass


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise SchemaError(msg)


def _keys_exact(obj: Dict[str, Any], required: Iterable[str], where: str, optional: Iterable[str] = ()) -> None:
    _require(isinstance(obj, dict), f"{where}: expected an object")
    req, opt = set(required), set(optional)
    missing = req - set(obj)
    extra = set(obj) - req - opt
    _require(not missing, f"{where}: missing keys {sorted(missing)}")
    _require(not extra, f"{where}: unexpected keys {sorted(extra)}")


def _unit_float(x: Any, where: str) -> float:
    _require(isinstance(x, (int, float)) and not isinstance(x, bool), f"{where}: expected a number, got {x!r}")
    _require(0.0 <= float(x) <= 1.0, f"{where}: {x} outside [0, 1]")
    return float(x)


def _str(x: Any, where: str) -> str:
    _require(isinstance(x, str) and x.strip() != "", f"{where}: expected a non-empty string")
    return x


def _name_set(items: Sequence[Dict[str, Any]], key: str, allowed: Set[str], where: str, exact: bool) -> List[str]:
    names = [it.get(key) for it in items]
    _require(all(isinstance(n, str) for n in names), f"{where}: every entry needs a string {key!r}")
    _require(len(names) == len(set(names)), f"{where}: duplicate {key} entries")
    unknown = set(names) - allowed
    _require(not unknown, f"{where}: names outside the allowed set (invented?): {sorted(unknown)}")
    if exact:
        missing = allowed - set(names)
        _require(not missing, f"{where}: missing entries for {sorted(missing)}")
    return names


# --- Stage 3 ---------------------------------------------------------------
def validate_lineage(obj: Dict[str, Any], goal: str, planner: str, candidates: Set[str]) -> Dict[str, Dict[str, Any]]:
    _keys_exact(obj, ("goal", "planner", "assessments"), "lineage")
    _require(obj["goal"] == goal, f"lineage: goal {obj['goal']!r} != {goal!r}")
    _require(obj["planner"] == planner, f"lineage: planner {obj['planner']!r} != {planner!r}")
    _require(isinstance(obj["assessments"], list), "lineage.assessments: expected a list")
    _name_set(obj["assessments"], "metric_name", candidates, "lineage.assessments", exact=True)
    out = {}
    for a in obj["assessments"]:
        w = f"lineage[{a['metric_name']}]"
        _keys_exact(a, ("metric_name", "training_overlap_score", "overlap_type", "overlapping_training_signal", "decision", "reason"), w)
        _unit_float(a["training_overlap_score"], f"{w}.training_overlap_score")
        _require(a["overlap_type"] in OVERLAP_TYPES, f"{w}.overlap_type {a['overlap_type']!r} not in {OVERLAP_TYPES}")
        _require(a["decision"] in DECISIONS, f"{w}.decision {a['decision']!r} not in {DECISIONS}")
        _require(isinstance(a["overlapping_training_signal"], (str, type(None))), f"{w}.overlapping_training_signal: string or null")
        _str(a["reason"], f"{w}.reason")
        out[a["metric_name"]] = a
    return out


# --- Stage 4 ---------------------------------------------------------------
def validate_redundancy(obj: Dict[str, Any], goal: str, candidates: Set[str]) -> Dict[str, Dict[str, Any]]:
    """Exactly one entry per UNORDERED candidate pair -> {"a|b" (sorted): entry}."""
    _keys_exact(obj, ("goal", "pairs"), "redundancy")
    _require(obj["goal"] == goal, f"redundancy: goal {obj['goal']!r} != {goal!r}")
    _require(isinstance(obj["pairs"], list), "redundancy.pairs: expected a list")
    expected = {pair_key(a, b) for a in candidates for b in candidates if a < b}
    out: Dict[str, Dict[str, Any]] = {}
    for p in obj["pairs"]:
        _keys_exact(p, ("metric_a", "metric_b", "redundancy", "relation", "reason"), "redundancy.pairs[]")
        a, b = p["metric_a"], p["metric_b"]
        w = f"redundancy[{a} vs {b}]"
        _require(isinstance(a, str) and isinstance(b, str), f"{w}: metric names must be strings")
        _require(a in candidates and b in candidates, f"{w}: names outside the candidate set (invented?)")
        _require(a != b, f"{w}: self-pair")
        key = pair_key(a, b)
        _require(key not in out, f"{w}: pair listed twice")
        _require(p["relation"] in REDUNDANCY_RELATIONS, f"{w}.relation {p['relation']!r} not in {REDUNDANCY_RELATIONS}")
        out[key] = {
            "metric_a": min(a, b),
            "metric_b": max(a, b),
            "redundancy": _unit_float(p["redundancy"], f"{w}.redundancy"),
            "relation": p["relation"],
            "reason": _str(p["reason"], f"{w}.reason"),
        }
    missing = expected - set(out)
    _require(not missing, f"redundancy: missing pairs {sorted(missing)}")
    return out


def pair_key(a: str, b: str) -> str:
    return "|".join(sorted((a, b)))


# --- Stage 5 ---------------------------------------------------------------
def validate_coverage(obj: Dict[str, Any], goal: str, facets: Sequence[str], candidates: Set[str]) -> Dict[str, Dict[str, float]]:
    _keys_exact(obj, ("goal", "coverage"), "coverage")
    _require(obj["goal"] == goal, f"coverage: goal {obj['goal']!r} != {goal!r}")
    _require(isinstance(obj["coverage"], list), "coverage.coverage: expected a list")
    _name_set(obj["coverage"], "metric_name", candidates, "coverage.coverage", exact=True)
    out = {}
    for c in obj["coverage"]:
        w = f"coverage[{c['metric_name']}]"
        _keys_exact(c, ("metric_name", "facet_scores", "reason"), w)
        fs = c["facet_scores"]
        _keys_exact(fs, facets, f"{w}.facet_scores")
        out[c["metric_name"]] = {f: _unit_float(fs[f], f"{w}.facet_scores.{f}") for f in facets}
        _str(c["reason"], f"{w}.reason")
    return out


# --- Stage 6 ---------------------------------------------------------------
def validate_scenarios(obj: Dict[str, Any], goal: str, families: Set[str], candidates: Set[str], min_include: int) -> Dict[str, List[str]]:
    _keys_exact(obj, ("goal", "assignments"), "scenarios")
    _require(obj["goal"] == goal, f"scenarios: goal {obj['goal']!r} != {goal!r}")
    _require(isinstance(obj["assignments"], list), "scenarios.assignments: expected a list")
    _name_set(obj["assignments"], "metric_name", candidates, "scenarios.assignments", exact=True)
    out = {}
    for a in obj["assignments"]:
        w = f"scenarios[{a['metric_name']}]"
        _keys_exact(a, ("metric_name", "include", "exclude", "reason"), w)
        inc, exc = a["include"], a["exclude"]
        _require(isinstance(inc, list) and isinstance(exc, list), f"{w}: include/exclude must be lists")
        _require(len(inc) == len(set(inc)) and len(exc) == len(set(exc)), f"{w}: duplicate scenario names")
        bad = (set(inc) | set(exc)) - families
        _require(not bad, f"{w}: unknown (invented?) scenario families {sorted(bad)}")
        _require(not (set(inc) & set(exc)), f"{w}: families both included and excluded")
        _require(set(inc) | set(exc) == families, f"{w}: include+exclude must partition all families {sorted(families)}")
        _require(len(inc) >= min_include, f"{w}: needs at least {min_include} included family")
        _str(a["reason"], f"{w}.reason")
        out[a["metric_name"]] = sorted(inc)
    return out


# --- Stage 7/8 composition ----------------------------------------------------
def validate_selection(obj: Dict[str, Any], key: str, allowed_metrics: Set[str], allowed_scenarios: Dict[str, List[str]], where: str) -> List[Dict[str, Any]]:
    _keys_exact(obj, (key, "rationale"), where)
    _str(obj["rationale"], f"{where}.rationale")
    items = obj[key]
    _require(isinstance(items, list), f"{where}.{key}: expected a list")
    _name_set(items, "metric", allowed_metrics, f"{where}.{key}", exact=False)
    out = []
    for it in items:
        w = f"{where}.{key}[{it['metric']}]"
        _keys_exact(it, ("metric", "facet", "scenarios", "reason"), w)
        scen = it["scenarios"]
        _require(isinstance(scen, list) and scen, f"{w}.scenarios: non-empty list required")
        _require(len(scen) == len(set(scen)), f"{w}.scenarios: duplicates")
        bad = set(scen) - set(allowed_scenarios[it["metric"]])
        _require(not bad, f"{w}.scenarios: {sorted(bad)} not among the metric's assigned families {allowed_scenarios[it['metric']]}")
        _str(it["reason"], f"{w}.reason")
        out.append({"metric": it["metric"], "facet": it["facet"], "scenarios": list(scen), "reason": it["reason"]})
    return out


# --- Stage 9 final spec (assembled by code, re-validated before any run) ------
def validate_exam_spec(spec: Dict[str, Any], bank_names: Set[str], families: Set[str], facets: Sequence[str]) -> None:
    version = spec.get("exam_spec_version")
    _require(version in SUPPORTED_EXAM_SPEC_VERSIONS, f"exam_spec: unsupported version {version!r}")
    base = ("exam_spec_version", "goal", "planner", "excluded_metrics", "common_exam", "independent_extension", "coverage", "provenance")
    _keys_exact(spec, base + (("redundancy", "coverage_map") if version >= 2 else ()) + (("frozen_exam",) if version >= 3 else ()), "exam_spec")
    seen: Set[str] = set()
    for part in ("common_exam", "independent_extension"):
        for it in spec[part]:
            extra = ("comparable", "replaces") if version >= 3 and part == "common_exam" else ()
            _keys_exact(it, ("metric", "facet", "scenarios"), f"exam_spec.{part}", optional=("reason",) + extra)
            _require(it["metric"] in bank_names, f"exam_spec.{part}: unknown metric {it['metric']!r}")
            _require(it["metric"] not in seen, f"exam_spec: metric {it['metric']!r} appears twice")
            seen.add(it["metric"])
            _require(it["facet"] in facets, f"exam_spec.{part}: unknown facet {it['facet']!r}")
            _require(set(it["scenarios"]) <= families and it["scenarios"], f"exam_spec.{part}: bad scenarios {it['scenarios']}")
    if version >= 3:
        _keys_exact(spec["frozen_exam"], ("exam_id", "version", "manifest", "sha256", "facet_vote_frequency", "not_comparable_facets"), "exam_spec.frozen_exam", optional=("group", "member_runs"))
        for it in spec["common_exam"]:
            _require(it.get("comparable", True) or it.get("replaces"), f"exam_spec.common_exam[{it['metric']}]: a non-comparable item must name the metric it replaces")
            _require(it.get("comparable", True) or it["facet"] in spec["frozen_exam"]["not_comparable_facets"], f"exam_spec.common_exam[{it['metric']}]: substituted facet not marked not comparable")
    excluded = {e["metric"] for e in spec["excluded_metrics"]}
    _require(not (excluded & seen), f"exam_spec: excluded metrics selected: {sorted(excluded & seen)}")
    _keys_exact(spec["coverage"], facets, "exam_spec.coverage")
    if version >= 2:
        _keys_exact(spec["coverage_map"], seen, "exam_spec.coverage_map")
        for m, fs in spec["coverage_map"].items():
            _require(set(fs) <= set(facets), f"exam_spec.coverage_map[{m}]: unknown facets")
            for f, v in fs.items():
                _unit_float(v, f"exam_spec.coverage_map[{m}][{f}]")
        red = spec["redundancy"]
        _keys_exact(red, ("semantic", "empirical", "empirical_source"), "exam_spec.redundancy")
        common = [it["metric"] for it in spec["common_exam"]]
        for a in common:
            for b in common:
                if a < b:
                    rel = red["semantic"][pair_key(a, b)]["relation"]
                    _require(rel not in HARD_REDUNDANCY_RELATIONS, f"exam_spec: common exam holds a {rel} pair ({a}, {b})")
