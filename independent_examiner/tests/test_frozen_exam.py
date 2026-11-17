"""Frozen exam (gaps 4-6): majority vote, consensus, tie-break, fallback, late-planner substitute, hash check, C_stability.

Run:  PYTHONPATH=. python -m pytest goal_exam/tests -q
"""

from __future__ import annotations

import json

import pytest

from independent_examiner.stage7_freeze.frozen_exam import (
    FrozenExamError,
    c_stability,
    canonical_sha256,
    check_frozen_spec,
    consensus_judgements,
    load_manifest,
    majority_vote_common,
    substitute_common,
)
from independent_examiner.stage6_exam_composition.schema import pair_key
from independent_examiner.stage8_scoring.scorer import exam_confidence
from independent_examiner.registry import EvidenceItem, GoalSpec

GOAL = GoalSpec("g", "", ["f1", "f2"], {}, {})
PLANNERS = ["p"]


def item(name, facet, family):
    return EvidenceItem(name, "g", facet, "higher_is_better", family, name, ["s1", "s2"], "implemented")


ITEMS = [item("a1", "f1", "geom"), item("a2", "f1", "dyn"), item("a3", "f1", "resp"), item("b1", "f2", "resp"), item("b2", "f2", "time")]
BANK = {i.metric_name: i for i in ITEMS}
COV = {"a1": {"f1": 0.9, "f2": 0.1}, "a2": {"f1": 0.8, "f2": 0.1}, "a3": {"f1": 0.75, "f2": 0.0}, "b1": {"f1": 0.1, "f2": 0.9}, "b2": {"f1": 0.1, "f2": 0.8}}


def record(f1, f2, exclude=(), hard=(), cov=None):
    names = sorted(BANK)
    sem = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            rel = "identical" if {a, b} in [set(h) for h in hard] else "distinct"
            sem[pair_key(a, b)] = {"redundancy": 0.9 if rel == "identical" else 0.1, "relation": rel, "reason": "r", "hard_conflict": rel == "identical"}
    lin = {m: {"training_overlap_score": 0.9 if m in exclude else 0.1, "overlap_type": "none", "final_decision": "exclude" if m in exclude else "include",
               "exclusion_rules_triggered": ["x"] if m in exclude else []} for m in names}
    return {
        "lineage": {"p": lin},
        "redundancy": {"semantic": sem, "empirical": {"source": "e.json", "pairs": {pair_key(a, b): 0.2 for i, a in enumerate(names) for b in names[i + 1 :]}}},
        "coverage": cov or COV,
        "scenario_assignment": {m: ["s1", "s2"] for m in names},
        "common_exam": {"selection": [{"metric": f1, "facet": "f1", "scenarios": ["s1"]}, {"metric": f2, "facet": "f2", "scenarios": ["s1", "s2"]}]},
        "independent_extension": {"p": {"selection": []}},
    }


def vote(records):
    cons = consensus_judgements(records)
    return majority_vote_common(records, GOAL, ITEMS, cons, 0.7, PLANNERS), cons


def test_majority_vote_and_frequency():
    recs = [record("a1", "b1"), record("a1", "b2"), record("a2", "b1"), record("a1", "b1"), record("a2", "b1")]
    v, _ = vote(recs)
    assert [s["metric"] for s in v["common_exam"]] == ["a1", "b1"]
    assert v["facet_vote_frequency"] == {"f1": 0.6, "f2": 0.8}
    assert v["fallback"] is None and v["tie_breaks"] == {}
    assert v["common_exam"][0]["scenarios"] == ["s1"]  # majority of the runs that picked a1
    assert c_stability(v, ["f1", "f2"]) == pytest.approx(0.7)


def test_tie_broken_by_coverage_then_deterministic():
    recs = [record("a1", "b1"), record("a2", "b1"), record("a3", "b1"), record("a2", "b1"), record("a1", "b1")]
    v, _ = vote(recs)  # a1 vs a2 tied 2:2 -> a1 has higher coverage
    assert v["common_exam"][0]["metric"] == "a1"
    assert v["tie_breaks"]["f1"]["tied"] == ["a1", "a2"]


def test_consensus_lineage_and_fallback_when_vote_violates_hard_rule():
    # a1 excluded for p in 3/5 runs -> consensus exclude -> the voted a1 is infeasible -> fallback to the most-voted feasible exam
    recs = [record("a1", "b1", exclude=("a1",)), record("a1", "b1", exclude=("a1",)), record("a1", "b1", exclude=("a1",)), record("a2", "b1"), record("a2", "b1")]
    v, cons = vote(recs)
    assert cons["lineage"]["p"]["a1"]["final_decision"] == "exclude"
    assert [s["metric"] for s in v["common_exam"]] == ["a2", "b1"]
    assert v["fallback"] is not None and v["facet_vote_frequency"]["f1"] == 0.4


def test_no_feasible_exam_raises():
    recs = [record("a1", "b1", exclude=("a1", "a2", "a3"))] * 3
    with pytest.raises(FrozenExamError):
        vote(recs)


def frozen_goal(records):
    v, cons = vote(records)
    return {"common_exam": v["common_exam"], "facet_vote_frequency": v["facet_vote_frequency"], "bank_sha256": "B",
            "consensus": {k: cons[k] for k in ("coverage", "semantic", "empirical", "scenario_assignment")}}


def test_late_planner_substitute_prefers_distinct_family_and_marks_not_comparable():
    g = frozen_goal([record("a1", "b1")] * 3)
    lin = {m: {"final_decision": "include"} for m in BANK}
    assert substitute_common(g, lin, BANK, 0.7)["not_comparable_facets"] == []
    lin["a1"] = {"final_decision": "exclude"}
    out = substitute_common(g, lin, BANK, 0.7)
    # a2 (dyn) and a3 (resp) both eligible; a3 shares b1's family "resp" -> a2
    assert out["substitutes"] == {"f1": "a2"} and out["not_comparable_facets"] == ["f1"]
    assert out["common_exam"][0] == {"metric": "a2", "facet": "f1", "scenarios": ["s1", "s2"], "reason": out["common_exam"][0]["reason"], "comparable": False, "replaces": "a1"}
    assert out["common_exam"][1]["metric"] == "b1"  # other facet unchanged


def test_late_planner_substitute_respects_hard_conflict_and_may_be_missing():
    g = frozen_goal([record("a1", "b1", hard=(("a2", "b1"), ("a3", "b1")))] * 3)
    lin = {m: {"final_decision": "include"} for m in BANK}
    lin["a1"] = {"final_decision": "exclude"}
    out = substitute_common(g, lin, BANK, 0.7)
    assert out["substitutes"] == {"f1": None} and [c["metric"] for c in out["common_exam"]] == ["b1"]


def test_manifest_hash_detects_tampering(tmp_path):
    core = {"exam_id": "x", "version": "v1", "goals": {"g": {"common_exam": [{"metric": "a1", "facet": "f1", "scenarios": ["s1"]}], "bank_sha256": "B"}}}
    path = tmp_path / "v1.json"
    path.write_text(json.dumps({"sha256": canonical_sha256(core), "core": core}))
    spec = {"planner": "p", "goal": "g", "common_exam": [{"metric": "a1", "facet": "f1", "scenarios": ["s1"]}],
            "frozen_exam": {"manifest": str(path), "sha256": canonical_sha256(core), "not_comparable_facets": []}}
    check_frozen_spec(spec, "B")
    with pytest.raises(FrozenExamError):
        check_frozen_spec(spec, "changed bank")
    with pytest.raises(FrozenExamError):  # a spec that silently swaps a common metric
        check_frozen_spec({**spec, "common_exam": [{"metric": "a2", "facet": "f1", "scenarios": ["s1"]}]}, "B")
    core["goals"]["g"]["common_exam"][0]["metric"] = "a2"
    path.write_text(json.dumps({"sha256": spec["frozen_exam"]["sha256"], "core": core}))
    with pytest.raises(FrozenExamError):
        load_manifest(path)


def test_exam_confidence_multiplies_c_stability():
    spec = {"provenance": {"thresholds": {"facet_coverage": 0.7}}, "coverage_map": {"a1": {"f1": 0.9}, "b1": {"f2": 0.9}},
            "frozen_exam": {"facet_vote_frequency": {"f1": 0.6, "f2": 1.0}}}
    common = [{"metric": "a1", "families": {"s1": {"n_defined": 100}}}, {"metric": "b1", "families": {"s1": {"n_defined": 100}}}]
    c = exam_confidence(spec, common, ["f1", "f2"], ["s1"], {"a1": "geom", "b1": "resp"}, 50)
    assert c["C_stability"] == pytest.approx(0.8) and c["exam_confidence"] == pytest.approx(0.8)
    del spec["frozen_exam"]
    assert exam_confidence(spec, common, ["f1", "f2"], ["s1"], {"a1": "geom", "b1": "resp"}, 50)["C_stability"] is None
