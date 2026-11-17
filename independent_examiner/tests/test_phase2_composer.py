"""Phase-2 composer / scorer rules: semantic hard rule, empirical soft audit, exam confidence.

Run:  PYTHONPATH=. python -m pytest goal_exam/tests -q
"""

from __future__ import annotations

import pytest

from independent_examiner.stage6_exam_composition.exam_composer import check_common_rules, empirical_audit, feasible_common_exams
from independent_examiner.stage6_exam_composition.schema import SchemaError, pair_key, validate_redundancy
from independent_examiner.stage8_scoring.scorer import exam_confidence
from independent_examiner.registry import EvidenceItem, GoalSpec

GOAL = GoalSpec("g", "", ["f1", "f2"], {}, {})


def item(name, facet, family):
    return EvidenceItem(name, "g", facet, "higher_is_better", family, name, ["s1"], "implemented")


# a1, a2 cover f1 (different families); b1 covers f2 and ALSO f1 (so a*-b1 pairs share facet f1)
ITEMS = [item("a1", "f1", "geom"), item("a2", "f1", "dyn"), item("b1", "f2", "geom"), item("b2", "f2", "resp")]
COVERAGE = {
    "a1": {"f1": 1.0, "f2": 0.1},
    "a2": {"f1": 0.9, "f2": 0.1},
    "b1": {"f1": 0.8, "f2": 1.0},
    "b2": {"f1": 0.1, "f2": 0.9},
}


def semantic(hard_pairs=()):
    out = {}
    names = [i.metric_name for i in ITEMS]
    for a in names:
        for b in names:
            if a < b:
                rel = "deterministic_transformation" if {a, b} in [set(p) for p in hard_pairs] else "distinct"
                out[pair_key(a, b)] = {"redundancy": 0.9 if rel != "distinct" else 0.1, "relation": rel, "reason": "x"}
    return out


def sel(*names):
    facet = {i.metric_name: i.facet for i in ITEMS}
    return [{"metric": n, "facet": facet[n], "scenarios": ["s1"], "reason": "x"} for n in names]


def test_validate_redundancy_requires_every_pair_once():
    obj = {"goal": "g", "pairs": [{"metric_a": "x", "metric_b": "y", "redundancy": 0.5, "relation": "distinct", "reason": "r"}]}
    assert set(validate_redundancy(obj, "g", {"x", "y"})) == {"x|y"}
    with pytest.raises(SchemaError, match="missing pairs"):
        validate_redundancy(obj, "g", {"x", "y", "z"})
    bad = {"goal": "g", "pairs": obj["pairs"] * 2}
    with pytest.raises(SchemaError, match="twice"):
        validate_redundancy(bad, "g", {"x", "y"})
    invented = {"goal": "g", "pairs": [dict(obj["pairs"][0], relation="similar")]}
    with pytest.raises(SchemaError, match="relation"):
        validate_redundancy(invented, "g", {"x", "y"})


def test_semantic_hard_conflict_rejected_and_shapes_feasibility():
    sem = semantic(hard_pairs=[("a1", "b2")])
    with pytest.raises(SchemaError, match="near-\\)identical"):
        check_common_rules(sel("a1", "b2"), GOAL, ITEMS, COVERAGE, 0.7, sem)
    feasible = {tuple(c.metric_name for c in combo) for combo in feasible_common_exams(GOAL, ITEMS, COVERAGE, 0.7, sem)}
    assert ("a1", "b2") not in feasible and ("a2", "b2") in feasible


def test_family_diversity_judged_on_semantically_feasible_exams():
    # a1+b1 repeat family "geom"; distinct-family exams (a1,b2),(a2,b1),(a2,b2) exist -> rejected
    with pytest.raises(SchemaError, match="repeats a measurement family"):
        check_common_rules(sel("a1", "b1"), GOAL, ITEMS, COVERAGE, 0.7, semantic())
    # if every distinct-family exam is a hard conflict, repeating the family is allowed
    sem = semantic(hard_pairs=[("a1", "b2"), ("a2", "b1"), ("a2", "b2")])
    check_common_rules(sel("a1", "b1"), GOAL, ITEMS, COVERAGE, 0.7, sem)


def test_empirical_audit_is_soft_and_respects_priority():
    sem = semantic()
    emp = {"source": "x.json", "pairs": {pair_key("a2", "b1"): 0.95, pair_key("a1", "b1"): 0.2}}
    # (a2, b1): both cover f1 -> penalty 0.95; (a1|a2, b2) share no facet -> penalty 0
    audit = empirical_audit(sel("a2", "b1"), GOAL, ITEMS, COVERAGE, 0.7, sem, emp)
    assert audit["chosen_penalty"] == pytest.approx(0.95)
    assert audit["best_feasible_penalty_same_priority_level"] == pytest.approx(0.0)
    assert not audit["chosen_is_empirically_optimal"]
    # still a VALID exam: empirical redundancy never rejects
    check_common_rules(sel("a2", "b1"), GOAL, ITEMS, COVERAGE, 0.7, sem)
    assert empirical_audit(sel("a1", "b2"), GOAL, ITEMS, COVERAGE, 0.7, sem, emp)["chosen_is_empirically_optimal"]
    assert empirical_audit(sel("a1", "b2"), GOAL, ITEMS, COVERAGE, 0.7, sem, {"source": None, "pairs": {}})["status"] == "no_empirical_redundancy_supplied"


def test_exam_confidence_components():
    spec = {
        "provenance": {"thresholds": {"facet_coverage": 0.7}},
        "coverage": {"f1": True, "f2": True, "f3": "deferred"},
        "coverage_map": {"a1": {"f1": 1.0, "f2": 0.1}, "b1": {"f1": 0.8, "f2": 1.0}},
    }
    common = [
        {"metric": "a1", "families": {"s1": {"n_defined": 100}, "s2": {"n_defined": 10}}},
        {"metric": "b1", "families": {"s1": {"n_defined": 60}}},
    ]
    c = exam_confidence(spec, common, ["f1", "f2", "f3"], ["s1", "s2", "s3", "s4"], {"a1": "geom", "b1": "geom"}, 50)
    assert c["C_facet"] == pytest.approx(2 / 3)  # deferred f3 counts as uncovered
    assert c["C_scenario"] == pytest.approx(1 / 4)  # s2 has too few defined values; s3, s4 unused
    assert c["C_method"] == pytest.approx(1 / 2)
    assert c["exam_confidence"] == pytest.approx(2 / 3 * 1 / 4 * 1 / 2)


def test_selection_stability_analyzer():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("stab", Path(__file__).resolve().parents[1] / "stage9_exam_quality" / "analyze_selection_stability.py")
    stab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stab)

    def rec(common, ext, decision, cov, hard):
        return {
            "tau_f": 0.7,
            "common_exam": {"selection": [{"metric": m, "facet": f} for m, f in common]},
            "independent_extension": {"p": {"selection": [{"metric": m} for m in ext]}},
            "lineage": {"p": {"a1": {"final_decision": decision}}},
            "redundancy": {"semantic": {"a1|b1": {"hard_conflict": hard, "redundancy": 0.5}}},
            "coverage": {"a1": {"f1": cov}},
            "scenario_assignment": {"a1": ["s1"]},
        }

    runs = [
        rec([("a1", "f1"), ("b1", "f2")], ["x"], "include", 0.8, False),
        rec([("a1", "f1"), ("b1", "f2")], ["x"], "include", 0.8, False),
        rec([("a2", "f1"), ("b1", "f2")], [], "exclude", 0.6, True),
    ]
    g = stab.analyze_goal(runs)
    c = g["common_exam"]
    assert c["modal_exam"] == ["a1", "b1"] and c["modal_frequency"] == pytest.approx(2 / 3)
    assert c["exact_agreement_rate"] == pytest.approx(1 / 3)
    assert c["mean_pairwise_jaccard"] == pytest.approx((1 + 1 / 3 + 1 / 3) / 3)
    assert c["per_facet"]["f2"]["frequency"] == 1.0
    assert g["lineage"]["mean_decision_agreement"] == pytest.approx(2 / 3)
    assert g["redundancy"]["mean_hard_conflict_agreement"] == pytest.approx(2 / 3)
    assert g["coverage"]["per_item"]["a1/f1"]["above_tau_agreement"] == pytest.approx(2 / 3)
    assert g["independent_extension"]["p"]["mean_pairwise_jaccard"] == pytest.approx(1 / 3)
