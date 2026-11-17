"""
independent_examiner/stage8_scoring/scorer.py

Stages 10-12 for one (planner, ExamSpecification):

  evidence matrix   X_g^pi = [x_ij]: raw value statistics of metric i on
                    scenario family j (scenes tagged with j that have a
                    defined value) -- raw, BEFORE normalization;
  metric score      mean over the metric's exam families of the mean
                    per-scene normalized value (families weighted equally,
                    so a large family cannot drown the others);
  facet score       mean over common-exam metrics of that facet;
  goal score        GoalScore_g = 100 * (1/K) * sum_i m~_i  (common exam only);
  exam confidence   (Stage 13) C_g = C_facet * C_scenario * C_method [* C_stability], from the
                    common exam only:
                      C_facet    = #facets covered (C(f, m) >= tau_f for some common
                                   metric) / #ALL goal facets (deferred = uncovered)
                      C_scenario = #goal scenario families used by the common exam
                                   with >= min_family_samples defined values (for
                                   at least one common metric using them, this
                                   planner) / #ALL goal scenario families
                      C_method   = #distinct measurement families / #common metrics
                      C_stability (frozen exams, spec v3 only) = mean over active facets
                                   of the voted metric's majority-vote frequency
  C_progress        (IE v2) min(1, progress-gate pass rate / frozen reference pass rate); a planner below
                    flag_below x the reference rate is `progress_limited` and not comparable
  not comparable    (frozen exams) facets whose frozen metric was replaced by a
                    same-facet substitute for a late planner; the goal score uses
                    the substitute but is flagged `comparable: false`

The independent extension is scored the same way but kept separate:
supplementary capability evidence, never part of GoalScore.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from independent_examiner.stage7_freeze.frozen_exam import c_stability
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration


def score_metric(store: EvidenceStore, calib: FrozenCalibration, source: str, goal: str, metric: str, families: List[str]) -> Dict[str, Any]:
    values = store.values(source)[metric]
    per_family = {}
    for fam in families:
        mask = store.family_mask(goal, fam)
        x = values[mask]
        finite = x[np.isfinite(x)]
        entry: Dict[str, Any] = {"n_scenes": int(mask.sum()), "n_defined": int(len(finite))}
        if len(finite):
            norm, basis = calib.normalize(metric, fam, finite)
            entry.update(
                raw_mean=float(finite.mean()),
                raw_median=float(np.median(finite)),
                raw_p10=float(np.percentile(finite, 10)),
                raw_p90=float(np.percentile(finite, 90)),
                normalized_mean=float(norm.mean()),
                reference_basis=basis,
            )
        per_family[fam] = entry
    scored = [e["normalized_mean"] for e in per_family.values() if "normalized_mean" in e]
    return {
        "metric": metric,
        "score": float(np.mean(scored)) if scored else float("nan"),
        "families_scored": int(len(scored)),
        "families": per_family,
    }


def exam_confidence(
    spec: Dict[str, Any],
    common: List[Dict[str, Any]],
    goal_facets: Sequence[str],
    goal_families: Sequence[str],
    measurement_family: Dict[str, str],
    min_family_samples: int,
) -> Dict[str, Any]:
    tau = float(spec["provenance"]["thresholds"]["facet_coverage"])
    if "coverage_map" in spec:  # exam spec v2
        covered = sorted(f for f in goal_facets if any(spec["coverage_map"][r["metric"]].get(f, 0.0) >= tau for r in common))
    else:  # v1: only the boolean per-facet coverage is recorded
        covered = sorted(f for f, v in spec["coverage"].items() if v is True)
    used = sorted(
        fam
        for fam in goal_families
        if any(fam in r["families"] and r["families"][fam]["n_defined"] >= min_family_samples for r in common)
    )
    methods = sorted({measurement_family[r["metric"]] for r in common})
    c_facet = len(covered) / len(goal_facets)
    c_scen = len(used) / len(goal_families)
    c_method = len(methods) / len(common)
    c_stab = c_stability(spec["frozen_exam"], list(spec["frozen_exam"]["facet_vote_frequency"])) if "frozen_exam" in spec else None
    return {
        "exam_confidence": c_facet * c_scen * c_method * (c_stab if c_stab is not None else 1.0),
        "C_facet": c_facet,
        "C_scenario": c_scen,
        "C_method": c_method,
        "C_stability": c_stab,
        "covered_facets": covered,
        "uncovered_facets": sorted(set(goal_facets) - set(covered)),
        "scenario_families_with_evidence": used,
        "scenario_families_missing": sorted(set(goal_families) - set(used)),
        "measurement_families": methods,
        "min_family_samples": min_family_samples,
        "tau_f": tau,
    }


def score_exam(
    store: EvidenceStore,
    calib: FrozenCalibration,
    spec: Dict[str, Any],
    goal_facets: Sequence[str],
    goal_families: Sequence[str],
    measurement_family: Dict[str, str],
) -> Dict[str, Any]:
    goal, source = spec["goal"], spec["planner"]

    def run(items):
        out = []
        for it in items:
            r = score_metric(store, calib, source, goal, it["metric"], it["scenarios"])
            r["facet"] = it["facet"]
            if r["families_scored"] == 0:
                raise RuntimeError(f"{source}/{goal}: metric {it['metric']} has no defined value in any exam family {it['scenarios']}")
            out.append(r)
        return out

    common = run(spec["common_exam"])
    extension = run(spec["independent_extension"])
    facet_scores: Dict[str, Any] = {}
    for facet, status in spec["coverage"].items():
        if status == "deferred":
            facet_scores[facet] = "deferred"
            continue
        vals = [r["score"] for r in common if r["facet"] == facet]
        facet_scores[facet] = 100.0 * float(np.mean(vals)) if vals else None
    not_comparable = spec.get("frozen_exam", {}).get("not_comparable_facets", [])
    conf = exam_confidence(spec, common, goal_facets, goal_families, measurement_family, calib.min_family_samples)
    progress = None
    gate = calib.data.get("progress_gate")
    if gate is not None:  # IE v2: abstaining on unfinished scenes must not pay off
        rate = store.pass_rate(source)
        c_prog = min(1.0, rate / gate["reference_pass_rate"])
        progress = {"pass_rate": rate, "reference_pass_rate": gate["reference_pass_rate"], "C_progress": c_prog,
                    "progress_limited": bool(rate < gate["flag_below"] * gate["reference_pass_rate"])}
        conf["C_progress"] = c_prog
        conf["exam_confidence"] *= c_prog
    return {
        "goal": goal,
        "planner": source,
        "goal_score": 100.0 * float(np.mean([r["score"] for r in common])),
        "comparable": not not_comparable and not (progress or {}).get("progress_limited", False),
        "not_comparable_facets": not_comparable,
        "progress_gate": progress,
        "facet_scores": facet_scores,
        "common_exam": common,
        "independent_extension": extension,
        "calibration_id": calib.calibration_id,
        "exam_confidence": conf,
        "redundancy": _common_redundancy(spec),
    }


def _common_redundancy(spec: Dict[str, Any]):
    """Semantic + empirical redundancy among the COMMON metrics (exam spec v2 only)."""
    if "redundancy" not in spec:
        return None
    names = sorted(it["metric"] for it in spec["common_exam"])
    keys = [f"{a}|{b}" for i, a in enumerate(names) for b in names[i + 1 :]]
    red = spec["redundancy"]
    return {
        "semantic": {k: red["semantic"][k] for k in keys},
        "empirical": {k: red["empirical"].get(k) for k in keys} if red.get("empirical") else {},
        "empirical_source": red.get("empirical_source"),
    }


def diagnostics(store: EvidenceStore, source: str) -> Dict[str, Dict[str, float]]:
    """planner_raw comfort values and plan_execution_discrepancy, all scenes (diagnostic only)."""
    vals = store.values(source)
    out = {}
    for col, v in vals.items():
        if col.startswith("raw__") or col.startswith("exec_"):
            f = v[np.isfinite(v)]
            out[col] = {"mean": float(f.mean()) if len(f) else float("nan"), "median": float(np.median(f)) if len(f) else float("nan"), "n": int(len(f))}
    return out
