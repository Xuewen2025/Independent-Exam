"""
independent_examiner/stage9_exam_quality/exam_quality.py

Stage 19 exam-level criteria. Each exam (a common-exam selection, from any
method) is judged with ONE fixed set of reference judgements so that
methods are compared on equal terms:

  training_overlap      mean over selected metrics of the max (over the
                        common-exam planners) reference training_overlap_score;
                        + direct_overlap_metrics: selected metrics the reference
                        lineage EXCLUDES for some planner
  metric_redundancy     mean pairwise R_semantic, number of semantic hard-conflict
                        pairs, mean pairwise R_empirical (reported separately)
  facet_coverage        C_facet = #goal facets with C(f, m) >= tau_f for a
                        selected metric / #goal facets
  scenario_coverage     #distinct scenario families used / #goal families
  planner_discrimination
                        goal scores of the ranked planners on the evaluation
                        scenes; spread = max - min; separable_pair_rate = share
                        of planner pairs whose paired scene-bootstrap CI of the
                        score difference excludes 0
"""

from __future__ import annotations

import itertools
import warnings
from typing import Any, Dict, List, Sequence

import numpy as np

from independent_examiner.stage6_exam_composition.schema import HARD_REDUNDANCY_RELATIONS, pair_key
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration


def static_criteria(exam: List[Dict[str, Any]], goal_facets: Sequence[str], goal_families: Sequence[str], judge: Dict[str, Any], tau: float) -> Dict[str, Any]:
    names = [it["metric"] for it in exam]
    lineage, coverage, semantic, empirical = judge["lineage"], judge["coverage"], judge["semantic"], judge["empirical"]
    overlap = [max(lineage[p][m]["training_overlap_score"] for p in lineage) for m in names]
    direct = sorted(m for m in names if any(lineage[p][m]["final_decision"] == "exclude" for p in lineage))
    pairs = list(itertools.combinations(sorted(names), 2))
    sem = [semantic[pair_key(a, b)]["redundancy"] for a, b in pairs]
    hard = [(a, b) for a, b in pairs if semantic[pair_key(a, b)]["relation"] in HARD_REDUNDANCY_RELATIONS]
    emp = [empirical["pairs"].get(pair_key(a, b)) for a, b in pairs] if empirical.get("source") else []
    emp = [e for e in emp if e is not None]
    covered = [f for f in goal_facets if any(coverage[m].get(f, 0.0) >= tau for m in names)]
    used = sorted({fam for it in exam for fam in it["scenarios"]})
    return {
        "metrics": names,
        "training_overlap_mean": float(np.mean(overlap)),
        "direct_overlap_metrics": direct,
        "semantic_redundancy_mean": float(np.mean(sem)) if sem else 0.0,
        "semantic_hard_conflict_pairs": [list(h) for h in hard],
        "empirical_redundancy_mean": float(np.mean(emp)) if emp else None,
        "facet_coverage": len(covered) / len(goal_facets),
        "uncovered_facets": sorted(set(goal_facets) - set(covered)),
        "scenario_coverage": len(set(used) & set(goal_families)) / len(goal_families),
    }


def _per_scene_normalized(store: EvidenceStore, calib: FrozenCalibration, source: str, goal: str, metric: str, family: str) -> np.ndarray:
    """(N,) normalized value per evaluation scene; NaN outside the family or where undefined."""
    raw = store.values(source)[metric]
    out = np.full(len(store.tokens), np.nan)
    mask = store.family_mask(goal, family) & np.isfinite(raw)
    if mask.any():
        out[mask], _ = calib.normalize(metric, family, raw[mask])
    return out


def _goal_score(cells: List[np.ndarray], metric_of_cell: List[int], idx: np.ndarray) -> np.ndarray:
    """Goal score (0..100) for each bootstrap row of `idx` (B, N); families weighted equally within a metric."""
    per_metric: Dict[int, List[np.ndarray]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # empty family in a resample -> NaN, skipped like in scorer.py
        for cell, m in zip(cells, metric_of_cell):
            per_metric.setdefault(m, []).append(np.nanmean(cell[idx], axis=1))
        metric_scores = [np.nanmean(np.stack(v, axis=0), axis=0) for v in per_metric.values()]
        return 100.0 * np.nanmean(np.stack(metric_scores, axis=0), axis=0)


def discrimination(
    store: EvidenceStore,
    calib: FrozenCalibration,
    goal: str,
    exam: List[Dict[str, Any]],
    planners: Sequence[str],
    bootstrap: int,
    seed: int,
    level: float,
) -> Dict[str, Any]:
    cells: Dict[str, List[np.ndarray]] = {p: [] for p in planners}
    metric_of_cell: List[int] = []
    for mi, it in enumerate(exam):
        for fam in it["scenarios"]:
            for p in planners:
                cells[p].append(_per_scene_normalized(store, calib, p, goal, it["metric"], fam))
            metric_of_cell.append(mi)
    n = len(store.tokens)
    full = np.arange(n)[None, :]
    scores = {p: float(_goal_score(cells[p], metric_of_cell, full)[0]) for p in planners}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(bootstrap, n))
    boot = {p: _goal_score(cells[p], metric_of_cell, idx) for p in planners}
    alpha = (1.0 - level) / 2.0
    pairs = {}
    for a, b in itertools.combinations(planners, 2):
        d = boot[a] - boot[b]
        d = d[np.isfinite(d)]
        lo, hi = np.quantile(d, [alpha, 1.0 - alpha])
        pairs[f"{a} vs {b}"] = {"diff": scores[a] - scores[b], "ci": [float(lo), float(hi)], "separable": bool(lo > 0 or hi < 0)}
    vals = list(scores.values())
    return {
        "goal_scores": scores,
        "spread": float(max(vals) - min(vals)),
        "separable_pair_rate": float(np.mean([v["separable"] for v in pairs.values()])),
        "pairs": pairs,
        "bootstrap_samples": bootstrap,
        "confidence_level": level,
    }
