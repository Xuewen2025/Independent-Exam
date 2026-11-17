"""
case1_navsim/benchmark/sanity_checks.py

Soft sanity checks for the general_eval module's output (requirement:
"Sanity checks" -- verify, but never abort the run on failure; collect
issues into a report instead). This is deliberately different from
`general_eval/planner_validation.py`, whose checks are hard asserts used
mid-evaluation (Step 2's cross-planner validation) to fail fast before
producing any output at all.

Every `check_*` function here returns a `List[str]` of human-readable
issue descriptions (empty list = check passed). The caller
(`general_eval/general_eval_runner.py`) assembles these into
`case1_navsim/results/quantitative/general_eval/sanity_report.json`.
"""

from __future__ import annotations

import math
import statistics
from typing import Dict, List

from case1_navsim.benchmark.records import GeneralEvalRecord

# Official, valid value sets/ranges (docs/metrics.md) -- used ONLY to
# sanity-check already-computed official values, never to compute or
# alter PDMS itself (requirement: "no custom metric affects PDMS").
DISCRETE_VALID_VALUES = {
    "no_collision": {0.0, 0.5, 1.0},
    "drivable_area_compliance": {0.0, 1.0},
    "time_to_collision": {0.0, 1.0},
    "comfort": {0.0, 1.0},
}
CONTINUOUS_VALID_RANGES = {
    "ego_progress": (0.0, 1.0),
    "pdms": (0.0, 1.0),
}
_TOLERANCE = 1e-6


def check_no_duplicate_tokens(records: List[GeneralEvalRecord]) -> List[str]:
    """Sanity check: no duplicate scene tokens within one planner's records."""
    tokens = [r.scene_token for r in records]
    if len(tokens) == len(set(tokens)):
        return []
    seen, dupes = set(), set()
    for t in tokens:
        if t in seen:
            dupes.add(t)
        seen.add(t)
    return [f"Duplicate scene tokens found: {sorted(dupes)}"]


def check_same_tokens_across_planners(token_sets: Dict[str, List[str]]) -> List[str]:
    """Sanity check: every planner was evaluated on exactly the same scenes."""
    names = list(token_sets.keys())
    if len(names) < 2:
        return []
    issues = []
    sets = {name: set(tokens) for name, tokens in token_sets.items()}
    reference_name, reference = names[0], sets[names[0]]
    for name in names[1:]:
        if sets[name] != reference:
            missing = sorted(reference - sets[name])
            extra = sorted(sets[name] - reference)
            issues.append(
                f"Token set mismatch between '{reference_name}' ({len(reference)} tokens) and "
                f"'{name}' ({len(sets[name])} tokens): missing={missing}, extra={extra}"
            )
    return issues


def check_component_value_validity(records: List[GeneralEvalRecord]) -> List[str]:
    """Sanity check: every official component value is finite and within
    its official valid set/range (per docs/metrics.md).
    """
    issues = []
    for r in records:
        for field_name, valid_values in DISCRETE_VALID_VALUES.items():
            value = getattr(r, field_name)
            if not math.isfinite(value):
                issues.append(f"[{r.planner_name}/{r.scene_token}] {field_name}={value} is not finite")
            elif not any(abs(value - v) < _TOLERANCE for v in valid_values):
                issues.append(
                    f"[{r.planner_name}/{r.scene_token}] {field_name}={value} "
                    f"not in official valid set {sorted(valid_values)}"
                )
        for field_name, (lo, hi) in CONTINUOUS_VALID_RANGES.items():
            value = getattr(r, field_name)
            if not math.isfinite(value):
                issues.append(f"[{r.planner_name}/{r.scene_token}] {field_name}={value} is not finite")
            elif not (lo - _TOLERANCE <= value <= hi + _TOLERANCE):
                issues.append(
                    f"[{r.planner_name}/{r.scene_token}] {field_name}={value} outside official range [{lo}, {hi}]"
                )
    return issues


def check_mean_pdms_matches_official_aggregation(
    records: List[GeneralEvalRecord],
    official_overall: float,
    planner_name: str,
) -> List[str]:
    """Sanity check: the mean PDMS recomputed from the saved per-scene
    records agrees with directly aggregating the official NAVSIM
    evaluator output (`general_eval.pdms.PDMSEvaluator`'s
    `BenchmarkScore.overall`, itself a plain mean of official
    `PDMResults.score` values).
    """
    if not records:
        return [f"[{planner_name}] no records to check mean PDMS against."]
    recomputed = statistics.fmean(r.pdms for r in records)
    if abs(recomputed - official_overall) > 1e-9:
        return [
            f"[{planner_name}] mean PDMS recomputed from per-scene records ({recomputed}) "
            f"!= official BenchmarkScore.overall ({official_overall})"
        ]
    return []


def check_mean_pdms_matches_csv_on_disk(csv_path, expected_mean: float, planner_name: str) -> List[str]:
    """Sanity check (end-to-end, I/O-inclusive): re-reading the just-written
    `per_scene.csv` and recomputing the mean PDMS from it matches
    `expected_mean` (summary.json's `mean_pdms`). Guards against
    serialization/precision bugs between the in-memory records and the
    file actually written to disk.
    """
    import csv

    with open(csv_path, "r", newline="") as f:
        values = [float(row["pdms"]) for row in csv.DictReader(f)]
    if not values:
        return [f"[{planner_name}] per_scene.csv at {csv_path} has no rows."]
    recomputed = statistics.fmean(values)
    if abs(recomputed - expected_mean) > 1e-9:
        return [
            f"[{planner_name}] mean PDMS recomputed from {csv_path} ({recomputed}) "
            f"!= summary.json mean_pdms ({expected_mean})"
        ]
    return []


def check_no_custom_metric_in_pdms(
    records: List[GeneralEvalRecord],
    full_results: Dict[str, Dict[str, float]],
) -> List[str]:
    """Sanity check: `record.pdms` is exactly the official per-token
    `PDMResults.score` captured in `general_eval.pdms.PDMSEvaluator`'s
    `full_results` -- i.e. no custom metric or recomputation has touched
    PDMS between the official scorer and this record.
    """
    issues = []
    for r in records:
        official_score = full_results.get(r.scene_token, {}).get("score")
        if official_score is None:
            issues.append(
                f"[{r.planner_name}/{r.scene_token}] no official full_results entry to cross-check PDMS against"
            )
        elif abs(official_score - r.pdms) > 1e-9:
            issues.append(
                f"[{r.planner_name}/{r.scene_token}] record.pdms={r.pdms} "
                f"!= official PDMResults.score={official_score}"
            )
    return issues
