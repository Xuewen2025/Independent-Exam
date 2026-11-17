"""
case1_navsim/benchmark/general_eval_runner.py

Implements the `general_eval` module: the conventional, official-NAVSIM
PDM Score evaluation that happens, unmodified, before any Stage II
(strength) or Stage III (weakness) analysis (idea.tex, "Stage I: General
Evaluation"). This module is intentionally independent from goal_exam/
and weakness_exam/ -- it only depends on planner/, planners/, and
general_eval/{navsim_pdm_runner,pdms}.py.

Per-planner outputs (paths are the caller's responsibility, see
case1_navsim/benchmark/run_general_eval.py):
    per_scene.csv    -- one GeneralEvalRecord per evaluated scene
    summary.json     -- aggregate statistics + component failure rates
    metadata.json     -- reproducibility metadata for this experiment

Cross-planner outputs:
    comparison.csv    -- one row per planner, same stats as summary.json
    sanity_report.json -- soft checks (see general_eval/sanity_checks.py)

IMPORTANT (environment): imports `navsim` (via general_eval.pdms /
navsim_pdm_runner); run inside the `navsim` conda environment.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from case1_navsim.benchmark import sanity_checks
from case1_navsim.benchmark.pdms import PDMSEvaluator
from case1_navsim.benchmark.records import GeneralEvalRecord, ReproducibilityMetadata
from case1_navsim.planners.planner_interface import PlannerInterface

RANDOM_SEED = 0

# Components for which a binary "did this component fail" rate is
# meaningful: all are official {0,1}-or-{0,0.5,1} discrete values with
# 1.0 meaning "fully compliant". `ego_progress` is a continuous ratio in
# [0, 1] with no official pass/fail threshold, so it is deliberately
# excluded (project instruction: "only compute component failure rates
# where the official component semantics make this meaningful").
FAILURE_RATE_COMPONENTS = {
    "collision_failure_rate": "no_collision",
    "dac_failure_rate": "drivable_area_compliance",
    "ttc_failure_rate": "time_to_collision",
    "comfort_failure_rate": "comfort",
}
# Uniform rule across all four components: value < 1.0 (not fully
# compliant) counts as a failure. For `no_collision` specifically, this
# means BOTH an at-fault collision (0.0) and a not-at-fault collision
# (0.5) count toward `collision_failure_rate` -- i.e. "a collision of
# any kind occurred" rather than "the ego was at fault". See README.
FAILURE_THRESHOLD = 1.0


def set_random_seed(seed: int = RANDOM_SEED) -> None:
    """Fix the random seed before planner construction/evaluation.

    The three registered baselines (constant_velocity, ego_status_mlp,
    transfuser) are deterministic at inference time (eval-mode forward
    pass, no dropout/sampling), so this has no effect on their outputs
    today; it is set and recorded here for forward-compatibility with
    future, possibly stochastic planners, and so every experiment's
    metadata.json always has a concrete seed value rather than "N/A".
    """
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_planner(
    planner_name: str,
    planner: PlannerInterface,
    navsim_log_path: Path,
    sensor_blobs_path: Path,
    metric_cache_path: Path,
    scene_filter,
    checkpoint_path: Optional[Path] = None,
):
    """Run the OFFICIAL PDMSEvaluator for `planner` and return
    `(records, benchmark_score)`.

    This is the single scoring code path shared by every planner and by
    Step 2's `case1_navsim/benchmark/run_general_eval.py --planner all` comparison --
    `general_eval_runner` only adds structured-record/report generation
    on top, it never rescales or recomputes anything the evaluator
    already returned.
    """
    evaluator = PDMSEvaluator(
        navsim_log_path=navsim_log_path,
        sensor_blobs_path=sensor_blobs_path,
        metric_cache_path=metric_cache_path,
        scene_filter=scene_filter,
        checkpoint_path=checkpoint_path,
    )
    score = evaluator.evaluate(planner)

    records: List[GeneralEvalRecord] = []
    for token, full in score.metadata["full_results"].items():
        records.append(
            GeneralEvalRecord(
                scene_token=token,
                planner_name=planner_name,
                pdms=float(full["score"]),
                no_collision=float(full["no_at_fault_collisions"]),
                drivable_area_compliance=float(full["drivable_area_compliance"]),
                time_to_collision=float(full["time_to_collision_within_bound"]),
                ego_progress=float(full["ego_progress"]),
                comfort=float(full["comfort"]),
                log_name=full.get("log_name"),
                timestamp=full.get("timestamp"),
            )
        )
    records.sort(key=lambda r: r.scene_token)
    return records, score


def _percentile(values: List[float], pct: float) -> float:
    """Linear-interpolation percentile (numpy-`'linear'`-compatible),
    implemented without a numpy dependency in this module.
    """
    if not values:
        return float("nan")
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    k = (len(values) - 1) * (pct / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return values[int(k)]
    return values[f] + (values[c] - values[f]) * (k - f)


def compute_summary(records: List[GeneralEvalRecord]) -> Dict[str, Any]:
    """Compute summary.json contents for one planner's records."""
    pdms_values = [r.pdms for r in records]
    summary: Dict[str, Any] = {
        "number_of_scenes": len(records),
        "mean_pdms": statistics.fmean(pdms_values) if pdms_values else float("nan"),
        "median_pdms": statistics.median(pdms_values) if pdms_values else float("nan"),
        "std_pdms": statistics.pstdev(pdms_values) if len(pdms_values) > 1 else 0.0,
        "p10_pdms": _percentile(pdms_values, 10),
        "p25_pdms": _percentile(pdms_values, 25),
        "p75_pdms": _percentile(pdms_values, 75),
        "p90_pdms": _percentile(pdms_values, 90),
        "mean_nc": statistics.fmean(r.no_collision for r in records) if records else float("nan"),
        "mean_dac": statistics.fmean(r.drivable_area_compliance for r in records) if records else float("nan"),
        "mean_ttc": statistics.fmean(r.time_to_collision for r in records) if records else float("nan"),
        "mean_ep": statistics.fmean(r.ego_progress for r in records) if records else float("nan"),
        "mean_comfort": statistics.fmean(r.comfort for r in records) if records else float("nan"),
    }
    for rate_name, field_name in FAILURE_RATE_COMPONENTS.items():
        values = [getattr(r, field_name) for r in records]
        summary[rate_name] = (
            sum(1 for v in values if v < FAILURE_THRESHOLD) / len(values) if values else float("nan")
        )
    return summary


def _git_info(devkit_root: Path) -> Dict[str, Optional[str]]:
    def _run(args: List[str]) -> Optional[str]:
        try:
            return subprocess.check_output(args, cwd=str(devkit_root), stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None

    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "tag": _run(["git", "describe", "--tags", "--exact-match"]) or _run(["git", "describe", "--tags"]),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_reproducibility_metadata(
    planner_name: str,
    planner: PlannerInterface,
    devkit_root: Path,
    checkpoint_entry: Optional[Dict[str, Any]],
    evaluation_split: str,
    scene_filter_log_names: List[str],
    number_of_scenes: int,
    seed: int,
) -> ReproducibilityMetadata:
    """Assemble everything needed to reproduce this one experiment
    (requirement: "for every experiment save: NAVSIM git commit/tag,
    planner class, checkpoint path, checkpoint identifier/hash,
    evaluation split, number of scenes, random seed, date, command used").
    """
    git = _git_info(devkit_root)

    checkpoint_path = checkpoint_entry["path"] if checkpoint_entry else None
    checkpoint_sha256 = None
    sha_matches = None
    if checkpoint_path and Path(checkpoint_path).is_file():
        checkpoint_sha256 = _sha256_file(Path(checkpoint_path))
        registry_sha256 = (checkpoint_entry or {}).get("sha256")
        if registry_sha256:
            sha_matches = checkpoint_sha256 == registry_sha256

    return ReproducibilityMetadata(
        navsim_git_commit=git["commit"],
        navsim_git_tag=git["tag"],
        planner_name=planner_name,
        planner_class=f"{type(planner.navsim_agent).__module__}.{type(planner.navsim_agent).__qualname__}",
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_sha256_matches_registry=sha_matches,
        evaluation_split=evaluation_split,
        scene_filter_log_names=list(scene_filter_log_names),
        number_of_scenes=number_of_scenes,
        random_seed=seed,
        date_utc=datetime.now(timezone.utc).isoformat(),
        command=" ".join(sys.argv),
    )


def save_per_scene_csv(records: List[GeneralEvalRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=GeneralEvalRecord.csv_fieldnames())
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_csv_row())


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)


def save_comparison_csv(planner_summaries: Dict[str, Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["planner_name"] + list(next(iter(planner_summaries.values())).keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for planner_name, summary in planner_summaries.items():
            writer.writerow({"planner_name": planner_name, **summary})


def run_per_planner_sanity_checks(
    planner_name: str,
    records: List[GeneralEvalRecord],
    score: Any,
    csv_path: Path,
    summary: Dict[str, Any],
) -> List[str]:
    """Sanity checks that apply to a single planner's results in
    isolation (duplicate tokens, component-value validity, mean-PDMS
    cross-checks, no-custom-metric guard). Always run -- for both
    single-planner and `--planner all` invocations.
    """
    issues: List[str] = []
    issues += sanity_checks.check_no_duplicate_tokens(records)
    issues += sanity_checks.check_component_value_validity(records)
    issues += sanity_checks.check_mean_pdms_matches_official_aggregation(records, score.overall, planner_name)
    issues += sanity_checks.check_mean_pdms_matches_csv_on_disk(csv_path, summary["mean_pdms"], planner_name)
    issues += sanity_checks.check_no_custom_metric_in_pdms(records, score.metadata["full_results"])
    return issues


def run_full_sanity_report(
    per_planner_records: Dict[str, List[GeneralEvalRecord]],
    per_planner_scores: Dict[str, Any],
    per_planner_csv_paths: Dict[str, Path],
    per_planner_summaries: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Run every sanity check (per-planner + cross-planner; soft: issues
    are collected, never raised) and return the full top-level
    `sanity_report.json` contents (only produced for `--planner all`).
    """
    report: Dict[str, Any] = {"passed": True, "per_planner": {}, "cross_planner": []}

    for name, records in per_planner_records.items():
        issues = run_per_planner_sanity_checks(
            name, records, per_planner_scores[name], per_planner_csv_paths[name], per_planner_summaries[name]
        )
        report["per_planner"][name] = issues
        if issues:
            report["passed"] = False

    token_sets = {name: [r.scene_token for r in records] for name, records in per_planner_records.items()}
    cross_issues = sanity_checks.check_same_tokens_across_planners(token_sets)
    report["cross_planner"] = cross_issues
    if cross_issues:
        report["passed"] = False

    return report
