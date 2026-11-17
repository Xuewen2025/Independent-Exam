"""
case1_navsim/benchmark/run_general_eval.py

Stage I General Evaluation CLI (idea.tex "Stage I") / Step 3's
`general_eval` module, now with Step 4's `--split {debug,navtest}`
switch: computes the OFFICIAL NAVSIM v1.1 PDM Score for a selected
planner (or all registered planners) on either the small, fixed debug
subset or the standing `general_eval` scene set, saves structured
per-scene records + summary statistics + reproducibility metadata, and
(for `--planner all`) a cross-planner comparison table and sanity
report.

The SAME evaluation code path (`general_eval.general_eval_runner` ->
`general_eval.pdms.PDMSEvaluator` -> `general_eval.navsim_pdm_runner`,
backed by the official, unmodified NAVSIM scorer) is used for every
planner and every split; only the scene filter/cache path/output
directory differ (see `resolve_split` below).

What `--split navtest` means TODAY (see README, "Deterministic debug
subset" -> "What `--split navtest` means today" for the full rationale):
it uses the `general_eval` scene set from Step 3 -- 630 cached navtest
scenes across 10 logs with full sensor coverage -- NOT the true, full
navtest split (136 logs / 12146 scenes), which is not yet resourced
(would need the full 217GB sensor download; see
case1_navsim/dataset/navsim_v1_1.yaml -> full_navtest_todo). This is a deliberate,
documented scope decision, not an oversight.

Usage:
    source case1_navsim/dataset/setup_navsim_env.sh
    cd /home/ubuntu/evaluation
    PY=/home/ubuntu/miniconda3/envs/navsim/bin/python

    PYTHONPATH=. $PY case1_navsim/benchmark/run_general_eval.py --planner ego_status_mlp --split debug
    PYTHONPATH=. $PY case1_navsim/benchmark/run_general_eval.py --planner ego_status_mlp --split navtest
    PYTHONPATH=. $PY case1_navsim/benchmark/run_general_eval.py --planner all --split debug

Outputs:
    case1_navsim/results/quantitative/general_eval/<planner>/...         (--split navtest)
    case1_navsim/results/quantitative/general_eval_debug/<planner>/...   (--split debug; physically
                                                 separate directory so a
                                                 debug run can never be
                                                 mistaken for a reportable
                                                 benchmark result)

(Must run under the `navsim` conda environment -- see
case1_navsim/dataset/install_navsim.sh.)
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402

CONFIG_PATH = REPO_ROOT / "case1_navsim" / "dataset" / "navsim_v1_1.yaml"
PLANNERS_CONFIG_PATH = REPO_ROOT / "case1_navsim" / "planners" / "planners.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def load_planner_registry_config() -> dict:
    with open(PLANNERS_CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)["planners"]


@dataclass
class SplitConfig:
    """Resolved scene scope for one `--split` value."""

    name: str
    scene_filter: Any
    metric_cache_path: str
    log_names: List[str]
    results_dir: Path
    is_debug: bool
    number_of_scenes_expected: Optional[int]


def resolve_split(cfg: dict, split: str) -> SplitConfig:
    """Translate `--split {debug,navtest}` into a concrete scene filter +
    metric cache + output directory. This is the ONLY place that
    branches on `split` -- everything downstream (`_evaluate_one`,
    `run_all`) is split-agnostic.
    """
    from case1_navsim.benchmark import navsim_pdm_runner

    if split == "debug":
        debug_cfg = cfg["debug_split"]
        tokens = navsim_pdm_runner.load_debug_tokens(REPO_ROOT / debug_cfg["tokens_file"])
        if not (50 <= len(tokens) <= 100):
            raise RuntimeError(
                f"case1_navsim/dataset/navtest_debug_tokens.txt has {len(tokens)} tokens; "
                "Step 4 requires a fixed 50-100 token debug subset."
            )
        scene_filter = navsim_pdm_runner.build_debug_scene_filter(tokens, log_names=debug_cfg["log_names"])
        return SplitConfig(
            name="debug",
            scene_filter=scene_filter,
            metric_cache_path=debug_cfg["metric_cache_path"],
            log_names=debug_cfg["log_names"],
            results_dir=RESULTS_ROOT / "general_eval_debug",
            is_debug=True,
            number_of_scenes_expected=len(tokens),
        )
    elif split == "navtest":
        # See module docstring: maps to Step 3's `general_eval` scene set
        # (630 scenes / 10 logs), NOT the full 12146-scene navtest split.
        ge_cfg = cfg["general_eval"]
        scene_filter = navsim_pdm_runner.build_navtest_scene_filter(log_names=ge_cfg["log_names"])
        return SplitConfig(
            name="navtest",
            scene_filter=scene_filter,
            metric_cache_path=ge_cfg["metric_cache_path"],
            log_names=ge_cfg["log_names"],
            results_dir=RESULTS_ROOT / "general_eval",
            is_debug=False,
            number_of_scenes_expected=ge_cfg.get("expected_number_of_scenes"),
        )
    elif split == "navtest_full":
        # The true, full official navtest split (136 logs / 12146 scenes).
        full_cfg = cfg["full_navtest"]
        scene_filter = navsim_pdm_runner.build_navtest_scene_filter(log_names=full_cfg["log_names"])
        return SplitConfig(
            name="navtest_full",
            scene_filter=scene_filter,
            metric_cache_path=full_cfg["metric_cache_path"],
            log_names=list(scene_filter.log_names or []),
            results_dir=RESULTS_ROOT / "general_eval_full",
            is_debug=False,
            number_of_scenes_expected=full_cfg.get("expected_number_of_scenes"),
        )
    else:
        raise ValueError(f"Unknown split {split!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    from case1_navsim.planners.registry import available_planners

    parser = argparse.ArgumentParser(
        description="general_eval module: official NAVSIM v1.1 PDM Score, per-scene records + summary stats."
    )
    parser.add_argument(
        "--planner",
        required=True,
        choices=available_planners() + ["all"],
        help="Planner to evaluate, or 'all' to evaluate every registered planner and compare them.",
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=["debug", "navtest", "navtest_full"],
        help=(
            "'debug': fixed 50-100 scene subset for fast software validation ONLY -- "
            "never report these scores as a benchmark result. "
            "'navtest': the standing general_eval scene set (630 scenes / 10 logs; "
            "see module docstring for why this is not yet the full 12146-scene split)."
        ),
    )
    return parser


def _evaluate_one(planner_name: str, cfg: dict, split_cfg: SplitConfig):
    """Build + evaluate one planner on `split_cfg`'s scene scope, save its
    per_scene.csv/summary.json/metadata.json/sanity_report.json, and
    return everything needed for cross-planner aggregation.
    """
    import os

    from case1_navsim.benchmark import general_eval_runner as ger
    from case1_navsim.benchmark import navsim_pdm_runner
    from case1_navsim.benchmark.planner_validation import validate_checkpoint_loaded, validate_trajectory
    from case1_navsim.planners.registry import build_planner

    dataset_root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    data_split = cfg["evaluation_protocol"]["data_split"]
    devkit_root = Path(os.environ["NAVSIM_DEVKIT_ROOT"])
    seed = cfg["general_eval"].get("random_seed", ger.RANDOM_SEED)

    tag = f"{planner_name} [split={split_cfg.name}]"
    print(f"\n{'=' * 70}\nPlanner: {tag}\n{'=' * 70}")
    if split_cfg.is_debug:
        print("*** DEBUG SPLIT: software validation only -- NOT a benchmark result. ***")

    ger.set_random_seed(seed)
    planner = build_planner(planner_name)
    # Step 2 requirement, still enforced here: checkpoint loading must
    # succeed before evaluation begins.
    validate_checkpoint_loaded(planner_name, planner)

    records, score = ger.evaluate_planner(
        planner_name=planner_name,
        planner=planner,
        navsim_log_path=dataset_root / "navsim_logs" / data_split,
        sensor_blobs_path=dataset_root / "sensor_blobs" / data_split,
        metric_cache_path=split_cfg.metric_cache_path,
        scene_filter=split_cfg.scene_filter,
        checkpoint_path=split_cfg.results_dir / planner_name / "partial_results.jsonl",
    )
    print(f"[{tag}] {len(records)} scenes scored (overall PDMS = {score.overall:.6f}).")
    if split_cfg.number_of_scenes_expected is not None and len(records) != split_cfg.number_of_scenes_expected:
        print(
            f"[{tag}] WARNING: expected {split_cfg.number_of_scenes_expected} scenes, "
            f"got {len(records)}. (Not fatal, but check scene filter / metric cache.)"
        )

    # Step 2 requirement, still enforced here: each planner must produce a
    # valid NAVSIM Trajectory.
    scene_loader = navsim_pdm_runner.build_scene_loader(
        navsim_log_path=dataset_root / "navsim_logs" / data_split,
        sensor_blobs_path=dataset_root / "sensor_blobs" / data_split,
        scene_filter=split_cfg.scene_filter,
        sensor_config=planner.navsim_agent.get_sensor_config(),
    )
    sample_token = records[0].scene_token
    sample_trajectory = planner.navsim_agent.compute_trajectory(
        scene_loader.get_agent_input_from_token(sample_token)
    )
    validate_trajectory(planner_name, sample_trajectory)
    print(f"[{tag}] Trajectory validation OK (token={sample_token}, shape={sample_trajectory.poses.shape}).")

    planner_dir = split_cfg.results_dir / planner_name
    per_scene_path = planner_dir / "per_scene.csv"
    ger.save_per_scene_csv(records, per_scene_path)

    summary = ger.compute_summary(records)
    summary_payload = dict(summary)
    summary_payload["split"] = split_cfg.name
    if split_cfg.is_debug:
        summary_payload["DO_NOT_REPORT_AS_BENCHMARK"] = True
    ger.save_json(summary_payload, planner_dir / "summary.json")

    checkpoint_entry = load_planner_registry_config()[planner_name].get("checkpoint")
    metadata = ger.build_reproducibility_metadata(
        planner_name=planner_name,
        planner=planner,
        devkit_root=devkit_root,
        checkpoint_entry=checkpoint_entry,
        evaluation_split=f"navtest[{split_cfg.name}]",
        scene_filter_log_names=split_cfg.log_names,
        number_of_scenes=len(records),
        seed=seed,
    )
    metadata_payload = metadata.to_dict()
    metadata_payload["split"] = split_cfg.name
    metadata_payload["inference_device"] = getattr(planner, "device", "cpu")
    ger.save_json(metadata_payload, planner_dir / "metadata.json")

    sanity_issues = ger.run_per_planner_sanity_checks(planner_name, records, score, per_scene_path, summary)
    ger.save_json(
        {"passed": not sanity_issues, "issues": sanity_issues, "split": split_cfg.name},
        planner_dir / "sanity_report.json",
    )
    # All outputs saved: the resume checkpoint is no longer needed.
    (planner_dir / "partial_results.jsonl").unlink(missing_ok=True)
    if sanity_issues:
        print(f"[{tag}] SANITY CHECK ISSUES ({len(sanity_issues)}) -- see {planner_dir / 'sanity_report.json'}:")
        for issue in sanity_issues:
            print(f"  - {issue}")
    else:
        print(f"[{tag}] All per-planner sanity checks passed.")

    print(f"[{tag}] Saved per_scene.csv, summary.json, metadata.json, sanity_report.json to {planner_dir}")
    return records, score, summary, per_scene_path, sanity_issues, sample_trajectory


def run_single(planner_name: str, cfg: dict, split_cfg: SplitConfig) -> None:
    _evaluate_one(planner_name, cfg, split_cfg)


def run_all(cfg: dict, split_cfg: SplitConfig) -> Dict[str, Any]:
    from case1_navsim.benchmark import general_eval_runner as ger
    from case1_navsim.benchmark import sanity_checks
    from case1_navsim.benchmark.planner_validation import validate_consistent_trajectory_contracts
    from case1_navsim.planners.registry import available_planners

    planner_names = [p for p in cfg["general_eval"]["planners"] if p in available_planners()]

    all_records, all_scores, all_summaries, all_csv_paths = {}, {}, {}, {}
    per_planner_issues, sample_trajectories = {}, {}
    for name in planner_names:
        records, score, summary, csv_path, issues, sample_trajectory = _evaluate_one(name, cfg, split_cfg)
        all_records[name] = records
        all_scores[name] = score
        all_summaries[name] = summary
        all_csv_paths[name] = csv_path
        per_planner_issues[name] = issues
        sample_trajectories[name] = sample_trajectory

    print(f"\n{'=' * 70}\nCross-planner trajectory-contract validation [split={split_cfg.name}]\n{'=' * 70}")
    validate_consistent_trajectory_contracts(sample_trajectories)
    print("Trajectory contract (shape/sampling/coordinate convention): OK, identical across all planners.")

    print(f"\n{'=' * 70}\nCross-planner comparison [split={split_cfg.name}]\n{'=' * 70}")
    if split_cfg.is_debug:
        print("*** DEBUG SPLIT: software validation only -- NOT a benchmark result. ***")
    comparison_path = split_cfg.results_dir / "comparison.csv"
    ger.save_comparison_csv(all_summaries, comparison_path)
    header = f"{'planner':<20}{'N':>6}{'mean_pdms':>12}{'median':>10}{'std':>10}{'coll_fail':>11}"
    print(header)
    for name in planner_names:
        s = all_summaries[name]
        print(
            f"{name:<20}{s['number_of_scenes']:>6}{s['mean_pdms']:>12.4f}{s['median_pdms']:>10.4f}"
            f"{s['std_pdms']:>10.4f}{s['collision_failure_rate']:>11.2%}"
        )
    print(f"Saved: {comparison_path}")

    print(f"\n{'=' * 70}\nSanity checks [split={split_cfg.name}]\n{'=' * 70}")
    token_sets = {name: [r.scene_token for r in records] for name, records in all_records.items()}
    cross_planner_issues = sanity_checks.check_same_tokens_across_planners(token_sets)
    sanity_report = {
        "split": split_cfg.name,
        "passed": not cross_planner_issues and all(not v for v in per_planner_issues.values()),
        "per_planner": per_planner_issues,
        "cross_planner": cross_planner_issues,
    }
    sanity_report_path = split_cfg.results_dir / "sanity_report.json"
    ger.save_json(sanity_report, sanity_report_path)
    if sanity_report["passed"]:
        print("All sanity checks passed.")
    else:
        print(f"SOME SANITY CHECKS FAILED -- see {sanity_report_path} for details:")
        for name, issues in sanity_report["per_planner"].items():
            for issue in issues:
                print(f"  [{name}] {issue}")
        for issue in sanity_report["cross_planner"]:
            print(f"  [cross-planner] {issue}")
    print(f"Saved: {sanity_report_path}")

    return {
        "sanity_passed": sanity_report["passed"],
        "planner_names": planner_names,
        "summaries": all_summaries,
    }


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = load_config()
    split_cfg = resolve_split(cfg, args.split)

    if args.planner == "all":
        run_all(cfg, split_cfg)
    else:
        run_single(args.planner, cfg, split_cfg)


if __name__ == "__main__":
    main()
