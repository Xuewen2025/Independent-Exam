"""
case1_navsim/benchmark/smoke_test_pdm_score.py

Stage I smoke test: reproduce the OFFICIAL NAVSIM v1.1 PDM Score for a
single navtest scene with a single valid agent (ConstantVelocityAgent).

What this script does, in order (matching the required smoke-test
checklist):
  1. loads one navtest scene,
  2. loads the NAVSIM metric cache (precomputed by
     case1_navsim/dataset/run_metric_caching_smoke.sh),
  3. runs one valid agent (ConstantVelocityAgent, via our
     PlannerInterface adapter),
  4. computes the OFFICIAL PDM Score (navsim.evaluate.pdm_score.pdm_score),
  5. prints the result.

It also asserts (before and after scoring):
  - the installed `navsim` package is the pinned v1.1 release,
  - the evaluation trajectory horizon matches the official v1 protocol
    (4s at 10Hz = 40 poses, interval_length=0.1s),
  - the OFFICIAL scorer function is the one actually being called.

Do NOT proceed to multi-planner comparison until this script passes.

Usage:
    source case1_navsim/dataset/setup_navsim_env.sh
    cd /home/ubuntu/evaluation   # repo root, so `general_eval`/`planners`/
                                  # `planner` are importable
    PYTHONPATH=. /home/ubuntu/miniconda3/envs/navsim/bin/python case1_navsim/benchmark/smoke_test_pdm_score.py

(Must run under the `navsim` conda environment -- see
case1_navsim/dataset/install_navsim.sh -- not the plain venv used for the rest of
the behavioral-profiling skeleton.)
"""

from __future__ import annotations

import importlib.metadata
import inspect
import os
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "case1_navsim" / "dataset" / "navsim_v1_1.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def assert_environment(cfg: dict) -> None:
    """Assertion group 1: required env vars are set and point to real paths."""
    print("--- [1/4] Checking environment variables ---")
    for name in cfg["env_vars"]:
        value = os.environ.get(name)
        assert value, f"Environment variable {name} is not set. Did you `source case1_navsim/dataset/setup_navsim_env.sh`?"
        print(f"    {name} = {value}")
    assert Path(os.environ["NAVSIM_DEVKIT_ROOT"]).is_dir(), "NAVSIM_DEVKIT_ROOT does not exist."
    assert Path(os.environ["NUPLAN_MAPS_ROOT"]).is_dir(), "NUPLAN_MAPS_ROOT does not exist."
    assert Path(os.environ["OPENSCENE_DATA_ROOT"], "navsim_logs", "test").is_dir(), (
        "OPENSCENE_DATA_ROOT/navsim_logs/test does not exist; run case1_navsim/dataset/download_navsim_smoke_data.sh."
    )
    print("    OK")


def assert_navsim_version(cfg: dict) -> None:
    """Assertion group 2: the installed devkit is pinned to v1.1."""
    print("--- [2/4] Checking NAVSIM version pin ---")
    import navsim

    installed_version = importlib.metadata.version("navsim")
    expected_version = cfg["navsim"]["installed_package_version"]
    assert installed_version == expected_version, (
        f"Installed navsim version {installed_version!r} != expected {expected_version!r} "
        f"(pinned tag {cfg['navsim']['pinned_tag']}, commit {cfg['navsim']['pinned_commit']})."
    )
    devkit_root = Path(os.environ["NAVSIM_DEVKIT_ROOT"]).resolve()
    navsim_file = Path(navsim.__file__).resolve()
    assert devkit_root in navsim_file.parents, (
        f"Installed `navsim` package ({navsim_file}) is not inside NAVSIM_DEVKIT_ROOT "
        f"({devkit_root}); a stray non-pinned install may be shadowing it."
    )
    print(f"    navsim=={installed_version} (expected {expected_version}), from {navsim_file}")
    print("    OK")


def assert_official_scorer(cfg: dict) -> None:
    """Assertion group 3: the official, unmodified scorer function is used."""
    print("--- [3/4] Checking official scorer identity ---")
    from navsim.evaluate.pdm_score import pdm_score

    expected_module = cfg["official_scorer"]["module"]
    assert pdm_score.__module__ == expected_module, (
        f"pdm_score.__module__ == {pdm_score.__module__!r}, expected {expected_module!r}."
    )
    devkit_root = Path(os.environ["NAVSIM_DEVKIT_ROOT"]).resolve()
    scorer_file = Path(inspect.getfile(pdm_score)).resolve()
    assert devkit_root in scorer_file.parents, (
        f"pdm_score is defined in {scorer_file}, which is not inside the pinned "
        f"NAVSIM_DEVKIT_ROOT ({devkit_root})."
    )
    print(f"    {expected_module}.pdm_score, defined in {scorer_file}")
    print("    OK")


def assert_trajectory_horizon(cfg: dict, components) -> None:
    """Assertion group 4: evaluation horizon matches the official v1 protocol."""
    print("--- [4/4] Checking trajectory horizon ---")
    sampling = components.simulator.proposal_sampling
    expected_num_poses = cfg["evaluation_protocol"]["num_poses"]
    expected_interval = cfg["evaluation_protocol"]["interval_length_s"]
    expected_horizon = cfg["evaluation_protocol"]["trajectory_horizon_s"]
    assert sampling.num_poses == expected_num_poses, f"num_poses={sampling.num_poses}, expected {expected_num_poses}"
    assert sampling.interval_length == expected_interval, (
        f"interval_length={sampling.interval_length}, expected {expected_interval}"
    )
    assert abs(sampling.time_horizon - expected_horizon) < 1e-6, (
        f"time_horizon={sampling.time_horizon}, expected {expected_horizon}"
    )
    print(
        f"    num_poses={sampling.num_poses}, interval_length={sampling.interval_length}s "
        f"=> horizon={sampling.time_horizon}s (official v1 protocol: 4s @ 10Hz)"
    )
    print("    OK")


def main() -> None:
    cfg = load_config()

    assert_environment(cfg)
    assert_navsim_version(cfg)
    assert_official_scorer(cfg)

    # Imports below require `navsim` + our env vars, so they happen after
    # the environment/version assertions above.
    sys.path.insert(0, str(REPO_ROOT))
    from case1_navsim.benchmark import navsim_pdm_runner
    from case1_navsim.planners.navsim_constant_velocity_planner import NavsimConstantVelocityPlanner

    components = navsim_pdm_runner.build_official_scoring_components()
    assert_trajectory_horizon(cfg, components)

    smoke_cfg = cfg["smoke_test"]
    print(f"\n--- Loading one navtest scene from log '{smoke_cfg['log_name']}' ---")
    scene_filter = navsim_pdm_runner.build_navtest_scene_filter(
        log_names=[smoke_cfg["log_name"]],
        max_scenes=1,
    )

    dataset_root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    data_split = cfg["evaluation_protocol"]["data_split"]
    scene_loader = navsim_pdm_runner.build_scene_loader(
        navsim_log_path=dataset_root / "navsim_logs" / data_split,
        sensor_blobs_path=dataset_root / "sensor_blobs" / data_split,
        scene_filter=scene_filter,
    )
    assert len(scene_loader.tokens) == 1, (
        f"Expected exactly 1 scene from max_scenes=1, got {len(scene_loader.tokens)}. "
        "Did the scene filter / log name change?"
    )
    token = scene_loader.tokens[0]
    print(f"    Loaded scene token: {token}")

    print(f"\n--- Loading NAVSIM metric cache from {smoke_cfg['metric_cache_path']} ---")
    metric_cache_loader = navsim_pdm_runner.load_metric_cache_loader(smoke_cfg["metric_cache_path"])
    assert token in metric_cache_loader.tokens, (
        f"Token {token} has no cached metric cache. Run case1_navsim/dataset/run_metric_caching_smoke.sh first."
    )
    print(f"    Metric cache available for token {token} ({len(metric_cache_loader.tokens)} tokens cached total).")

    print(f"\n--- Running agent: {smoke_cfg['agent']} ---")
    planner = NavsimConstantVelocityPlanner()
    print(f"    Agent: {planner.name()}  (declared_goal={planner.declared_goal()!r}, "
          f"training_objective={planner.training_objective()!r})")

    print("\n--- Computing OFFICIAL PDM Score (navsim.evaluate.pdm_score.pdm_score) ---")
    result = navsim_pdm_runner.score_token(
        token=token,
        agent=planner.navsim_agent,
        scene_loader=scene_loader,
        metric_cache_loader=metric_cache_loader,
        components=components,
    )

    print("\n=== PDM Score result (official, unmodified NAVSIM v1.1 scorer) ===")
    print(f"    token                          = {token}")
    print(f"    no_at_fault_collisions (NC)    = {result.no_at_fault_collisions}")
    print(f"    drivable_area_compliance (DAC) = {result.drivable_area_compliance}")
    print(f"    time_to_collision_within_bound = {result.time_to_collision_within_bound}")
    print(f"    ego_progress (EP)              = {result.ego_progress}")
    print(f"    comfort (C)                    = {result.comfort}")
    print(f"    driving_direction_compliance   = {result.driving_direction_compliance}")
    print(f"    PDMS (final weighted score)    = {result.score}")

    print("\n=== SMOKE TEST PASSED ===")
    print("Official NAVSIM v1.1 PDM Score pipeline reproduced end to end for one navtest scene.")


if __name__ == "__main__":
    main()
