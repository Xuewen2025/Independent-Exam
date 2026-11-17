"""
case1_navsim/benchmark/navsim_pdm_runner.py

Thin wrapper around the OFFICIAL NAVSIM v1.1 evaluation pipeline.

Pinned devkit: tag `v1.1`, commit `0811876c274e8b058ab2be9b3dcd4d37bd23f177`
(see $NAVSIM_DEVKIT_ROOT and evaluation/case1_navsim/dataset/navsim_v1_1.yaml).

This module does NOT reimplement any part of the PDM Score formula. It
only:
  - loads scenes/metric caches via NAVSIM's own `SceneLoader` /
    `MetricCacheLoader`,
  - instantiates the official `PDMSimulator` / `PDMScorer` directly from
    NAVSIM's own, unmodified shipped config
    (`navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml`),
  - calls the official `navsim.evaluate.pdm_score.pdm_score` function.

None of the PDMS sub-metric weights, thresholds, or the 4s/10Hz
evaluation horizon are duplicated in this file; they are read from the
devkit's own config and code at runtime so this wrapper cannot silently
drift from the official implementation.

IMPORTANT (environment): this module can only be imported inside the
`navsim` conda environment (python 3.9, with `navsim` / `nuplan-devkit` /
`torch` installed) -- NOT in the plain venv used for the rest of the
behavioral-profiling skeleton (goal_exam/, weakness_exam/, profiling/).
See case1_navsim/dataset/install_navsim.sh and README.md.
"""

from __future__ import annotations

import lzma
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from hydra.utils import instantiate
from omegaconf import OmegaConf

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import PDMResults, SceneFilter, SensorConfig
from navsim.common.dataloader import MetricCacheLoader, SceneLoader
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator


def _devkit_root() -> Path:
    devkit_root = os.environ.get("NAVSIM_DEVKIT_ROOT")
    if not devkit_root:
        raise RuntimeError(
            "NAVSIM_DEVKIT_ROOT is not set. Source case1_navsim/dataset/setup_navsim_env.sh first."
        )
    return Path(devkit_root)


def default_scoring_parameters_config_path() -> Path:
    """Path to NAVSIM's own, unmodified scoring-parameter config."""
    return (
        _devkit_root()
        / "navsim"
        / "planning"
        / "script"
        / "config"
        / "pdm_scoring"
        / "default_scoring_parameters.yaml"
    )


def navtest_scene_filter_config_path() -> Path:
    """Path to NAVSIM's own, unmodified `navtest` scene-filter config."""
    return (
        _devkit_root()
        / "navsim"
        / "planning"
        / "script"
        / "config"
        / "common"
        / "train_test_split"
        / "scene_filter"
        / "navtest.yaml"
    )


@dataclass
class PdmScoringComponents:
    """Official PDM scoring components, instantiated from NAVSIM's own
    (unmodified) `default_scoring_parameters.yaml`.
    """

    simulator: PDMSimulator
    scorer: PDMScorer


def build_official_scoring_components(
    config_path: Optional[Path] = None,
) -> PdmScoringComponents:
    """Instantiate the official `PDMSimulator`/`PDMScorer` exactly as
    shipped by NAVSIM v1.1, via `hydra.utils.instantiate` on the
    unmodified config file. No scoring logic is reimplemented here.
    """
    cfg = OmegaConf.load(config_path or default_scoring_parameters_config_path())
    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    assert simulator.proposal_sampling == scorer.proposal_sampling, (
        "Simulator and scorer proposal sampling must be identical "
        "(see navsim/planning/script/run_pdm_score.py in the official devkit)."
    )
    return PdmScoringComponents(simulator=simulator, scorer=scorer)


def build_navtest_scene_filter(
    log_names: Optional[list] = None,
    max_scenes: Optional[int] = None,
) -> SceneFilter:
    """Load the OFFICIAL `navtest` scene filter (including its curated
    12146-token list) and optionally restrict it to a subset of logs
    and/or a maximum scene count -- e.g. for a fast smoke test.

    Restricting `log_names`/`max_scenes` only narrows *which* navtest
    scenes are loaded; it does not change the navtest filtering
    semantics itself (num_history_frames, num_future_frames, has_route,
    and the official token list all come from the unmodified config).
    """
    cfg = OmegaConf.load(navtest_scene_filter_config_path())
    if log_names is not None:
        cfg.log_names = list(log_names)
    if max_scenes is not None:
        cfg.max_scenes = max_scenes
    return instantiate(cfg)


def load_debug_tokens(tokens_file: Path) -> List[str]:
    """Read a fixed, deterministic debug-scene token list (one token per
    line; blank lines and `#`-comments are ignored). See
    case1_navsim/dataset/navtest_debug_tokens.txt and
    case1_navsim/dataset/select_navtest_debug_tokens.py.
    """
    tokens: List[str] = []
    with open(tokens_file, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                tokens.append(line)
    return tokens


def build_debug_scene_filter(
    tokens: List[str],
    log_names: Optional[list] = None,
) -> SceneFilter:
    """Build a `SceneFilter` restricted to an explicit, fixed set of
    scene tokens (the `--split debug` path), reusing the same official
    `navtest` filtering semantics (num_history_frames, num_future_frames,
    has_route, ...) as `build_navtest_scene_filter` -- only *which*
    tokens are in-scope changes, via an explicit list instead of the
    official 12146-token navtest selection.

    `log_names` narrows which log `.pkl` files are even opened (purely
    an I/O speed-up); pass the log names the debug tokens are known to
    come from (see case1_navsim/dataset/navsim_v1_1.yaml -> debug_split).
    """
    cfg = OmegaConf.load(navtest_scene_filter_config_path())
    cfg.tokens = list(tokens)
    cfg.max_scenes = None
    if log_names is not None:
        cfg.log_names = list(log_names)
    else:
        cfg.log_names = None
    return instantiate(cfg)


def build_scene_loader(
    navsim_log_path: Path,
    sensor_blobs_path: Path,
    scene_filter: SceneFilter,
    sensor_config: Optional[SensorConfig] = None,
) -> SceneLoader:
    """Build a `SceneLoader` over the official log/scene representation.

    `sensor_config` defaults to no sensors, which is correct for
    sensor-free agents (e.g. `ConstantVelocityAgent`). Pass
    `agent.get_sensor_config()` for sensor-based agents.
    """
    return SceneLoader(
        data_path=Path(navsim_log_path),
        sensor_blobs_path=Path(sensor_blobs_path),
        scene_filter=scene_filter,
        sensor_config=sensor_config or SensorConfig.build_no_sensors(),
    )


def load_metric_cache_loader(metric_cache_path: Path) -> MetricCacheLoader:
    """Load the metric cache produced by the OFFICIAL
    `$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py`
    (see case1_navsim/dataset/run_metric_caching_smoke.sh). This function only reads
    the cache; it is never recomputed or reimplemented by this project.
    """
    return MetricCacheLoader(Path(metric_cache_path))


def score_token(
    token: str,
    agent: AbstractAgent,
    scene_loader: SceneLoader,
    metric_cache_loader: MetricCacheLoader,
    components: PdmScoringComponents,
) -> PDMResults:
    """Compute the OFFICIAL PDM Score for one scene token:
      1. load its precomputed metric cache,
      2. run `agent.compute_trajectory` to get a predicted trajectory,
      3. call the official `navsim.evaluate.pdm_score.pdm_score`.

    :return: the official `PDMResults` dataclass (includes sub-metrics
        and the final weighted `.score`).
    """
    metric_cache_path = metric_cache_loader.metric_cache_paths[token]
    with lzma.open(metric_cache_path, "rb") as f:
        metric_cache = pickle.load(f)

    agent_input = scene_loader.get_agent_input_from_token(token)
    if agent.requires_scene:
        scene = scene_loader.get_scene_from_token(token)
        trajectory = agent.compute_trajectory(agent_input, scene)
    else:
        trajectory = agent.compute_trajectory(agent_input)

    return pdm_score(
        metric_cache=metric_cache,
        model_trajectory=trajectory,
        future_sampling=components.simulator.proposal_sampling,
        simulator=components.simulator,
        scorer=components.scorer,
    )


def scene_metadata(scene_loader: SceneLoader, token: str) -> tuple:
    """Return `(log_name, timestamp)` for `token`, read directly from the
    already-loaded raw log metadata (no sensor I/O). Used to populate
    `GeneralEvalRecord.log_name` / `.timestamp` in
    `general_eval/general_eval_runner.py`.
    """
    frames = scene_loader.scene_frames_dicts[token]
    current_frame = frames[scene_loader._scene_filter.num_history_frames - 1]
    return current_frame.get("log_name"), current_frame.get("timestamp")
