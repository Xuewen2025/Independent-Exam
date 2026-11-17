"""
case1_navsim/benchmark/pdms.py

Real adapter for NAVSIM v1.1's official Predictive Driver Model Score
(PDMS), used as S_benchmark in idea.tex (Stage I: "General Evaluation").

This evaluator reproduces the OFFICIAL NAVSIM PDM Score: it loads scenes
and precomputed metric caches via `navsim_pdm_runner`, and scores
trajectories with the official, unmodified
`navsim.evaluate.pdm_score.pdm_score` function. It does not reimplement
the PDMS formula.

IMPORTANT (environment): this module imports `navsim` (indirectly, via
`general_eval.navsim_pdm_runner` and `planners.navsim_agent_adapter`).
Run it inside the dedicated `navsim` conda environment -- see
case1_navsim/dataset/install_navsim.sh and README.md.

Scope note: this stage only reproduces the official NAVSIM v1.1 PDM
Score with a single baseline agent (ConstantVelocityAgent), to validate
the evaluation pipeline end to end. Comparing multiple/learned planners
is explicitly out of scope until the smoke test
(case1_navsim/benchmark/smoke_test_pdm_score.py) passes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Optional

from case1_navsim.benchmark import navsim_pdm_runner
from case1_navsim.benchmark.benchmark_evaluator import BenchmarkEvaluator, BenchmarkScore
from case1_navsim.planners.planner_interface import PlannerInterface, Trajectory
from case1_navsim.planners.navsim_agent_adapter import NavsimAgentAdapter


class PDMSEvaluator(BenchmarkEvaluator):
    """S_benchmark = PDMS, computed via the official NAVSIM v1.1 devkit.

    PDMS aggregates five sub-metrics -- no at-fault collisions (NC),
    drivable area compliance (DAC), time-to-collision within bound
    (TTC), ego progress (EP), and comfort (C) -- into a single scalar
    (driving direction compliance, DDC, has zero weight in v1):

        PDMS = NC * DAC * (5*TTC + 5*EP + 2*C + 0*DDC) / 12

    These weights are never hardcoded here; they are read at runtime
    from NAVSIM's own `default_scoring_parameters.yaml` by
    `navsim_pdm_runner.build_official_scoring_components`.
    """

    def __init__(
        self,
        navsim_log_path: Path,
        sensor_blobs_path: Path,
        metric_cache_path: Path,
        scene_filter: Any,
        checkpoint_path: Optional[Path] = None,
    ) -> None:
        """
        :param navsim_log_path: e.g. $OPENSCENE_DATA_ROOT/navsim_logs/test
        :param sensor_blobs_path: e.g. $OPENSCENE_DATA_ROOT/sensor_blobs/test
            (unused for sensor-free agents, but SceneLoader still expects
            a valid path).
        :param metric_cache_path: output of the official
            run_metric_caching.py for the same scene filter (see
            case1_navsim/dataset/run_metric_caching_smoke.sh).
        :param scene_filter: a `navsim.common.dataclasses.SceneFilter`,
            typically built with
            `navsim_pdm_runner.build_navtest_scene_filter(...)`.
        :param checkpoint_path: optional JSONL file; every scored token is
            appended to it and tokens already in it are skipped, so a run
            interrupted (e.g. by a machine shutdown) resumes where it stopped.
            Planners are deterministic per scene, so results are identical.
        """
        self.navsim_log_path = Path(navsim_log_path)
        self.sensor_blobs_path = Path(sensor_blobs_path)
        self.metric_cache_path = Path(metric_cache_path)
        self.scene_filter = scene_filter
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self._components = navsim_pdm_runner.build_official_scoring_components()

    def evaluate(self, planner: PlannerInterface, dataset: Optional[Iterable[Any]] = None) -> BenchmarkScore:
        """Compute S_general = PDMS(pi) over the configured navtest
        (sub)set.

        `dataset` is accepted for interface compatibility with
        `BenchmarkEvaluator` but is unused: the scene scope is fully
        determined by `self.scene_filter` (set at construction time),
        matching how the official `run_pdm_score.py` script works.
        """
        if not isinstance(planner, NavsimAgentAdapter):
            raise TypeError(
                "PDMSEvaluator requires a NavsimAgentAdapter-wrapped planner "
                "(see planners/navsim_agent_adapter.py), so it can drive the "
                "official NAVSIM AbstractAgent interface directly."
            )

        scene_loader = navsim_pdm_runner.build_scene_loader(
            navsim_log_path=self.navsim_log_path,
            sensor_blobs_path=self.sensor_blobs_path,
            scene_filter=self.scene_filter,
            sensor_config=planner.navsim_agent.get_sensor_config(),
        )
        metric_cache_loader = navsim_pdm_runner.load_metric_cache_loader(self.metric_cache_path)

        tokens = sorted(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
        if not tokens:
            raise RuntimeError(
                "No overlap between scene_loader tokens and metric_cache tokens. "
                "Did you run case1_navsim/dataset/run_metric_caching_smoke.sh with the same scene filter?"
            )

        per_sample = {}
        full_results = {}
        checkpoint = None
        token_set = set(tokens)
        if self.checkpoint_path is not None:
            if self.checkpoint_path.exists():
                with open(self.checkpoint_path) as f:
                    for line in f:
                        if line.strip():
                            row = json.loads(line)
                            if row["token"] in full_results or row["token"] not in token_set:
                                continue
                            full_results[row["token"]] = row["result"]
                            per_sample[row["token"]] = float(row["result"]["score"])
                print(f"[PDMSEvaluator] resuming from {self.checkpoint_path}: {len(full_results)}/{len(tokens)} scenes already scored")
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint = open(self.checkpoint_path, "a")
        for i, token in enumerate(tokens):
            if token in full_results:
                continue
            result = navsim_pdm_runner.score_token(
                token=token,
                agent=planner.navsim_agent,
                scene_loader=scene_loader,
                metric_cache_loader=metric_cache_loader,
                components=self._components,
            )
            per_sample[token] = float(result.score)
            log_name, timestamp = navsim_pdm_runner.scene_metadata(scene_loader, token)
            # Full official sub-metric breakdown (NC, DAC, TTC, EP, C, DDC)
            # plus scene metadata, kept for reporting/comparison tables and
            # for general_eval.general_eval_runner -- `per_sample` above
            # stays scalar-only to match the generic BenchmarkScore contract.
            full_results[token] = {
                "no_at_fault_collisions": result.no_at_fault_collisions,
                "drivable_area_compliance": result.drivable_area_compliance,
                "time_to_collision_within_bound": result.time_to_collision_within_bound,
                "ego_progress": result.ego_progress,
                "comfort": result.comfort,
                "driving_direction_compliance": result.driving_direction_compliance,
                "score": result.score,
                "log_name": log_name,
                "timestamp": timestamp,
            }
            if checkpoint is not None:
                checkpoint.write(json.dumps({"token": token, "result": full_results[token]}, default=float) + "\n")
                checkpoint.flush()
            if (i + 1) % 500 == 0:
                print(f"[PDMSEvaluator] {len(full_results)}/{len(tokens)} scenes scored", flush=True)
        if checkpoint is not None:
            checkpoint.close()

        overall = sum(per_sample.values()) / len(per_sample)
        return BenchmarkScore(
            overall=overall,
            per_sample=per_sample,
            metadata={
                "num_scenarios": len(per_sample),
                "benchmark": "navsim_v1.1_pdms",
                "full_results": full_results,
            },
        )

    def score_trajectory(self, trajectory: Trajectory, reference: Any) -> float:
        """Not supported directly: the official `pdm_score` requires a
        precomputed `MetricCache` (map/route/centerline context) rather
        than a bare `reference`. Use `evaluate()`, or
        `navsim_pdm_runner.score_token()` directly if you already hold a
        `MetricCache`.
        """
        raise NotImplementedError(
            "PDMSEvaluator.score_trajectory is not supported; the official PDM Score "
            "requires a MetricCache (see navsim_pdm_runner.score_token)."
        )
