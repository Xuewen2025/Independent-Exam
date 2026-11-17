"""
independent_examiner/stage2_trajectory_extraction/trajectory_extractor.py

Produces, for one scene and one trajectory source, BOTH trajectories the
Goal Examiner analyses:

  planner_raw        the source's own waypoints, exactly as output
                     (8 poses @ 0.5 s, ego rear-axle frame, (x, y, heading));
  pdm_simulated      those waypoints executed by the OFFICIAL NAVSIM
                     LQR controller + kinematic bicycle model
                     (41 states @ 10 Hz, global frame, StateIndex layout).

The simulated trajectory is obtained with exactly the calls the official
`navsim.evaluate.pdm_score.pdm_score` makes (transform_trajectory ->
get_trajectory_as_array -> PDMSimulator.simulate_proposals, with the
PDM-Closed reference as proposal 0), and the official PDMS of the
proposal is kept as a cross-check against case1_navsim/results/quantitative/general_eval.

Trajectory sources:
  <planner key>  any planner in case1_navsim/planners/planners.yaml
  human          the logged human future trajectory (Scene.get_future_trajectory)
  pdm_closed     the PDM-Closed reference stored in the metric cache; its
                 "raw" waypoints are its 10 Hz states subsampled at the
                 planner sampling, its simulated states are the official
                 proposal-0 simulation.
Human and PDM-Closed are reference anchors only (normalization scale),
never leaderboard entries.

IMPORTANT (environment): imports navsim -> `navsim` conda env only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    ego_state_to_state_array,
)

from case1_navsim.benchmark.navsim_pdm_runner import PdmScoringComponents
from independent_examiner.stage2_trajectory_extraction.frames import global_to_frame

REFERENCE_SOURCES = ("human", "pdm_closed")


@dataclass
class ExtractedTrajectory:
    raw_poses: np.ndarray  # (P, 3) ego rear-axle frame (x, y, heading)
    raw_interval_s: float
    sim_states: np.ndarray  # (T, 11) global frame, StateIndex layout
    pdms: float  # official PDMS of this proposal (cross-check only)
    pdm_closed_pdms: float  # official PDMS of proposal 0 (PDM-Closed) in the same call


def _simulate_and_score(
    metric_cache: MetricCache,
    proposal_states: np.ndarray,
    components: PdmScoringComponents,
):
    """Mirror of the official `pdm_score` body, returning the simulated
    states and scores of [PDM-Closed, proposal] instead of only a PDMResults.
    """
    sampling = components.simulator.proposal_sampling
    initial_ego_state = metric_cache.ego_state
    pdm_states = get_trajectory_as_array(metric_cache.trajectory, sampling, initial_ego_state.time_point)
    trajectory_states = np.concatenate([pdm_states[None, ...], proposal_states[None, ...]], axis=0)
    simulated_states = components.simulator.simulate_proposals(trajectory_states, initial_ego_state)
    scores = components.scorer.score_proposals(
        simulated_states,
        metric_cache.observation,
        metric_cache.centerline,
        metric_cache.route_lane_ids,
        metric_cache.drivable_area_map,
    )
    return pdm_states, simulated_states, scores


def extract_from_navsim_trajectory(
    metric_cache: MetricCache,
    trajectory: Trajectory,
    components: PdmScoringComponents,
) -> ExtractedTrajectory:
    """For a planner (or the human log) trajectory in ego frame."""
    sampling = components.simulator.proposal_sampling
    initial_ego_state = metric_cache.ego_state
    pred_states = get_trajectory_as_array(
        transform_trajectory(trajectory, initial_ego_state), sampling, initial_ego_state.time_point
    )
    _, simulated, scores = _simulate_and_score(metric_cache, pred_states, components)
    return ExtractedTrajectory(
        raw_poses=np.asarray(trajectory.poses, dtype=np.float64),
        raw_interval_s=float(trajectory.trajectory_sampling.interval_length),
        sim_states=np.asarray(simulated[1], dtype=np.float64),
        pdms=float(scores[1]),
        pdm_closed_pdms=float(scores[0]),
    )


def extract_pdm_closed(
    metric_cache: MetricCache,
    components: PdmScoringComponents,
    raw_interval_s: float,
    num_raw_poses: int,
) -> ExtractedTrajectory:
    """PDM-Closed reference: proposal 0 of the official simulate/score call."""
    sampling = components.simulator.proposal_sampling
    pdm_states, simulated, scores = _simulate_and_score(
        metric_cache,
        # proposal 1 is irrelevant here; reuse PDM-Closed so the call is
        # well-formed and identical to what the official scorer sees.
        get_trajectory_as_array(metric_cache.trajectory, sampling, metric_cache.ego_state.time_point),
        components,
    )
    step = int(round(raw_interval_s / sampling.interval_length))
    idx = [step * (k + 1) for k in range(num_raw_poses)]
    rear = metric_cache.ego_state.rear_axle
    raw = global_to_frame(pdm_states[idx][:, :3], (rear.x, rear.y, rear.heading))
    return ExtractedTrajectory(
        raw_poses=raw,
        raw_interval_s=raw_interval_s,
        sim_states=np.asarray(simulated[0], dtype=np.float64),
        pdms=float(scores[0]),
        pdm_closed_pdms=float(scores[0]),
    )


def initial_state_array(metric_cache: MetricCache) -> np.ndarray:
    return np.asarray(ego_state_to_state_array(metric_cache.ego_state), dtype=np.float64)
