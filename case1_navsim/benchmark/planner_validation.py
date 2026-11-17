"""
case1_navsim/benchmark/planner_validation.py

Cross-planner validation used when comparing multiple planners (e.g.
constant_velocity / ego_status_mlp / transfuser) on the same scene set:

  1. each planner produces a valid NAVSIM `Trajectory`;
  2. trajectory shape, timestamps, and coordinate conventions are
     identical at the evaluator interface across planners;
  3. checkpoint loading succeeds before evaluation begins (enforced by
     `planners.navsim_agent_adapter.NavsimAgentAdapter.__init__`; this
     module only re-confirms it was actually attempted);
  4. all planners are evaluated on exactly the same scene tokens.

IMPORTANT (environment): imports `navsim` (via type hints only, no hard
dependency at runtime beyond what's already imported by the caller).
"""

from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np


def validate_trajectory(planner_name: str, trajectory) -> None:
    """Check (1): `trajectory` is a well-formed NAVSIM `Trajectory`.

    :param trajectory: a `navsim.common.dataclasses.Trajectory`.
    :raises AssertionError: if the trajectory is malformed.
    """
    poses = np.asarray(trajectory.poses)
    assert poses.ndim == 2, f"[{planner_name}] expected poses of shape (num_poses, 3), got ndim={poses.ndim}"
    assert poses.shape[-1] == 3, (
        f"[{planner_name}] expected poses with 3 coordinates (x, y, heading), got shape {poses.shape}"
    )
    assert poses.shape[0] > 0, f"[{planner_name}] trajectory has zero poses"
    assert np.all(np.isfinite(poses)), f"[{planner_name}] trajectory contains NaN/Inf values"

    sampling = trajectory.trajectory_sampling
    assert sampling.num_poses == poses.shape[0], (
        f"[{planner_name}] trajectory_sampling.num_poses={sampling.num_poses} "
        f"!= actual pose count {poses.shape[0]}"
    )


def validate_consistent_trajectory_contracts(trajectories: Dict[str, object]) -> None:
    """Check (2): all planners' raw output trajectories share the same
    shape, timestamps (trajectory_sampling), and coordinate convention
    (x, y, heading poses in ego-relative frame) at the point where they
    are handed to the evaluator (`navsim_pdm_runner.score_token`).

    :param trajectories: mapping of planner name -> `Trajectory`
        (one representative trajectory per planner, e.g. for the same
        scene token).
    """
    assert len(trajectories) >= 2, "Need at least two planners' trajectories to compare."

    names = list(trajectories.keys())
    reference_name = names[0]
    reference = trajectories[reference_name]
    ref_poses = np.asarray(reference.poses)
    ref_sampling = reference.trajectory_sampling

    for name in names[1:]:
        trajectory = trajectories[name]
        poses = np.asarray(trajectory.poses)
        sampling = trajectory.trajectory_sampling

        assert poses.shape == ref_poses.shape, (
            f"Trajectory shape mismatch: {reference_name}={ref_poses.shape} vs {name}={poses.shape}"
        )
        assert sampling.num_poses == ref_sampling.num_poses, (
            f"num_poses mismatch: {reference_name}={ref_sampling.num_poses} vs {name}={sampling.num_poses}"
        )
        assert sampling.interval_length == ref_sampling.interval_length, (
            f"interval_length mismatch: {reference_name}={ref_sampling.interval_length} "
            f"vs {name}={sampling.interval_length}"
        )
        assert sampling.time_horizon == ref_sampling.time_horizon, (
            f"time_horizon mismatch: {reference_name}={ref_sampling.time_horizon} "
            f"vs {name}={sampling.time_horizon}"
        )
        # Coordinate convention: all NAVSIM Trajectories are (x, y, heading)
        # poses in the ego-relative frame at prediction time (see
        # navsim/agents/abstract_agent.py and constant_velocity_agent.py).
        # Already covered by the shape==(..., 3) check in
        # `validate_trajectory`; nothing planner-specific to compare here
        # beyond shape + sampling.


def validate_checkpoint_loaded(planner_name: str, planner) -> None:
    """Check (3): the planner's underlying NAVSIM agent was constructed
    (and, if applicable, its checkpoint loaded) without error.

    This is a thin confirmation layer: the real enforcement happens in
    `NavsimAgentAdapter.__init__`, which calls `navsim_agent.initialize()`
    eagerly and raises immediately on failure -- by the time a `planner`
    object exists, this has already succeeded. This function exists so
    callers have one explicit, named assertion step in their logs/flow.
    """
    assert planner.navsim_agent is not None, f"[{planner_name}] has no underlying NAVSIM agent."
    try:
        num_params = sum(p.numel() for p in planner.navsim_agent.parameters())
        params_msg = f"{num_params} parameters"
    except AttributeError:
        # e.g. ConstantVelocityAgent never calls nn.Module.__init__() since
        # it is rule-based and holds no learnable state (upstream NAVSIM
        # behavior, not patched here).
        params_msg = "non-parametric (rule-based) agent"
    print(f"[validate_checkpoint_loaded] {planner_name}: OK ({params_msg}).")


def validate_same_tokens(token_sets: Dict[str, Iterable[str]]) -> List[str]:
    """Check (4): all planners were (or will be) evaluated on exactly
    the same scene tokens.

    :param token_sets: mapping of planner name -> iterable of tokens
        actually scored for that planner.
    :return: the shared, sorted token list.
    :raises AssertionError: if the token sets differ.
    """
    names = list(token_sets.keys())
    sets = {name: set(tokens) for name, tokens in token_sets.items()}
    reference_name = names[0]
    reference = sets[reference_name]

    for name in names[1:]:
        if sets[name] != reference:
            missing = reference - sets[name]
            extra = sets[name] - reference
            raise AssertionError(
                f"Token set mismatch between '{reference_name}' and '{name}': "
                f"missing={sorted(missing)[:5]}{'...' if len(missing) > 5 else ''}, "
                f"extra={sorted(extra)[:5]}{'...' if len(extra) > 5 else ''}"
            )

    return sorted(reference)
