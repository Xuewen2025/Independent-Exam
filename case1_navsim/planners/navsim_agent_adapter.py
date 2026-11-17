"""
case1_navsim/planners/navsim_agent_adapter.py

Adapts a native NAVSIM `AbstractAgent` (e.g. `ConstantVelocityAgent`,
`EgoStatusMLPAgent`, `TransfuserAgent`) to our generic
`planner.planner_interface.PlannerInterface`, so NAVSIM agents can be
driven by the rest of the Planner Behavioral Profiling Framework
(goal_exam/, weakness_exam/, profiling/) without those modules needing
to know anything about NAVSIM's own types.

IMPORTANT (environment): this module imports `navsim`, which is only
installed in the dedicated `navsim` conda environment, not in the plain
venv used for the rest of the framework. See
case1_navsim/dataset/install_navsim.sh and README.md.
"""

from __future__ import annotations

import functools
import os
from typing import Any, Optional

import torch
from navsim.agents.abstract_agent import AbstractAgent as NavsimAbstractAgent

from case1_navsim.planners.planner_interface import Observation, PlannerInterface, Trajectory


class NavsimAgentAdapter(PlannerInterface):
    """Wraps a NAVSIM `AbstractAgent` instance as a `PlannerInterface`.

    `Observation.raw` is expected to hold a NAVSIM `AgentInput` (as
    returned by `navsim.common.dataloader.SceneLoader.get_agent_input_from_token`).
    If the wrapped agent requires scene ground truth (`requires_scene=True`,
    e.g. a privileged/human agent), `Observation.metadata["scene"]` must
    additionally hold the corresponding NAVSIM `Scene` object.
    """

    def __init__(
        self,
        navsim_agent: NavsimAbstractAgent,
        declared_goal: str = "None",
        training_objective: str = "none",
    ) -> None:
        """
        :param navsim_agent: the native NAVSIM agent to wrap.
        :param declared_goal: this planner's declared capability g in G
            (Stage II, "Declared Driving Goal"). Use "None" for agents
            that make no behavioral claim beyond general driving ability
            (e.g. naive kinematic baselines).
        :param training_objective: identifier for O_train (Stage II,
            "Independent Goal Verification"). Use "none" for non-learned
            agents.
        """
        self.navsim_agent = navsim_agent
        self._declared_goal = declared_goal
        self._training_objective = training_objective

        # "Checkpoint loading succeeds before evaluation begins": fail
        # loudly and immediately at construction time, with a message
        # that names the agent, rather than letting a cryptic torch error
        # surface later mid-evaluation.
        try:
            self.navsim_agent.initialize()
        except Exception as exc:  # noqa: BLE001 - re-raised with context below
            raise RuntimeError(
                f"Failed to initialize/load checkpoint for {navsim_agent.__class__.__name__}: {exc}"
            ) from exc

        try:
            num_params = sum(p.numel() for p in self.navsim_agent.parameters())
            params_msg = f"{num_params} parameters"
        except AttributeError:
            # Some official agents (e.g. ConstantVelocityAgent) never call
            # `torch.nn.Module.__init__()` since they hold no learnable
            # state; `.parameters()` is then unavailable. This is upstream
            # NAVSIM behavior we deliberately do not patch.
            params_msg = "non-parametric (rule-based) agent"
        self.device = self._place_on_device(self.navsim_agent)
        print(f"[NavsimAgentAdapter] {navsim_agent.name()} initialized successfully ({params_msg}, device={self.device}).")

    @staticmethod
    def _place_on_device(agent: NavsimAbstractAgent) -> str:
        """Run learned agents on the GPU (env PLANNER_DEVICE overrides; default cuda when available).

        Upstream `AbstractAgent.compute_trajectory` builds CPU features and calls
        `.numpy()` on the prediction, so `forward` is wrapped to move inputs to the
        device and predictions back to the CPU; nothing else in the agent changes.
        """
        device = os.environ.get("PLANNER_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        if device == "cpu" or not isinstance(agent, torch.nn.Module) or not any(True for _ in agent.parameters()):
            return "cpu"
        # cuDNN autotuning picks kernels per run; disable it so repeated passes (general_eval vs.
        # extraction) give the same trajectories.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        agent.to(device)
        forward = agent.forward

        def to(x, dev):
            if isinstance(x, torch.Tensor):
                return x.to(dev)
            if isinstance(x, dict):
                return {k: to(v, dev) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return type(x)(to(v, dev) for v in x)
            return x

        @functools.wraps(forward)
        def forward_on_device(features, *args, **kwargs):
            return to(forward(to(features, device), *args, **kwargs), "cpu")

        agent.forward = forward_on_device
        return device

    def predict(self, observation: Observation) -> Trajectory:
        """Inherited, see superclass.

        Delegates to the wrapped NAVSIM agent's `compute_trajectory`,
        then repackages the result as our generic `Trajectory`.
        """
        agent_input = observation.raw
        if self.navsim_agent.requires_scene:
            scene = observation.metadata.get("scene")
            if scene is None:
                raise ValueError(
                    f"{self.navsim_agent.name()} requires scene ground truth "
                    "(requires_scene=True); pass it via observation.metadata['scene']."
                )
            navsim_trajectory = self.navsim_agent.compute_trajectory(agent_input, scene)
        else:
            navsim_trajectory = self.navsim_agent.compute_trajectory(agent_input)

        return Trajectory(
            waypoints=navsim_trajectory.poses,
            metadata={"navsim_trajectory_sampling": navsim_trajectory.trajectory_sampling},
        )

    def declared_goal(self) -> str:
        """Inherited, see superclass."""
        return self._declared_goal

    def training_objective(self) -> str:
        """Inherited, see superclass."""
        return self._training_objective

    def name(self) -> str:
        """Inherited, see superclass."""
        return self.navsim_agent.name()
