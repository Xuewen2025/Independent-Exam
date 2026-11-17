"""
case1_navsim/planners/navsim_constant_velocity_planner.py

Concrete `PlannerInterface` adapter wrapping NAVSIM's official,
non-learned `ConstantVelocityAgent` baseline. Used to validate the
Stage I (General Evaluation) reproduction pipeline against the official
NAVSIM v1.1 PDM Score, before any real/learned planner is compared.

IMPORTANT (environment): this module imports `navsim`; run it inside
the dedicated `navsim` conda environment (see case1_navsim/dataset/install_navsim.sh).
"""

from __future__ import annotations

from navsim.agents.constant_velocity_agent import ConstantVelocityAgent

from case1_navsim.planners.navsim_agent_adapter import NavsimAgentAdapter


class NavsimConstantVelocityPlanner(NavsimAgentAdapter):
    """Naive constant-velocity, constant-heading baseline.

    This agent is not learned and makes no behavioral claim: it has no
    declared strength (Stage II does not meaningfully apply) and no
    training objective. It exists purely as a known-good "one valid
    agent" to smoke-test the official PDM Score reproduction pipeline
    (idea.tex pipeline, Stage I).
    """

    def __init__(self) -> None:
        super().__init__(
            navsim_agent=ConstantVelocityAgent(),
            declared_goal="None",
            training_objective="none",
        )
