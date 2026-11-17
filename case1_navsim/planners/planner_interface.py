"""
case1_navsim/planners/planner_interface.py

Defines the abstract interface that any autonomous-driving planner must
implement in order to be evaluated by the Planner Behavioral Profiling
Framework (see idea.tex, "Framework Overview" and
"Stage II: Strength Examination").

A concrete planner adapter (e.g. a benchmark-specific wrapper) should
subclass `PlannerInterface` and implement the abstract methods below.
The rest of the framework is benchmark-agnostic: it only depends on this
interface, never on a concrete benchmark's internal planner API.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Sequence


@dataclass
class Observation:
    """Planner input at a single decision point (ego state, perception,
    map, history, ...).

    The concrete fields depend on the benchmark adapter; this container
    is intentionally generic (`raw`) so benchmark-specific adapters can
    attach whatever representation their planner expects.
    """

    raw: Any
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    """A planned trajectory xi produced by a planner.

    `waypoints` is a generic sequence of poses/states; the exact
    representation (e.g. (x, y, heading, t) tuples) is benchmark-specific.
    """

    waypoints: Sequence[Any]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Scenario:
    """A driving scenario s(theta_s), see Stage III
    ("Blind-Spot Search Space").
    """

    scenario_id: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    raw: Any = None


class PlannerInterface(ABC):
    """Abstract planner pi.

    All evaluation stages (general evaluation, strength examination,
    weakness examination) interact with a planner exclusively through
    this interface, so a new planner can be evaluated by writing a single
    adapter subclass.
    """

    @abstractmethod
    def predict(self, observation: Observation) -> Trajectory:
        """Produce a planned trajectory xi given an observation.

        TODO: implement benchmark-specific inference (model forward pass,
        rule-based planner call, etc.) in a concrete subclass.
        """
        raise NotImplementedError

    @abstractmethod
    def declared_goal(self) -> str:
        """Return the planner's declared driving capability g in G
        (Stage II, "Declared Driving Goal"). The returned value should be
        a key registered in `goal_exam.goal_registry.GoalRegistry`.

        TODO: implement lookup of the planner's self-declared goal
        (e.g. read from a config/checkpoint metadata field).
        """
        raise NotImplementedError

    @abstractmethod
    def training_objective(self) -> str:
        """Return an identifier for O_train, the objective/reward/metric
        explicitly optimized during training (Stage II, "Independent Goal
        Verification").

        TODO: implement lookup of the planner's training objective
        (e.g. "route_progress", "pdms", "imitation_loss", ...).
        """
        raise NotImplementedError

    def name(self) -> str:
        """Human-readable planner identifier, used in reports."""
        return self.__class__.__name__
