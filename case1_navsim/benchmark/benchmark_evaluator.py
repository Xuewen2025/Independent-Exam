"""
case1_navsim/benchmark/benchmark_evaluator.py

Stage I: General Evaluation (idea.tex, "Stage I: General Evaluation").

    S_general = S_benchmark(pi)

This module defines the abstract benchmark-evaluator interface. Concrete
benchmark scores (e.g. PDMS, EPDMS) are implemented in pdms.py / epdms.py
and should subclass `BenchmarkEvaluator`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable

from case1_navsim.planners.planner_interface import PlannerInterface, Trajectory


@dataclass
class BenchmarkScore:
    """Result of a general evaluation run.

    `overall` corresponds to S_general. `per_sample` optionally retains
    per-trajectory/per-scenario scores S_general(xi), which are required
    by the Stage III blind-spot search (see weakness_exam/blindspot_search.py).
    """

    overall: float
    per_sample: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class BenchmarkEvaluator(ABC):
    """Abstract base class for a standard benchmark score S_benchmark.

    Concrete subclasses wrap an existing benchmark protocol (e.g. PDMS or
    EPDMS) without modifying it, per Core Contribution 1
    ("General Benchmark Compatibility").
    """

    @abstractmethod
    def evaluate(self, planner: PlannerInterface, dataset: Iterable[Any]) -> BenchmarkScore:
        """Compute S_general = S_benchmark(pi) over `dataset`.

        TODO: implement the benchmark-specific evaluation loop (run the
        planner over the dataset/simulator, aggregate the score).
        """
        raise NotImplementedError

    def score_trajectory(self, trajectory: Trajectory, reference: Any) -> float:
        """Compute S_general(xi) for a single trajectory xi.

        Required by the Stage III blind-spot search, which compares
        S_general(xi_a) and S_general(xi_b) for individual trajectories.

        TODO: implement the per-trajectory scoring function used by the
        concrete benchmark metric.
        """
        raise NotImplementedError
