"""
case1_navsim/benchmark/records.py

Structured per-scene and per-experiment records for Stage I: General
Evaluation. Pure data containers -- no scoring logic lives here (see
general_eval/navsim_pdm_runner.py / general_eval/pdms.py for that).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, List, Optional


@dataclass
class GeneralEvalRecord:
    """One row of the conventional, pre-strength/weakness general
    evaluation: the OFFICIAL NAVSIM v1.1 PDM Score and its official
    sub-metric components, for one (planner, scene) pair.

    Field values are taken directly from the official
    `navsim.common.dataclasses.PDMResults` returned by
    `navsim.evaluate.pdm_score.pdm_score` (see
    `general_eval/navsim_pdm_runner.score_token`) -- nothing here is
    recomputed or redefined:

        pdms                      <- PDMResults.score
        no_collision              <- PDMResults.no_at_fault_collisions
        drivable_area_compliance  <- PDMResults.drivable_area_compliance
        time_to_collision         <- PDMResults.time_to_collision_within_bound
        ego_progress              <- PDMResults.ego_progress
        comfort                   <- PDMResults.comfort
    """

    scene_token: str
    planner_name: str
    pdms: float
    no_collision: float
    drivable_area_compliance: float
    time_to_collision: float
    ego_progress: float
    comfort: float

    log_name: Optional[str] = None
    timestamp: Optional[int] = None

    # Intentionally left unpopulated at this stage (per project decision:
    # CSV rows stay scalar-only; see README "General Evaluation module").
    # Kept as named fields -- rather than omitted -- so a later stage can
    # opt in (e.g. saving to a side .npz keyed by scene_token) without
    # changing this schema.
    planner_trajectory: Optional[Any] = None
    executed_or_simulated_trajectory: Optional[Any] = None

    def to_csv_row(self) -> dict:
        """Flat dict for `csv.DictWriter`. Excludes the (currently always
        `None`) trajectory fields, which have no CSV-scalar representation.
        """
        return {
            "scene_token": self.scene_token,
            "planner_name": self.planner_name,
            "pdms": self.pdms,
            "no_collision": self.no_collision,
            "drivable_area_compliance": self.drivable_area_compliance,
            "time_to_collision": self.time_to_collision,
            "ego_progress": self.ego_progress,
            "comfort": self.comfort,
            "log_name": self.log_name,
            "timestamp": self.timestamp,
        }

    @staticmethod
    def csv_fieldnames() -> List[str]:
        return [
            "scene_token",
            "planner_name",
            "pdms",
            "no_collision",
            "drivable_area_compliance",
            "time_to_collision",
            "ego_progress",
            "comfort",
            "log_name",
            "timestamp",
        ]


@dataclass
class ReproducibilityMetadata:
    """Everything needed to reproduce one planner's general-evaluation run
    (requirement: "for every experiment save ...").
    """

    navsim_git_commit: Optional[str]
    navsim_git_tag: Optional[str]
    planner_name: str
    planner_class: str
    checkpoint_path: Optional[str]
    checkpoint_sha256: Optional[str]
    checkpoint_sha256_matches_registry: Optional[bool]
    evaluation_split: str
    scene_filter_log_names: List[str]
    number_of_scenes: int
    random_seed: int
    date_utc: str
    command: str

    def to_dict(self) -> dict:
        return asdict(self)
