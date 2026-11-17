"""
independent_examiner/registry.py

Loaders + strict validation for the Goal Examiner's static inputs:

    Stage 0  configs/goals.yaml        -> GoalSpec       (facets, deferred facets)
    Stage 1  banks/<goal>.yaml         -> EvidenceItem   e_i = (m_i, f_i, r_i, s_i)
    Stage 2  planner_cards/<pi>.yaml   -> TrainingCard   T_pi = {O_train, L_train, M_explicit}
    Stage 6  configs/scenarios.yaml    -> scenario families per goal

Pure python (PyYAML only): importable from either environment. Any
malformed file raises immediately -- these files define what the LLM is
allowed to choose from, so they must never be silently "fixed up".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from independent_examiner.paths import IE_ROOT, PLANNER_CARDS_DIR, RESULTS_ROOT, RESULTS_SUFFIX, STAGE1_CONFIG_DIR, STAGE5_DIR, STAGE6_DIR, TOKEN_LOG_MAP

GOAL_EXAM_ROOT = IE_ROOT
GOALS_CONFIG = STAGE1_CONFIG_DIR / "goals.yaml"
SCENARIOS_CONFIG = STAGE1_CONFIG_DIR / "scenarios.yaml"
COMPOSER_CONFIG = STAGE6_DIR / "composer.yaml"
BANKS_DIR = STAGE1_CONFIG_DIR / "banks"

BANK_REQUIRED_FIELDS = (
    "metric_name",
    "goal",
    "facet",
    "description",
    "formula_or_definition",
    "direction",
    "required_signals",
    "measurement_family",
    "lineage_root",
    "applicable_scenarios",
    "implementation_path",
    "normalization_method",
    "estimated_cost",
    "status",
)
DIRECTIONS = ("higher_is_better", "lower_is_better")
STATUSES = ("implemented", "deferred")
CARD_REQUIRED_FIELDS = (
    "planner",
    "learned",
    "training_objectives",
    "training_losses",
    "explicit_metrics",
    "auxiliary_losses",
    "checkpoint_selection_criterion",
    "declared_goal",
)


class RegistryError(ValueError):
    """A static Goal Examiner input file is malformed."""


def _load_yaml(path: Path) -> Any:
    with open(path, "r") as f:
        return yaml.safe_load(f)


@dataclass
class GoalSpec:
    name: str
    description: str
    facets: List[str]
    facet_descriptions: Dict[str, str]
    deferred_facets: Dict[str, str]

    @property
    def active_facets(self) -> List[str]:
        return [f for f in self.facets if f not in self.deferred_facets]


@dataclass
class EvidenceItem:
    """One evidence bank entry e_i = (m_i, f_i, r_i, s_i) plus metadata."""

    metric_name: str
    goal: str
    facet: str
    direction: str
    measurement_family: str
    lineage_root: str
    applicable_scenarios: List[str]
    status: str
    raw: Dict[str, Any] = field(repr=False, default_factory=dict)

    @property
    def implemented(self) -> bool:
        return self.status == "implemented"

    @property
    def params(self) -> Dict[str, Any]:
        return self.raw.get("params") or {}


@dataclass
class TrainingCard:
    planner: str
    raw: Dict[str, Any] = field(repr=False, default_factory=dict)


def load_goals(path: Path = GOALS_CONFIG) -> Dict[str, GoalSpec]:
    raw = _load_yaml(path) or {}
    goals: Dict[str, GoalSpec] = {}
    for name, entry in raw.items():
        facets = list(entry.get("facets") or [])
        if not facets:
            raise RegistryError(f"goal {name!r} declares no facets")
        deferred = dict(entry.get("deferred_facets") or {})
        unknown = set(deferred) - set(facets)
        if unknown:
            raise RegistryError(f"goal {name!r}: deferred facets {sorted(unknown)} are not facets")
        goals[name] = GoalSpec(
            name=name,
            description=(entry.get("description") or "").strip(),
            facets=facets,
            facet_descriptions=dict(entry.get("facet_descriptions") or {}),
            deferred_facets={k: (v or "").strip() for k, v in deferred.items()},
        )
    return goals


def load_scenarios(path: Path = SCENARIOS_CONFIG) -> Dict[str, Any]:
    return _load_yaml(path)


def scenario_families(goal: str, scenarios_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    cfg = scenarios_cfg or load_scenarios()
    if goal not in cfg:
        raise RegistryError(f"no scenario families registered for goal {goal!r}")
    return cfg[goal]["families"]


def load_bank(goal: str, goals: Optional[Dict[str, GoalSpec]] = None) -> List[EvidenceItem]:
    goals = goals or load_goals()
    if goal not in goals:
        raise RegistryError(f"unknown goal {goal!r}")
    raw = _load_yaml(BANKS_DIR / f"{goal}.yaml") or {}
    families = scenario_families(goal)
    items: List[EvidenceItem] = []
    seen = set()
    for entry in raw.get("metrics") or []:
        missing = [k for k in BANK_REQUIRED_FIELDS if k not in entry]
        if missing:
            raise RegistryError(f"bank {goal}: entry {entry.get('metric_name')!r} missing fields {missing}")
        name = entry["metric_name"]
        if name in seen:
            raise RegistryError(f"bank {goal}: duplicate metric_name {name!r}")
        seen.add(name)
        if entry["goal"] != goal:
            raise RegistryError(f"bank {goal}: {name!r} has goal {entry['goal']!r}")
        if entry["facet"] not in goals[goal].facets:
            raise RegistryError(f"bank {goal}: {name!r} has unknown facet {entry['facet']!r}")
        if entry["direction"] not in DIRECTIONS:
            raise RegistryError(f"bank {goal}: {name!r} has invalid direction {entry['direction']!r}")
        if entry["status"] not in STATUSES:
            raise RegistryError(f"bank {goal}: {name!r} has invalid status {entry['status']!r}")
        bad_scen = set(entry["applicable_scenarios"]) - set(families)
        if bad_scen:
            raise RegistryError(f"bank {goal}: {name!r} references unknown scenarios {sorted(bad_scen)}")
        if entry["status"] == "implemented" and not entry["implementation_path"]:
            raise RegistryError(f"bank {goal}: implemented metric {name!r} has no implementation_path")
        items.append(
            EvidenceItem(
                metric_name=name,
                goal=goal,
                facet=entry["facet"],
                direction=entry["direction"],
                measurement_family=entry["measurement_family"],
                lineage_root=entry["lineage_root"],
                applicable_scenarios=list(entry["applicable_scenarios"]),
                status=entry["status"],
                raw=entry,
            )
        )
    return items


def bank_by_name(goal: str) -> Dict[str, EvidenceItem]:
    return {item.metric_name: item for item in load_bank(goal)}


def available_planner_cards() -> List[str]:
    return sorted(p.stem for p in PLANNER_CARDS_DIR.glob("*.yaml"))


def load_training_card(planner: str) -> TrainingCard:
    path = PLANNER_CARDS_DIR / f"{planner}.yaml"
    if not path.exists():
        raise RegistryError(f"no training card for planner {planner!r} at {path}")
    raw = _load_yaml(path) or {}
    missing = [k for k in CARD_REQUIRED_FIELDS if k not in raw]
    if missing:
        raise RegistryError(f"training card {planner}: missing fields {missing} (use `unknown`, never omit)")
    if raw["planner"] != planner:
        raise RegistryError(f"training card {path} declares planner {raw['planner']!r}")
    return TrainingCard(planner=planner, raw=raw)


def load_composer_config(path: Path = COMPOSER_CONFIG) -> Dict[str, Any]:
    return _load_yaml(path)


SPLIT_RESULT_DIRS = {
    # split -> (goal_exam results dir, general_eval results dir), under RESULTS_ROOT (independent_examiner/paths.py)
    "debug": ("goal_exam_debug", "general_eval_debug"),
    "navtest": ("goal_exam", "general_eval"),  # 630-scene / 10-log subset
    "navtest_full": ("goal_exam_full", "general_eval_full"),  # full official navtest
}
SPLITS = tuple(SPLIT_RESULT_DIRS)


def goal_exam_results_dir(split: str) -> Path:
    return RESULTS_ROOT / (SPLIT_RESULT_DIRS[split][0] + RESULTS_SUFFIX)


def general_eval_results_dir(split: str) -> Path:
    return RESULTS_ROOT / SPLIT_RESULT_DIRS[split][1]


SCENE_SPLITS_DIR = STAGE5_DIR / "scene_splits"


def load_scene_split(split_id: str) -> Dict[str, Any]:
    data = _load_yaml(SCENE_SPLITS_DIR / f"{split_id}.yaml")
    if not data.get("frozen") or data.get("split_id") != split_id:
        raise RegistryError(f"scene split {split_id!r} is not a frozen split file")
    overlap = set(data["logs"]["calibration"]) & set(data["logs"]["evaluation"])
    if overlap:
        raise RegistryError(f"scene split {split_id!r}: logs on both sides {sorted(overlap)}")
    return data


def split_tokens(split_id: str, side: str, tokens) -> List[str]:
    """Subset of `tokens` whose log belongs to `side` ('calibration' | 'evaluation')."""
    import json

    with open(TOKEN_LOG_MAP) as f:
        token_to_log = json.load(f)["token_to_log"]
    logs = set(load_scene_split(split_id)["logs"][side])
    missing = [t for t in tokens if t not in token_to_log]
    if missing:
        raise RegistryError(f"{len(missing)} tokens have no navtest log mapping (e.g. {missing[0]})")
    return sorted(t for t in tokens if token_to_log[t] in logs)
