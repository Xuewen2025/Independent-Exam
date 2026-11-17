"""
case1_navsim/planners/registry.py

Config-driven planner registry: resolves a `planner: <key>` value (e.g.
from a YAML config or a `--planner` CLI flag) to a constructed
`PlannerInterface` instance, per case1_navsim/planners/planners.yaml.

    planner: constant_velocity
    planner: ego_status_mlp
    planner: transfuser

This is the only place that maps a planner name to a Python class; new
planners are added by adding an entry to case1_navsim/planners/planners.yaml plus an
adapter module under planners/, without touching any evaluation code.

IMPORTANT (environment): building a NAVSIM-backed planner requires the
`navsim` conda environment (the adapter modules import `navsim`); this
module itself only needs PyYAML.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from case1_navsim.planners.planner_interface import PlannerInterface

DEFAULT_PLANNERS_CONFIG = Path(__file__).resolve().parent / "planners.yaml"


def load_planner_registry_config(path: Path = DEFAULT_PLANNERS_CONFIG) -> Dict[str, Any]:
    """Load the `planners:` mapping from case1_navsim/planners/planners.yaml."""
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}
    return raw.get("planners", {})


def available_planners(config: Optional[Dict[str, Any]] = None) -> List[str]:
    """List the planner keys registered in case1_navsim/planners/planners.yaml."""
    return sorted((config or load_planner_registry_config()).keys())


def _resolve_builder(dotted_path: str):
    """Import `module.sub.Class` given `"module.sub.Class"`."""
    module_path, _, attr = dotted_path.rpartition(".")
    if not module_path:
        raise ValueError(f"Invalid builder path {dotted_path!r}; expected 'module.ClassName'.")
    module = importlib.import_module(module_path)
    return getattr(module, attr)


def build_planner(name: str, config: Optional[Dict[str, Any]] = None) -> PlannerInterface:
    """Construct the `PlannerInterface`-conforming planner registered
    under `name`.

    For planners with a checkpoint entry, this passes `checkpoint_path`
    to the adapter's constructor, which loads it immediately (so
    checkpoint-loading failures surface here, before any evaluation
    begins -- see `planners/navsim_agent_adapter.py`).
    """
    config = config or load_planner_registry_config()
    if name not in config:
        raise KeyError(f"Unknown planner {name!r}. Available planners: {available_planners(config)}")

    entry = config[name]
    builder = _resolve_builder(entry["builder"])
    checkpoint = entry.get("checkpoint")

    print(f"[planners.registry] Building planner '{name}': {entry.get('description', '').strip()}")
    if checkpoint is not None:
        print(
            f"[planners.registry]   checkpoint: {checkpoint['file_name']} "
            f"(seed {checkpoint['seed']}, sha256={checkpoint['sha256'][:12]}...) "
            f"from {checkpoint['source_url']}"
        )
        return builder(checkpoint_path=checkpoint["path"])
    return builder()
