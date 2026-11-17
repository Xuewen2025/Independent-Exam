"""
independent_examiner/stage5_calibration/normalizer.py

Stage 11: reference-based normalization against a FROZEN calibration set.

Reference population P_ref = scene-level observations of
{constant_velocity, ego_status_mlp, transfuser, human, pdm_closed} on the
calibration scene set. For every metric m the calibration stores the
empirical reference distribution conditioned on each scenario family c,
F_{m,c}^ref (plus the unconditional F_m^ref as a documented fallback for
families with fewer than `min_family_samples` reference values).

Normalized value of a raw observation x of metric m in family c:
    F(x) = (#{r < x} + 0.5 * #{r == x}) / n          (mid-rank percentile)
    m~   = F(x)       if higher_is_better
           1 - F(x)   if lower_is_better        -> 1 = better, 0 = worse

Freezing: a calibration file is written once (build refuses to
overwrite) and records hashes of the bank entry definitions it was built
for. Loading it with a bank whose metric definition changed is an error,
so a new planner can only ever be mapped onto the published scale -- it
can never re-shape it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from independent_examiner.registry import GOAL_EXAM_ROOT, EvidenceItem

REFERENCE_DIR = Path(__file__).resolve().parent / "reference"
CALIBRATION_VERSION = 1
REFERENCE_SOURCES = ("constant_velocity", "ego_status_mlp", "transfuser", "human", "pdm_closed")


def bank_entry_hash(item: EvidenceItem) -> str:
    """Hash of everything that defines what a metric value MEANS."""
    keys = ("metric_name", "goal", "formula_or_definition", "direction", "units", "required_signals", "params", "implementation_path")
    payload = json.dumps({k: item.raw.get(k) for k in keys}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def midrank_percentile(sorted_ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    lo = np.searchsorted(sorted_ref, x, side="left")
    hi = np.searchsorted(sorted_ref, x, side="right")
    return (lo + 0.5 * (hi - lo)) / len(sorted_ref)


class FrozenCalibration:
    def __init__(self, data: Dict[str, Any], path: Path) -> None:
        if data.get("calibration_version") != CALIBRATION_VERSION or not data.get("frozen"):
            raise ValueError(f"{path}: not a frozen v{CALIBRATION_VERSION} calibration")
        self.data = data
        self.path = path
        self.min_family_samples = int(data["min_family_samples"])

    @classmethod
    def load(cls, calibration_id: str) -> "FrozenCalibration":
        path = REFERENCE_DIR / f"{calibration_id}.json"
        with open(path) as f:
            return cls(json.load(f), path)

    @property
    def calibration_id(self) -> str:
        return self.data["calibration_id"]

    def check_bank(self, items) -> None:
        for item in items:
            if not item.implemented:
                continue
            entry = self.data["metrics"].get(item.metric_name)
            if entry is None:
                raise ValueError(f"calibration {self.calibration_id} has no reference for {item.metric_name}")
            if entry["bank_entry_sha256"] != bank_entry_hash(item):
                raise ValueError(
                    f"calibration {self.calibration_id}: definition of {item.metric_name} changed since freezing; "
                    "build a NEW calibration id instead of re-using this one"
                )

    def reference(self, metric: str, family: Optional[str]) -> Tuple[np.ndarray, str]:
        entry = self.data["metrics"][metric]
        if family is not None:
            fam = entry["families"].get(family)
            if fam is not None and len(fam) >= self.min_family_samples:
                return np.asarray(fam, dtype=np.float64), f"family:{family}"
        return np.asarray(entry["global"], dtype=np.float64), "global_fallback" if family is not None else "global"

    def normalize(self, metric: str, family: Optional[str], values: np.ndarray) -> Tuple[np.ndarray, str]:
        ref, basis = self.reference(metric, family)
        p = midrank_percentile(ref, np.asarray(values, dtype=np.float64))
        if self.data["metrics"][metric]["direction"] == "lower_is_better":
            p = 1.0 - p
        return p, basis
