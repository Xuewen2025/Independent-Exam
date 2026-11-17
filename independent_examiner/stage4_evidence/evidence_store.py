"""
independent_examiner/stage4_evidence/evidence_store.py

Read-only access to the deterministic evidence produced by
independent_examiner/stage4_evidence/compute_goal_evidence.py (raw per-scene values + scenario tags).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import yaml

from independent_examiner.paths import STAGE1_CONFIG_DIR

GATE_CONFIG = STAGE1_CONFIG_DIR / "progress_gate.yaml"  # IE v2 only (absent in v1)


def load_progress_gate() -> Optional[dict]:
    if not GATE_CONFIG.exists():
        return None
    with open(GATE_CONFIG) as f:
        return yaml.safe_load(f)


class EvidenceStore:
    def __init__(self, results_dir: Path, tokens: Optional[Sequence[str]] = None) -> None:
        """`tokens` restricts the store to a subset of scenes (e.g. one side of a scene split)."""
        self.results_dir = Path(results_dir)
        with open(self.results_dir / "scene_tags.json") as f:
            tags = json.load(f)
        self.tagger_version = tags["tagger_version"]
        self.tags: Dict[str, Dict[str, List[str]]] = tags["tags"]
        self.all_tokens = sorted(self.tags)
        if tokens is not None:
            unknown = set(tokens) - set(self.all_tokens)
            if unknown:
                raise RuntimeError(f"{len(unknown)} requested tokens have no evidence")
        self.tokens = sorted(tokens) if tokens is not None else self.all_tokens
        self._cache: Dict[str, Dict[str, np.ndarray]] = {}
        self.gate = load_progress_gate()

    def sources(self) -> List[str]:
        return sorted(p.stem for p in (self.results_dir / "evidence").glob("*.csv"))

    def values(self, source: str) -> Dict[str, np.ndarray]:
        """{column: array aligned with self.tokens}."""
        if source not in self._cache:
            with open(self.results_dir / "evidence" / f"{source}.csv") as f:
                rows = {r["scene_token"]: r for r in csv.DictReader(f)}
            if sorted(rows) != self.all_tokens:
                raise RuntimeError(f"evidence/{source}.csv scene set differs from scene_tags.json")
            cols = [c for c in next(iter(rows.values())) if c != "scene_token"]
            vals = {c: np.array([float(rows[t][c]) for t in self.tokens]) for c in cols}
            if self.gate is not None:  # IE v2 progress gate: every exam metric is undefined where the task is not completed
                passed = self.gate_pass(vals)
                for c in cols:
                    if not c.startswith(("gate__", "raw__", "exec_")):
                        vals[c] = np.where(passed, vals[c], np.nan)
                vals["gate__pass"] = passed.astype(float)
            self._cache[source] = vals
        return self._cache[source]

    def gate_pass(self, vals: Dict[str, np.ndarray]) -> np.ndarray:
        g = self.gate
        no_task = vals["gate__human_length_m"] < g["min_reference_length_m"]
        return no_task | (np.nan_to_num(vals["gate__progress_ratio"], nan=0.0) >= g["min_ratio"])

    def pass_rate(self, source: str) -> float:
        """IE v2: share of scenes where the progress gate passes for `source` (1.0 without a gate)."""
        if self.gate is None:
            return 1.0
        return float(self.values(source)["gate__pass"].mean())

    def family_mask(self, goal: str, family: str) -> np.ndarray:
        return np.array([family in self.tags[t][goal] for t in self.tokens])
