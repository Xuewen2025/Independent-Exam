"""
independent_examiner/stage4_evidence/metrics/safety/clearance.py -- bank entry `min_clearance` (risk_exposure, spatial_geometry).
"""

from __future__ import annotations

import numpy as np

from independent_examiner.stage4_evidence.metrics.common import SceneEvidenceInputs


def min_clearance(inp: SceneEvidenceInputs, cap_m: float = 10.0) -> float:
    return float(min(cap_m, np.min(inp.min_distance_per_step(default=cap_m))))
