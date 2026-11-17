"""
independent_examiner/stage4_evidence/metrics/safety/risk_exposure.py -- bank entry `proximity_risk_exposure`
(risk_exposure, continuous_field): (1/T) sum_t sum_a exp(-d_{t,a} / sigma).
"""

from __future__ import annotations

import numpy as np

from independent_examiner.stage4_evidence.metrics.common import SceneEvidenceInputs


def proximity_risk_exposure(inp: SceneEvidenceInputs, sigma_m: float = 2.0, radius_m: float = 30.0) -> float:
    if inp.num_agents == 0:
        return 0.0
    d = inp.distance
    field = np.where(~np.isnan(d) & (d <= radius_m), np.exp(-np.nan_to_num(d, nan=np.inf) / sigma_m), 0.0)
    return float(field.sum(axis=0).mean())
