"""Bank entry `curvature_variation` (oscillation, path_geometry)."""

from __future__ import annotations

import numpy as np

from independent_examiner.stage4_evidence.metrics.comfort.signals import MotionSignals


def curvature_variation(sig: MotionSignals, min_speed: float = 1.0, min_samples: int = 5) -> float:
    moving = np.abs(sig.v) >= min_speed
    if moving.sum() < min_samples:
        return float("nan")
    kappa = sig.yaw_rate[moving] / sig.v[moving]
    return float(np.std(kappa))
