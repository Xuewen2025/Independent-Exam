"""Bank entry `lat_accel_rms` (lateral_smoothness, lateral_dynamics)."""

from __future__ import annotations

import numpy as np

from independent_examiner.stage4_evidence.metrics.comfort.signals import MotionSignals, rms


def lat_accel_rms(sig: MotionSignals) -> float:
    return rms(sig.a_lat)


def lat_accel_peak(sig: MotionSignals) -> float:
    """IE v2: max_t |v * yaw_rate| -- passengers react to peaks, not only to the average."""
    return float(np.max(np.abs(sig.a_lat)))
