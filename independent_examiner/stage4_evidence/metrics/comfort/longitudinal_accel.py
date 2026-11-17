"""Bank entries `lon_accel_rms`, `peak_braking` (longitudinal_smoothness, longitudinal_dynamics)."""

from __future__ import annotations

import numpy as np

from independent_examiner.stage4_evidence.metrics.comfort.signals import MotionSignals, rms


def lon_accel_rms(sig: MotionSignals) -> float:
    return rms(sig.a_lon)


def peak_braking(sig: MotionSignals) -> float:
    return float(np.max(np.maximum(-sig.a_lon, 0.0)))
