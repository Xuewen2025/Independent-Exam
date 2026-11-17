"""Bank entry `lon_jerk_rms` (longitudinal_smoothness, longitudinal_dynamics)."""

from __future__ import annotations

from independent_examiner.stage4_evidence.metrics.comfort.signals import MotionSignals, rms


def lon_jerk_rms(sig: MotionSignals) -> float:
    return rms(sig.derivative(sig.a_lon))
