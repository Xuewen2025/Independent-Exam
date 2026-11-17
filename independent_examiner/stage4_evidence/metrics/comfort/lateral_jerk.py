"""Bank entry `lat_jerk_rms` (lateral_smoothness, lateral_dynamics)."""

from __future__ import annotations

from independent_examiner.stage4_evidence.metrics.comfort.signals import MotionSignals, rms


def lat_jerk_rms(sig: MotionSignals) -> float:
    return rms(sig.derivative(sig.a_lat))
