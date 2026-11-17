"""Bank entry `heading_jitter` (oscillation, path_geometry):
total variation of yaw rate minus its net change, i.e. only the
back-and-forth part of the steering."""

from __future__ import annotations

import numpy as np

from independent_examiner.stage4_evidence.metrics.comfort.signals import MotionSignals


def heading_jitter(sig: MotionSignals) -> float:
    w = sig.yaw_rate
    return float(np.sum(np.abs(np.diff(w))) - abs(w[-1] - w[0]))
