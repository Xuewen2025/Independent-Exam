"""
independent_examiner/stage4_evidence/metrics/rules/speed.py -- speed_compliance facet (IE v2).

  speed_excess_max    max_t max(0, v(t) - limit(t))
  overspeed_distance  sum_t max(0, v(t) - limit(t)) * dt

limit(t) = posted limit of the lane / connector the rear axle is on (matched by direction); samples on a lane
without a posted limit are skipped; NaN if no sample has one.
"""

from __future__ import annotations

import numpy as np

from independent_examiner.stage4_evidence.metrics.common import HEADING, VX
from independent_examiner.stage4_evidence.metrics.rules.lanes import query_lanes


def _excess(states: np.ndarray, rc: dict, max_heading_diff_deg: float) -> np.ndarray:
    if not len(rc["lane_kind"]):
        return np.array([])
    on = query_lanes(rc, states[:, :2], states[:, HEADING]).matched(np.deg2rad(max_heading_diff_deg), rc["lane_kind"])
    lim = np.where(on >= 0, rc["speed_limit"][np.maximum(on, 0)], np.nan)
    ok = np.isfinite(lim)
    return np.maximum(states[ok, VX] - lim[ok], 0.0)


def speed_excess_max(states, rc, max_heading_diff_deg: float = 45.0, dt: float = 0.1) -> float:
    e = _excess(states, rc, max_heading_diff_deg)
    return float(e.max()) if len(e) else float("nan")


def overspeed_distance(states, rc, max_heading_diff_deg: float = 45.0, dt: float = 0.1) -> float:
    e = _excess(states, rc, max_heading_diff_deg)
    return float(e.sum() * dt) if len(e) else float("nan")
