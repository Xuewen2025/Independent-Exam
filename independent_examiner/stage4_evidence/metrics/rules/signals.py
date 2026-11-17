"""
independent_examiner/stage4_evidence/metrics/rules/signals.py -- signal_compliance facet (IE v2).

  red_light_violation    1 if ego's front-bumper point enters a lane connector (matched by direction) while it
                         shows red, unless ego was already on that connector at t=0; else 0
  red_light_entry_speed  ego speed at the first violating sample, 0 if none

Traffic-light status: logged per connector at 2 Hz (t = 0 .. 4 s); at a 10 Hz sample t the latest logged status
<= t applies.
"""

from __future__ import annotations

import numpy as np

from independent_examiner.stage4_evidence.metrics.common import HEADING, VX
from independent_examiner.stage4_evidence.metrics.rules.lanes import query_lanes


def _first_violation(states: np.ndarray, rc: dict, ego_dims, max_heading_diff_deg: float):
    kinds = rc["lane_kind"]
    if not len(kinds) or not rc["red"].any():
        return None
    h = states[:, HEADING]
    front = states[:, :2] + float(ego_dims[0]) * np.c_[np.cos(h), np.sin(h)]
    on = query_lanes(rc, front, h).matched(np.deg2rad(max_heading_diff_deg), kinds, allowed_kinds=(1,))
    T = len(states)
    k = np.minimum((np.arange(T) * 0.1 / 0.5 + 1e-6).astype(int), rc["red"].shape[1] - 1)
    start = on[0]
    for t in range(T):
        c = on[t]
        if c >= 0 and c != start and rc["red"][c, k[t]]:
            return t
    return None


def red_light_violation(states, rc, ego_dims, max_heading_diff_deg: float = 45.0) -> float:
    return float(_first_violation(states, rc, ego_dims, max_heading_diff_deg) is not None)


def red_light_entry_speed(states, rc, ego_dims, max_heading_diff_deg: float = 45.0) -> float:
    t = _first_violation(states, rc, ego_dims, max_heading_diff_deg)
    return 0.0 if t is None else float(max(states[t, VX], 0.0))
