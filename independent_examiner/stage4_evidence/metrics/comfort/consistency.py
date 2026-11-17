"""
independent_examiner/stage4_evidence/metrics/comfort/consistency.py -- IE v2 comfort metrics on the planner's RAW plan.

  start_accel_discontinuity  |a_plan0 - a_ego0|: does the plan start from the acceleration the vehicle has now?
                             a_plan0 = 2 (v_seg1 - v0) / dt (v_seg1 = mean planned speed over the first raw segment)
  replan_position_deviation  mean || p_now(tau) - p_prev(tau + dt) || over tau = dt .. 7 dt (overlap of the plan now
                             and the plan one frame (dt = 0.5 s) earlier), both in the global frame
  replan_speed_deviation     mean | v_now(seg) - v_prev(seg) | over the 6 common 0.5 s segments

Raw plans are (8, 3) poses (x, y, heading) at dt = 0.5 s in the frame of ego's logged pose at their own frame; the
initial state gives that pose (global x, y, heading) and the logged speed / acceleration.
"""

from __future__ import annotations

import numpy as np

from independent_examiner.stage4_evidence.metrics.common import AX, HEADING, VX


def to_global(raw_poses: np.ndarray, initial_state: np.ndarray) -> np.ndarray:
    x, y, h = initial_state[0], initial_state[1], initial_state[HEADING]
    c, s = np.cos(h), np.sin(h)
    p = raw_poses[:, :2]
    return np.c_[x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]]


def start_accel_discontinuity(raw_poses: np.ndarray, raw_dt: float, initial_state: np.ndarray) -> float:
    v0 = float(initial_state[VX])
    v_seg1 = float(np.linalg.norm(raw_poses[0, :2])) / raw_dt
    a_plan0 = 2.0 * (v_seg1 - v0) / raw_dt
    return float(abs(a_plan0 - float(initial_state[AX])))


def replan_position_deviation(raw_now, init_now, raw_prev, init_prev) -> float:
    if raw_prev is None:
        return float("nan")
    a, b = to_global(raw_now, init_now), to_global(raw_prev, init_prev)
    n = min(len(a) - 1, len(b) - 1)
    return float(np.linalg.norm(a[:n] - b[1 : n + 1], axis=1).mean())


def replan_speed_deviation(raw_now, init_now, raw_prev, init_prev, raw_dt: float = 0.5) -> float:
    if raw_prev is None:
        return float("nan")
    a, b = to_global(raw_now, init_now), to_global(raw_prev, init_prev)
    va = np.linalg.norm(np.diff(a, axis=0), axis=1) / raw_dt  # segments (k, k+1) of now: times (k+1..k+2) dt
    vb = np.linalg.norm(np.diff(b, axis=0), axis=1) / raw_dt  # segments of prev, shifted by one frame
    n = min(len(va) - 1, len(vb) - 1)
    return float(np.abs(va[:n] - vb[1 : n + 1]).mean())
