"""
independent_examiner/stage4_evidence/metrics/discrepancy.py

plan_execution_discrepancy: how much the official LQR controller +
bicycle model had to change the planner's raw waypoints. Compared at
the raw waypoint times (0.5 s .. 4.0 s) in the initial ego frame.
Diagnostic evidence only (reported, never part of a goal score).
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from independent_examiner.stage2_trajectory_extraction.frames import global_to_frame
from independent_examiner.stage4_evidence.metrics.comfort.signals import signals_from_raw_poses

DISCREPANCY_METRICS = (
    "exec_ade_m",
    "exec_fde_m",
    "exec_max_lateral_dev_m",
    "exec_max_heading_err_rad",
    "exec_speed_rmse_mps",
    "exec_progress_ratio",
)


def plan_execution_discrepancy(raw_poses: np.ndarray, raw_dt: float, sim_states: np.ndarray, sim_dt: float = 0.1) -> Dict[str, float]:
    raw = np.asarray(raw_poses, dtype=np.float64)
    step = int(round(raw_dt / sim_dt))
    idx = [step * (k + 1) for k in range(len(raw))]
    sim = global_to_frame(sim_states[idx, :3], sim_states[0, :3])
    err = sim[:, :2] - raw[:, :2]
    normal = np.stack([-np.sin(raw[:, 2]), np.cos(raw[:, 2])], axis=-1)
    heading_err = np.arctan2(np.sin(sim[:, 2] - raw[:, 2]), np.cos(sim[:, 2] - raw[:, 2]))
    raw_speed = signals_from_raw_poses(raw, raw_dt).v[1:]
    sim_speed = sim_states[idx, 3]
    raw_len = np.sum(np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], raw[:, :2]]), axis=0), axis=1))
    sim_len = np.sum(np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], sim[:, :2]]), axis=0), axis=1))
    return {
        "exec_ade_m": float(np.mean(np.linalg.norm(err, axis=1))),
        "exec_fde_m": float(np.linalg.norm(err[-1])),
        "exec_max_lateral_dev_m": float(np.max(np.abs(np.sum(err * normal, axis=1)))),
        "exec_max_heading_err_rad": float(np.max(np.abs(heading_err))),
        "exec_speed_rmse_mps": float(np.sqrt(np.mean((sim_speed - raw_speed) ** 2))),
        "exec_progress_ratio": float(sim_len / raw_len) if raw_len > 0.5 else float("nan"),
    }
