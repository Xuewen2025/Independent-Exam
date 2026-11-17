"""
independent_examiner/stage4_evidence/metrics/comfort/signals.py

Comfort metrics operate on 1-D motion signals, so the same functions run
on both trajectory views:
  - pdm_simulated: v, a_lon, yaw_rate read straight from the official
    simulator state (dt = 0.1 s)  -> exam evidence;
  - planner_raw:   finite differences of the planner's own waypoints
    (dt = 0.5 s)                  -> diagnostic only, never scored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from independent_examiner.stage4_evidence.metrics.common import AX, VX, YAW_RATE


@dataclass
class MotionSignals:
    v: np.ndarray  # longitudinal speed [m/s]
    a_lon: np.ndarray  # longitudinal acceleration [m/s^2]
    yaw_rate: np.ndarray  # [rad/s]
    dt: float

    @property
    def a_lat(self) -> np.ndarray:
        return self.v * self.yaw_rate

    def derivative(self, x: np.ndarray) -> np.ndarray:
        return np.gradient(x, self.dt)


def signals_from_sim_states(states: np.ndarray, dt: float = 0.1) -> MotionSignals:
    return MotionSignals(v=states[:, VX], a_lon=states[:, AX], yaw_rate=states[:, YAW_RATE], dt=dt)


def signals_from_raw_poses(raw_poses: np.ndarray, dt: float) -> MotionSignals:
    """Waypoints (P, 3) in ego frame, prepended with the origin pose at t=0."""
    poses = np.vstack([np.zeros((1, 3)), np.asarray(raw_poses, dtype=np.float64)])
    heading = np.unwrap(poses[:, 2])
    dx = np.gradient(poses[:, 0], dt)
    dy = np.gradient(poses[:, 1], dt)
    v = dx * np.cos(heading) + dy * np.sin(heading)  # signed speed along heading
    return MotionSignals(v=v, a_lon=np.gradient(v, dt), yaw_rate=np.gradient(heading, dt), dt=dt)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))
