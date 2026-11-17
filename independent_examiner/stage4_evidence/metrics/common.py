"""
independent_examiner/stage4_evidence/metrics/common.py

Shared, deterministic geometry/kinematics for the Goal Examiner metrics
(pure numpy + shapely>=2; no navsim import, runs in either environment).

`SceneEvidenceInputs` bundles one (scene, trajectory source) pair:
  - the ego motion: `pdm_simulated` states (41 x StateIndex, global frame)
  - the planner-independent scene context (goal_exam/extraction/scene_context.py)
and lazily caches the expensive shared pieces (footprint polygons,
ego-agent distance matrix) so every metric reads the same numbers.
"""

from __future__ import annotations

from functools import cached_property
from typing import Iterable, Optional

import numpy as np
import shapely

# Indices of navsim's pdm_planner StateIndex (duplicated as plain ints so
# this module stays navsim-free; asserted against navsim in
# goal_exam/extraction tests / scripts).
X, Y, HEADING, VX, VY, AX, AY, STEER, STEER_RATE, YAW_RATE, YAW_ACC = range(11)

DEFAULT_INTERACTIVE_TYPES = ("VEHICLE", "PEDESTRIAN", "BICYCLE")


def box_corners(cx, cy, heading, half_length, half_width) -> np.ndarray:
    """(..., 4, 2) corners of oriented boxes."""
    cx, cy, heading = np.broadcast_arrays(np.asarray(cx, float), np.asarray(cy, float), np.asarray(heading, float))
    c, s = np.cos(heading), np.sin(heading)
    local = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], dtype=float) * [half_length, half_width]
    x = cx[..., None] + c[..., None] * local[:, 0] - s[..., None] * local[:, 1]
    y = cy[..., None] + s[..., None] * local[:, 0] + c[..., None] * local[:, 1]
    return np.stack([x, y], axis=-1)


def ego_footprint_corners(xyh: np.ndarray, ego_dims: np.ndarray) -> np.ndarray:
    """Ego corners from REAR-AXLE poses (T, 3) and [front_length, rear_length, width]."""
    front, rear, width = ego_dims
    offset = (front - rear) / 2.0
    cx = xyh[:, 0] + offset * np.cos(xyh[:, 2])
    cy = xyh[:, 1] + offset * np.sin(xyh[:, 2])
    return box_corners(cx, cy, xyh[:, 2], (front + rear) / 2.0, width / 2.0)


def polygons_from_corners(corners: np.ndarray) -> np.ndarray:
    """shapely Polygon array of shape corners.shape[:-2]; None where any coord is NaN."""
    flat = corners.reshape(-1, 4, 2)
    valid = ~np.isnan(flat).any(axis=(1, 2))
    out = np.full(flat.shape[0], None, dtype=object)
    if valid.any():
        out[valid] = shapely.polygons(flat[valid])
    return out.reshape(corners.shape[:-2])


def ego_velocity_global(states: np.ndarray) -> np.ndarray:
    """(T, 2) global-frame ego velocity from body-frame rear-axle velocity."""
    c, s = np.cos(states[:, HEADING]), np.sin(states[:, HEADING])
    vx, vy = states[:, VX], states[:, VY]
    return np.stack([c * vx - s * vy, s * vx + c * vy], axis=-1)


def agent_centers(corners: np.ndarray) -> np.ndarray:
    return corners.mean(axis=-2)


def agent_velocities(centers: np.ndarray, dt: float) -> np.ndarray:
    """(A, T, 2) finite-difference velocities; NaN where a neighbour sample is missing."""
    vel = np.full_like(centers, np.nan)
    if centers.shape[1] < 2:
        return vel
    fwd = (centers[:, 1:] - centers[:, :-1]) / dt
    vel[:, 1:-1] = 0.5 * (fwd[:, 1:] + fwd[:, :-1])
    # one-sided differences at the ends and next to gaps
    vel[:, 0] = fwd[:, 0]
    vel[:, -1] = fwd[:, -1]
    gap_fill = np.isnan(vel[:, 1:-1]).any(-1)
    left_ok = ~np.isnan(fwd[:, :-1]).any(-1)
    right_ok = ~np.isnan(fwd[:, 1:]).any(-1)
    use_left = gap_fill & left_ok
    use_right = gap_fill & ~left_ok & right_ok
    inner = vel[:, 1:-1]
    inner[use_left] = fwd[:, :-1][use_left]
    inner[use_right] = fwd[:, 1:][use_right]
    return vel


def box_dims(corners: np.ndarray) -> np.ndarray:
    """(A, 2) [length, width] per agent from its first valid footprint."""
    out = np.full((corners.shape[0], 2), np.nan)
    for a in range(corners.shape[0]):
        valid = np.where(~np.isnan(corners[a]).any(axis=(1, 2)))[0]
        if len(valid) == 0:
            continue
        c = corners[a, valid[0]]
        e1 = np.linalg.norm(c[1] - c[0])
        e2 = np.linalg.norm(c[2] - c[1])
        out[a] = [max(e1, e2), min(e1, e2)]
    return out


def box_axis_heading(corners: np.ndarray) -> np.ndarray:
    """(A, T) undirected heading of the long box axis (mod pi)."""
    e1 = corners[..., 1, :] - corners[..., 0, :]
    e2 = corners[..., 2, :] - corners[..., 1, :]
    long_edge = np.where((np.linalg.norm(e1, axis=-1) >= np.linalg.norm(e2, axis=-1))[..., None], e1, e2)
    return np.mod(np.arctan2(long_edge[..., 1], long_edge[..., 0]), np.pi)


def wrap_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))


def undirected_angle_diff(a, b):
    d = np.abs(np.mod(np.asarray(a) - np.asarray(b), np.pi))
    return np.minimum(d, np.pi - d)


class SceneEvidenceInputs:
    """One (scene, trajectory source) pair, with cached shared geometry."""

    def __init__(
        self,
        sim_states: np.ndarray,
        context: dict,
        interactive_types: Iterable[str] = DEFAULT_INTERACTIVE_TYPES,
        ego_dt: float = 0.1,
    ) -> None:
        self.states = np.asarray(sim_states, dtype=np.float64)
        self.ctx = context
        self.ego_dt = ego_dt
        self.agent_dt = float(context["dt_s"])
        if abs(self.ego_dt - self.agent_dt) > 1e-9:
            raise ValueError("ego and agent sampling intervals differ; metrics assume a shared time grid")
        self.T = self.states.shape[0]
        types = np.asarray(context["agent_types"]).astype(str)
        corners = context["agent_corners"]
        keep = np.isin(types, list(interactive_types))
        keep &= ~np.isin(np.asarray(context["agent_tokens"]).astype(str), np.asarray(context["collided_tokens"]).astype(str))
        self._all_corners = corners[keep]
        self.agent_types = types[keep]
        # Drop agents overlapping ego already at t=0 (log artifacts; mirrors
        # the official scorer's collided_track_ids handling).
        if len(self.agent_types):
            overlap0 = shapely.intersects(self.ego_polygons[0], polygons_from_corners(self._all_corners[:, 0]))
            overlap0 = np.asarray(overlap0, dtype=bool)
        else:
            overlap0 = np.zeros(0, dtype=bool)
        self.agent_corners = self._all_corners[~overlap0]
        self.agent_types = self.agent_types[~overlap0]
        self.num_agents = len(self.agent_types)

    # --- ego -------------------------------------------------------------
    @cached_property
    def ego_corners(self) -> np.ndarray:
        return ego_footprint_corners(self.states[:, :3], self.ctx["ego_dims"])

    @cached_property
    def ego_polygons(self) -> np.ndarray:
        return polygons_from_corners(self.ego_corners)

    @cached_property
    def ego_velocity(self) -> np.ndarray:
        return ego_velocity_global(self.states)

    @property
    def ego_speed(self) -> np.ndarray:
        return self.states[:, VX]

    @property
    def ego_lon_accel(self) -> np.ndarray:
        return self.states[:, AX]

    @property
    def ego_yaw_rate(self) -> np.ndarray:
        return self.states[:, YAW_RATE]

    # --- agents -----------------------------------------------------------
    @cached_property
    def agent_centers(self) -> np.ndarray:
        return agent_centers(self.agent_corners)

    @cached_property
    def agent_velocity(self) -> np.ndarray:
        return agent_velocities(self.agent_centers, self.agent_dt)

    @cached_property
    def agent_dims(self) -> np.ndarray:
        return box_dims(self.agent_corners)

    @cached_property
    def agent_polygons(self) -> np.ndarray:
        return polygons_from_corners(self.agent_corners)

    @cached_property
    def distance(self) -> np.ndarray:
        """(A, T_ego) ego-agent footprint distance; NaN where the agent is absent."""
        if self.num_agents == 0:
            return np.zeros((0, self.T))
        d = shapely.distance(self.ego_polygons[None, :], self.agent_polygons[:, : self.T])
        return np.asarray(d, dtype=np.float64)

    def min_distance_per_step(self, default: float = np.inf) -> np.ndarray:
        if self.num_agents == 0:
            return np.full(self.T, default)
        d = np.where(np.isnan(self.distance), np.inf, self.distance)
        out = d.min(axis=0)
        out[np.isinf(out)] = default
        return out


def finite_or_nan(x: Optional[float]) -> float:
    if x is None:
        return float("nan")
    x = float(x)
    return x if np.isfinite(x) else float("nan")
