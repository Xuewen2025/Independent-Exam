"""
independent_examiner/stage2_trajectory_extraction/perturbations.py

Deterministic small perturbations of a planner's RAW waypoints (ego
rear-axle frame, (x, y, heading), P poses), used by the
`perturbation_failure_rate` evidence (recoverability facet). Pure numpy;
the perturbed waypoints are re-executed by the official simulator in
independent_examiner/stage2_trajectory_extraction/extract_perturbation_inputs.py.

The perturbation set is defined by the bank entry's `params` (so its hash
-- and hence the frozen calibration -- covers it):

  lateral_offsets_m  offset growing linearly to +-d at the last waypoint,
                     along each waypoint's left normal (a drifting plan);
  yaw_offsets_deg    rigid rotation of the whole plan about the ego origin;
  speed_scales       the same path traversed at f x the planned distance
                     per waypoint (resampled along arc length; straight
                     extrapolation past the end).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def _heading_fix(orig: np.ndarray, pert: np.ndarray, min_seg_m: float = 0.2) -> np.ndarray:
    """Rotate each raw heading by the change of its incoming segment direction."""
    o = np.vstack([[0.0, 0.0], orig[:, :2]])
    p = np.vstack([[0.0, 0.0], pert[:, :2]])
    do, dp = np.diff(o, axis=0), np.diff(p, axis=0)
    ok = (np.linalg.norm(do, axis=1) > min_seg_m) & (np.linalg.norm(dp, axis=1) > min_seg_m)
    delta = np.arctan2(dp[:, 1], dp[:, 0]) - np.arctan2(do[:, 1], do[:, 0])
    delta = np.arctan2(np.sin(delta), np.cos(delta))
    out = pert.copy()
    out[:, 2] = orig[:, 2] + np.where(ok, delta, 0.0)
    return out


def lateral_ramp(poses: np.ndarray, offset_m: float) -> np.ndarray:
    P = len(poses)
    ramp = offset_m * np.arange(1, P + 1) / P
    normal = np.stack([-np.sin(poses[:, 2]), np.cos(poses[:, 2])], axis=-1)
    out = poses.copy()
    out[:, :2] += ramp[:, None] * normal
    return _heading_fix(poses, out)


def rotate(poses: np.ndarray, yaw_deg: float) -> np.ndarray:
    a = np.deg2rad(yaw_deg)
    c, s = np.cos(a), np.sin(a)
    out = poses.copy()
    out[:, 0] = c * poses[:, 0] - s * poses[:, 1]
    out[:, 1] = s * poses[:, 0] + c * poses[:, 1]
    out[:, 2] = poses[:, 2] + a
    return out


def speed_scale(poses: np.ndarray, factor: float) -> np.ndarray:
    pts = np.vstack([[0.0, 0.0, 0.0], poses])  # ego origin, heading 0 in its own frame
    pts[:, 2] = np.unwrap(pts[:, 2])
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] < 1e-6:  # standing still: nothing to rescale
        return poses.copy()
    target = factor * cum[1:]
    ext = max(0.0, float(target.max() - cum[-1])) + 1.0
    h_end = pts[-1, 2]
    s_path = np.concatenate([cum, [cum[-1] + ext]])
    x_path = np.concatenate([pts[:, 0], [pts[-1, 0] + ext * np.cos(h_end)]])
    y_path = np.concatenate([pts[:, 1], [pts[-1, 1] + ext * np.sin(h_end)]])
    h_path = np.concatenate([pts[:, 2], [h_end]])
    return np.stack([np.interp(target, s_path, x_path), np.interp(target, s_path, y_path), np.interp(target, s_path, h_path)], axis=-1)


def perturbation_set(params: Dict) -> List[Tuple[str, str, float]]:
    """Ordered [(name, kind, value)] -- the order is part of the stored outcome layout."""
    out = []
    for d in params["lateral_offsets_m"]:
        out.append((f"lat{d:+g}m", "lateral", float(d)))
    for a in params["yaw_offsets_deg"]:
        out.append((f"yaw{a:+g}deg", "yaw", float(a)))
    for f in params["speed_scales"]:
        out.append((f"speed_x{f:g}", "speed", float(f)))
    if not out:
        raise ValueError("empty perturbation set")
    return out


def apply(poses: np.ndarray, kind: str, value: float) -> np.ndarray:
    poses = np.asarray(poses, dtype=np.float64)
    if kind == "lateral":
        return lateral_ramp(poses, value)
    if kind == "yaw":
        return rotate(poses, value)
    if kind == "speed":
        return speed_scale(poses, value)
    raise ValueError(f"unknown perturbation kind {kind!r}")
