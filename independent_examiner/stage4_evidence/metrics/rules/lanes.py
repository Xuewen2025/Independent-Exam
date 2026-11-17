"""
independent_examiner/stage4_evidence/metrics/rules/lanes.py -- which lane ego is on (IE v2, rule_compliance).

At every sample, the lane ego is "on" is, among the lanes / lane connectors whose polygon contains the query point,
the one whose centreline direction (at the closest centreline segment) is closest to ego's heading, if that
difference is <= max_heading_diff. Overlapping connectors inside an intersection are thereby told apart by direction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely

from independent_examiner.stage4_evidence.metrics.common import wrap_angle


@dataclass
class LaneQuery:
    inside: np.ndarray  # (L, T) bool: point inside lane polygon
    dir_diff: np.ndarray  # (L, T) |heading - lane direction| in [0, pi]
    lateral: np.ndarray  # (L, T) distance of the point to the lane centreline [m]

    def matched(self, max_heading_diff: float, kinds: np.ndarray, allowed_kinds=(0, 1)) -> np.ndarray:
        """(T,) index of the lane ego is on, -1 if none."""
        ok = self.inside & (self.dir_diff <= max_heading_diff) & np.isin(kinds, allowed_kinds)[:, None]
        score = np.where(ok, self.dir_diff, np.inf)
        idx = np.argmin(score, axis=0)
        return np.where(np.isfinite(score[idx, np.arange(score.shape[1])]), idx, -1)


def query_lanes(rc: dict, xy: np.ndarray, heading: np.ndarray) -> LaneQuery:
    L, T = len(rc["lanes"]), len(xy)
    inside = np.zeros((L, T), dtype=bool)
    dir_diff = np.full((L, T), np.pi)
    lateral = np.full((L, T), np.inf)
    for k, (poly, base) in enumerate(zip(rc["lanes"], rc["baselines"])):
        inside[k] = shapely.contains_xy(poly, xy[:, 0], xy[:, 1])
        if not inside[k].any() or len(base) < 2:
            continue
        a, b = base[:-1], base[1:]  # (n, 2) segments
        ab = b - a
        L2 = np.maximum((ab ** 2).sum(1), 1e-9)
        u = np.clip(((xy[:, None, :] - a[None]) * ab[None]).sum(-1) / L2[None], 0.0, 1.0)  # (T, n)
        proj = a[None] + u[..., None] * ab[None]
        d = np.linalg.norm(xy[:, None, :] - proj, axis=-1)
        j = np.argmin(d, axis=1)
        lateral[k] = d[np.arange(T), j]
        seg_h = np.arctan2(ab[j, 1], ab[j, 0])
        dir_diff[k] = np.abs(wrap_angle(heading - seg_h))
    return LaneQuery(inside, dir_diff, lateral)
