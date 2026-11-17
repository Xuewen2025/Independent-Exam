"""
independent_examiner/stage4_evidence/metrics/rules/road.py -- lane_road_discipline facet (IE v2).

  drivable_area_margin  min over t and the 4 footprint corners of the signed distance to the drivable-area boundary
                        (+ inside, - outside), capped to [-cap_m, cap_m]
  wrong_way_distance    distance travelled over samples where lanes contain the rear axle but all of them point
                        against ego's heading (> min_opposite_deg) and none matches it (<= 45 deg)
  lane_center_offset    mean lateral distance of the rear axle to the centreline of the lane (not connector) it is on
  road_departure_depth  (IE v3, safety facet road_departure) max(0, -uncapped drivable_area_margin - tolerance_m):
                        how deep the footprint goes outside the drivable area; 0 while inside
"""

from __future__ import annotations

import numpy as np
import shapely

from independent_examiner.stage4_evidence.metrics.common import HEADING, VX, ego_footprint_corners
from independent_examiner.stage4_evidence.metrics.rules.lanes import query_lanes


def drivable_area_margin(states, rc, ego_dims, cap_m: float = 3.0) -> float:
    area = rc["drivable"]
    if area is None or area.is_empty:
        return float("nan")
    c = ego_footprint_corners(states[:, :3], ego_dims).reshape(-1, 2)
    d = shapely.distance(area.boundary, shapely.points(c))
    signed = np.where(shapely.contains_xy(area, c[:, 0], c[:, 1]), d, -d)
    return float(np.clip(signed.min(), -cap_m, cap_m))


def road_departure_depth(states, rc, ego_dims, tolerance_m: float = 0.1) -> float:
    margin = drivable_area_margin(states, rc, ego_dims, cap_m=np.inf)
    return float(max(0.0, -margin - tolerance_m)) if np.isfinite(margin) else float("nan")


def wrong_way_distance(states, rc, min_opposite_deg: float = 135.0, dt: float = 0.1) -> float:
    if not len(rc["lane_kind"]):
        return float("nan")
    q = query_lanes(rc, states[:, :2], states[:, HEADING])
    on_road = q.inside.any(0)
    matched = (q.inside & (q.dir_diff <= np.deg2rad(45.0))).any(0)
    opposite = (q.inside & (q.dir_diff > np.deg2rad(min_opposite_deg))).any(0)
    wrong = on_road & opposite & ~matched
    return float((np.maximum(states[:, VX], 0.0) * dt)[wrong].sum())


def lane_center_offset(states, rc, max_heading_diff_deg: float = 45.0, min_samples: int = 10) -> float:
    if not len(rc["lane_kind"]):
        return float("nan")
    q = query_lanes(rc, states[:, :2], states[:, HEADING])
    on = q.matched(np.deg2rad(max_heading_diff_deg), rc["lane_kind"], allowed_kinds=(0,))
    ok = on >= 0
    if ok.sum() < min_samples:
        return float("nan")
    return float(q.lateral[on[ok], np.where(ok)[0]].mean())
