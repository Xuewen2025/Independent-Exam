"""
independent_examiner/stage3_scenario_tagging/scenario_tagger.py

Deterministic, rule-based scenario-family tagger (Stage 6). NAVSIM v1.1
ships no scenario labels, so families are derived from the LOGGED scene
only -- the human ego trajectory and the logged agents of the official
metric cache -- never from an evaluated planner. Rules and thresholds
live in goal_exam/configs/scenarios.yaml.

Pure numpy + shapely (no navsim import).
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import shapely

from independent_examiner.stage2_trajectory_extraction.frames import frame_to_global, global_to_frame
from independent_examiner.stage4_evidence.metrics.common import (
    VX,
    agent_centers,
    agent_velocities,
    box_axis_heading,
    ego_footprint_corners,
    polygons_from_corners,
    undirected_angle_diff,
    wrap_angle,
)


class HumanMotion:
    """Logged human ego motion over the 4 s horizon, resampled to the agent grid."""

    def __init__(self, raw_poses: np.ndarray, raw_dt: float, initial_state: np.ndarray, dt: float):
        local = np.vstack([np.zeros((1, 3)), np.asarray(raw_poses, dtype=np.float64)])
        t_raw = np.arange(local.shape[0]) * raw_dt
        self.t = np.arange(0.0, t_raw[-1] + 1e-9, dt)
        heading = np.unwrap(local[:, 2])
        local_dense = np.stack(
            [np.interp(self.t, t_raw, local[:, 0]), np.interp(self.t, t_raw, local[:, 1]), np.interp(self.t, t_raw, heading)],
            axis=-1,
        )
        self.local = local_dense  # initial-ego frame
        self.xyh = frame_to_global(local_dense, initial_state[:3])
        seg = np.linalg.norm(np.diff(local[:, :2], axis=0), axis=1) / raw_dt
        self.speed_samples = np.concatenate([[abs(initial_state[VX])], seg])  # t = 0, 0.5, ..., 4.0 (interval means)
        self.final_lateral = float(local[-1, 1])
        self.net_heading = float(abs(heading[-1] - heading[0]))

    @property
    def num_steps(self) -> int:
        return len(self.t)


class ScenarioTagger:
    def __init__(self, scenarios_cfg: dict):
        self.cfg = scenarios_cfg
        self.interactive_types = list(scenarios_cfg["interactive_agent_types"])

    def tag(self, context: dict, raw_poses: np.ndarray, raw_dt: float, initial_state: np.ndarray, rule_context: dict = None) -> Dict[str, List[str]]:
        self._rc = rule_context  # IE v2: rule_compliance families
        dt = float(context["dt_s"])
        human = HumanMotion(raw_poses, raw_dt, initial_state, dt)
        T = human.num_steps
        types = np.asarray(context["agent_types"]).astype(str)
        keep = np.isin(types, self.interactive_types)
        corners = context["agent_corners"][keep][:, :T]
        types = types[keep]
        centers = agent_centers(corners)  # (A, T, 2)
        vel = agent_velocities(agent_centers(context["agent_corners"][keep]), dt)[:, :T]
        speed = np.linalg.norm(vel, axis=-1)
        axis_heading = box_axis_heading(corners)
        rel = self._relative(centers, human.xyh)  # (A, T, 2) lon/lat in ego-at-t frame
        ctx = dict(types=types, corners=corners, centers=centers, vel=vel, speed=speed, axis_heading=axis_heading, rel=rel)

        out = {}
        for goal in [g for g in ("safety", "comfort", "rule_compliance", "efficiency") if g in self.cfg]:
            fams = self.cfg[goal]["families"]
            out[goal] = sorted(name for name, fam in fams.items() if getattr(self, f"_{name}")(human, ctx, fam["params"], context))
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def _relative(centers: np.ndarray, ego_xyh: np.ndarray) -> np.ndarray:
        c, s = np.cos(ego_xyh[:, 2]), np.sin(ego_xyh[:, 2])
        dx = centers[..., 0] - ego_xyh[None, :, 0]
        dy = centers[..., 1] - ego_xyh[None, :, 1]
        return np.stack([c * dx + s * dy, -s * dx + c * dy], axis=-1)

    @staticmethod
    def _heading_diff(ctx, human, max_deg, directed_min_speed=1.0) -> np.ndarray:
        """(A, T) bool: agent travels in roughly the ego direction."""
        ego_h = human.xyh[None, :, 2]
        vel_h = np.arctan2(ctx["vel"][..., 1], ctx["vel"][..., 0])
        directed = np.abs(wrap_angle(vel_h - ego_h)) <= np.radians(max_deg)
        undirected = undirected_angle_diff(ctx["axis_heading"], ego_h) <= np.radians(max_deg)
        moving = np.nan_to_num(ctx["speed"]) >= directed_min_speed
        return np.where(moving, directed, undirected)

    # --- safety -------------------------------------------------------
    def _following(self, human, ctx, p, _):
        if human.speed_samples.max() < p["min_ego_speed"] or len(ctx["types"]) == 0:
            return False
        lon, lat = ctx["rel"][..., 0], ctx["rel"][..., 1]
        vehicle = (ctx["types"] == "VEHICLE")[:, None]
        same_dir = self._heading_diff(ctx, human, p["max_heading_diff_deg"])
        lead = vehicle & same_dir & (lon > 0) & (lon <= p["max_gap"]) & (np.abs(lat) <= p["corridor_half_width"])
        return bool(lead.any(axis=0).mean() >= p["min_fraction"])

    def _cut_in(self, human, ctx, p, _):
        lon, lat = ctx["rel"][..., 0], ctx["rel"][..., 1]
        same_dir = self._heading_diff(ctx, human, p["max_heading_diff_deg"])
        for a in np.where(ctx["types"] == "VEHICLE")[0]:
            valid = np.where(~np.isnan(lon[a]))[0]
            if len(valid) < 2 or np.nanmax(ctx["speed"][a]) < 1.0:
                continue
            t0 = valid[0]
            if not (lon[a, t0] > 0 and abs(lat[a, t0]) > p["start_lateral_min"] and same_dir[a, t0]):
                continue
            later = valid[valid > t0]
            inside = (lon[a, later] > 0) & (lon[a, later] <= p["max_gap"]) & (np.abs(lat[a, later]) <= p["corridor_half_width"])
            if inside.any():
                return True
        return False

    def _ego_lane_change(self, human, p) -> bool:
        return abs(human.final_lateral) >= p["lateral_shift"] and np.degrees(human.net_heading) <= p["max_net_heading_deg"]

    def _merge(self, human, ctx, p, _):
        if self._ego_lane_change(human, p):
            return True
        dist0 = np.linalg.norm(ctx["rel"][:, 0], axis=-1)
        for a in np.where((ctx["types"] == "VEHICLE") & (np.nan_to_num(dist0, nan=np.inf) <= p["neighbor_radius"]))[0]:
            valid = np.where(~np.isnan(ctx["centers"][a, :, 0]) & (np.nan_to_num(ctx["speed"][a]) >= 1.0))[0]
            if len(valid) < 2:
                continue
            h0 = np.arctan2(ctx["vel"][a, valid[0], 1], ctx["vel"][a, valid[0], 0])
            if np.degrees(abs(wrap_angle(h0 - human.xyh[0, 2]))) > p["max_heading_diff_deg"]:
                continue
            pts = np.column_stack([ctx["centers"][a, valid], np.zeros(len(valid))])
            local = global_to_frame(pts, (pts[0, 0], pts[0, 1], h0))
            h_end = np.arctan2(ctx["vel"][a, valid[-1], 1], ctx["vel"][a, valid[-1], 0])
            if abs(local[-1, 1]) >= p["lateral_shift"] and np.degrees(abs(wrap_angle(h_end - h0))) <= p["max_net_heading_deg"]:
                return True
        return False

    def _crossing(self, human, ctx, p, context):
        if len(ctx["types"]) == 0:
            return False
        ego_swept = shapely.union_all(list(polygons_from_corners(ego_footprint_corners(human.xyh, context["ego_dims"]))))
        vel_h = np.arctan2(ctx["vel"][..., 1], ctx["vel"][..., 0])
        lo, hi = np.radians(p["crossing_angle_min_deg"]), np.radians(p["crossing_angle_max_deg"])
        for a in range(len(ctx["types"])):
            moving = np.nan_to_num(ctx["speed"][a]) >= p["min_agent_speed"]
            if not moving.any():
                continue
            if ctx["types"][a] != "PEDESTRIAN":
                ang = np.abs(wrap_angle(vel_h[a, moving] - human.xyh[moving, 2]))
                if not ((ang >= lo) & (ang <= hi)).any():
                    continue
            polys = polygons_from_corners(ctx["corners"][a])
            polys = [g for g in polys if g is not None]
            if polys and shapely.intersects(ego_swept, shapely.union_all(polys)):
                return True
        return False

    def _dense_interaction(self, human, ctx, p, _):
        d0 = np.linalg.norm(ctx["rel"][:, 0], axis=-1)
        return bool(np.sum(np.nan_to_num(d0, nan=np.inf) <= p["radius"]) >= p["min_agents"])

    # --- comfort ------------------------------------------------------
    def _acceleration(self, human, ctx, p, _):
        return bool(human.speed_samples[-1] - human.speed_samples[0] >= p["min_speed_gain"])

    def _braking(self, human, ctx, p, _):
        return bool(human.speed_samples[0] - human.speed_samples[-1] >= p["min_speed_drop"])

    def _curve(self, human, ctx, p, _):
        return bool(np.degrees(human.net_heading) >= p["min_heading_change_deg"] and human.speed_samples.max() >= p["min_speed"])

    def _lane_change(self, human, ctx, p, _):
        return bool(self._ego_lane_change(human, p))

    def _stop_and_go(self, human, ctx, p, _):
        return bool(human.speed_samples.min() <= p["stop_speed"] and human.speed_samples.max() >= p["go_speed"])


    # --- efficiency (IE v4; free_road needs the stage 2 rule context; following = safety/following) ---------
    def _free_road(self, human, ctx, p, context):
        lead = self._following(human, ctx, p, context) if len(ctx["types"]) else False
        return not lead and not self._red_connector_ahead(human, p)

    def _red_connector_ahead(self, human, p) -> bool:
        """A red lane connector ahead of the logged ego at t=0 (rule_compliance/red_light_ahead without its human filter)."""
        rc = self._rc
        x0, y0, h0 = human.xyh[0]
        c, s = np.cos(h0), np.sin(h0)
        for k in np.where((rc["lane_kind"] == 1) & rc["red"][:, 0])[0]:
            b = rc["baselines"][k]
            if len(b) < 2:
                continue
            dx, dy = b[0, 0] - x0, b[0, 1] - y0
            lon, lat = c * dx + s * dy, -s * dx + c * dy
            hb = np.arctan2(b[1, 1] - b[0, 1], b[1, 0] - b[0, 0])
            if 0 < lon <= p["max_dist"] and abs(lat) <= p["max_lateral"] and abs(wrap_angle(hb - h0)) <= np.radians(p["max_heading_diff_deg"]):
                return True
        return False

    def _launch(self, human, ctx, p, _):
        v = human.speed_samples
        return bool(v[0] <= p["max_start_speed"] and v.max() - v[0] >= p["min_speed_gain"])

    # --- rule_compliance (IE v2; needs the stage 2 rule context) ---------
    def _lane_on(self, human, p, kinds):
        from independent_examiner.stage4_evidence.metrics.rules.lanes import query_lanes

        rc = self._rc
        if not len(rc["lane_kind"]):
            return np.full(human.num_steps, -1)
        q = query_lanes(rc, human.xyh[:, :2], human.xyh[:, 2])
        return q.matched(np.radians(p["max_heading_diff_deg"]), rc["lane_kind"], allowed_kinds=kinds)

    def _human_ok_road(self, human, context):
        from independent_examiner.stage4_evidence.metrics.rules.road import drivable_area_margin, wrong_way_distance

        v = np.interp(np.arange(human.num_steps) * 0.1, np.arange(len(human.speed_samples)) * 0.5, human.speed_samples)
        st = np.c_[human.xyh, v]  # x, y, heading, v (VX = column 3)
        m = drivable_area_margin(st, self._rc, context["ego_dims"], cap_m=10.0)
        return bool(wrong_way_distance(st, self._rc) == 0 and np.isfinite(m) and m >= 0)

    def _red_light_ahead(self, human, ctx, p, context):
        from independent_examiner.stage4_evidence.metrics.rules.signals import red_light_violation

        rc = self._rc
        x0, y0, h0 = human.xyh[0]
        c, s = np.cos(h0), np.sin(h0)
        for k in np.where((rc["lane_kind"] == 1) & rc["red"][:, 0])[0]:
            b = rc["baselines"][k]
            if len(b) < 2:
                continue
            dx, dy = b[0, 0] - x0, b[0, 1] - y0
            lon, lat = c * dx + s * dy, -s * dx + c * dy
            hb = np.arctan2(b[1, 1] - b[0, 1], b[1, 0] - b[0, 0])
            if 0 < lon <= p["max_dist"] and abs(lat) <= p["max_lateral"] and abs(wrap_angle(hb - h0)) <= np.radians(p["max_heading_diff_deg"]):
                return red_light_violation(human.xyh, rc, context["ego_dims"], p["max_heading_diff_deg"]) == 0  # human filter
        return False

    def _speed_limited(self, human, ctx, p, _):
        on = self._lane_on(human, p, (0, 1))
        return bool(on[0] >= 0 and np.isfinite(self._rc["speed_limit"][on[0]]) and human.speed_samples.max() >= p["min_speed"])

    def _lane_following(self, human, ctx, p, context):
        on = self._lane_on(human, p, (0,))
        return bool((on >= 0).mean() >= p["min_fraction"] and abs(human.final_lateral) < p["lateral_shift"]) and self._human_ok_road(human, context)

    def _intersection(self, human, ctx, p, context):
        return bool((self._lane_on(human, p, (1,)) >= 0).any()) and self._human_ok_road(human, context)

    def _road_edge(self, human, ctx, p, context):
        from independent_examiner.stage4_evidence.metrics.rules.road import drivable_area_margin

        m = drivable_area_margin(human.xyh, self._rc, context["ego_dims"], cap_m=10.0)
        return bool(np.isfinite(m) and 0 <= m <= p["max_margin"])
