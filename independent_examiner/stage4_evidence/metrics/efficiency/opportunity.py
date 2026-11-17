"""
independent_examiner/stage4_evidence/metrics/efficiency/opportunity.py

IE v4, efficiency goal: per-sample "opportunity" signals of the executed trajectory (10 Hz pdm_simulated states). The
efficiency metrics ask whether ego USES the opportunities the scene offers; they never compare with a reference
trajectory (neither the human log, the imitation target, nor PDM-Closed, the reference of PDMS's ego progress).

At every ego sample t:
  clear(t)     the corridor ahead of ego's front bumper (length clamp(horizon_s * v, min_len_m, max_len_m), half
               width = ego width / 2 + margin_m) holds no road user or object (vehicles, pedestrians, bicycles, static
               objects), and no lane connector that shows red at t and points along ego's heading intersects it
  limit(t)     posted speed limit of the lane / connector ego is on (matched by direction), NaN if none
  connector(t) ego is on a lane connector (intersection)
  flow(t)      median along-heading speed of same-direction vehicles (|heading diff| <= same_dir_deg) within
               flow_radius_m that move faster than min_moving_mps; NaN if none
  lead(t)      footprint gap [m] to and along-heading speed [m/s] of the nearest same-direction vehicle inside a
               lead_len_m corridor ahead; NaN if none
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely

from independent_examiner.stage4_evidence.metrics.common import HEADING, VX, wrap_angle
from independent_examiner.stage4_evidence.metrics.rules.lanes import query_lanes
from independent_examiner.stage4_evidence.metrics.safety.collision import collision_inputs

RED_DT_S = 0.5  # rule context: traffic-light status logged at t = 0, 0.5, ..., 4.0 s


@dataclass
class Opportunity:
    v: np.ndarray  # (T,) ego speed [m/s]
    a: np.ndarray  # (T,) ego longitudinal acceleration [m/s^2]
    yaw_rate: np.ndarray  # (T,)
    clear: np.ndarray  # (T,) bool
    limit: np.ndarray  # (T,) [m/s] or NaN
    connector: np.ndarray  # (T,) bool
    flow: np.ndarray  # (T,) [m/s] or NaN
    lead_gap: np.ndarray  # (T,) [m] or NaN
    lead_speed: np.ndarray  # (T,) [m/s] or NaN
    dt: float


def _corridor(states, ego_dims, length, margin_m):
    """(T,) polygons from the front bumper forward; `length` scalar or (T,)."""
    front, _, width = ego_dims
    h = states[:, HEADING]
    c, s = np.cos(h), np.sin(h)
    lo = np.broadcast_to(np.asarray(length, float), h.shape)
    hw = width / 2 + margin_m
    fx, fy = states[:, 0] + front * c, states[:, 1] + front * s  # front bumper centre
    pts = [(0.0, hw), (0.0, -hw), (lo, -hw), (lo, hw)]
    corners = np.stack([np.stack([fx + a * c - b * s, fy + a * s + b * c], axis=-1) for a, b in
                        ((np.zeros_like(lo) + p[0], p[1]) for p in pts)], axis=1)  # (T, 4, 2)
    return shapely.polygons(corners)


def opportunity(sim_states: np.ndarray, context: dict, rc: dict, dt: float = 0.1, horizon_s: float = 3.0, min_len_m: float = 20.0,
                max_len_m: float = 60.0, margin_m: float = 0.5, same_dir_deg: float = 30.0, flow_radius_m: float = 50.0,
                min_moving_mps: float = 1.0, lead_len_m: float = 60.0, lane_heading_deg: float = 45.0) -> Opportunity:
    from independent_examiner.stage4_evidence.metrics.common import AX, YAW_RATE

    st = np.asarray(sim_states, dtype=np.float64)
    T = len(st)
    v, h = st[:, VX], st[:, HEADING]
    inp = collision_inputs(st, context)  # every object type blocks the corridor
    length = np.clip(horizon_s * np.maximum(v, 0.0), min_len_m, max_len_m)
    corr = _corridor(st, context["ego_dims"], length, margin_m)

    blocked = np.zeros(T, bool)
    if inp.num_agents:
        ap = inp.agent_polygons[:, :T]
        for t in range(T):
            ok = ap[:, t] != None  # noqa: E711 -- absent agents are None
            if ok.any():
                blocked[t] = bool(np.any(shapely.intersects(corr[t], ap[ok, t])))
    # red connectors that point along ego's heading and reach into the corridor
    if len(rc["lane_kind"]):
        red_k = np.where((rc["lane_kind"] == 1) & rc["red"].any(axis=1))[0]
        for k in red_k:
            b = rc["baselines"][k]
            if len(b) < 2:
                continue
            hb = np.arctan2(b[1, 1] - b[0, 1], b[1, 0] - b[0, 0])
            for t in range(T):
                if blocked[t] or not rc["red"][k, min(int(t * dt / RED_DT_S), rc["red"].shape[1] - 1)]:
                    continue
                if abs(wrap_angle(hb - h[t])) <= np.radians(lane_heading_deg) and shapely.intersects(corr[t], rc["lanes"][k]):
                    blocked[t] = True

    limit = np.full(T, np.nan)
    connector = np.zeros(T, bool)
    if len(rc["lane_kind"]):
        on = query_lanes(rc, st[:, :2], h).matched(np.radians(lane_heading_deg), rc["lane_kind"], allowed_kinds=(0, 1))
        m = on >= 0
        limit[m] = rc["speed_limit"][on[m]]
        connector[m] = rc["lane_kind"][on[m]] == 1

    # same-direction vehicles: flow speed and lead
    flow = np.full(T, np.nan)
    lead_gap = np.full(T, np.nan)
    lead_speed = np.full(T, np.nan)
    veh = np.where(inp.agent_types == "VEHICLE")[0]
    if len(veh):
        cen = inp.agent_centers[veh, :T]
        vel = inp.agent_velocity[veh, :T]
        spd = np.linalg.norm(vel, axis=-1)
        vh = np.arctan2(vel[..., 1], vel[..., 0])
        along = vel[..., 0] * np.cos(h)[None] + vel[..., 1] * np.sin(h)[None]
        same = (np.abs(wrap_angle(vh - h[None])) <= np.radians(same_dir_deg)) & (spd > min_moving_mps)
        dist = np.linalg.norm(cen - st[None, :, :2], axis=-1)
        lead_corr = _corridor(st, context["ego_dims"], lead_len_m, margin_m)
        gaps = inp.distance[veh]
        for t in range(T):
            f = same[:, t] & (dist[:, t] <= flow_radius_m)
            f &= np.isfinite(along[:, t])
            if f.any():
                flow[t] = float(np.median(along[f, t]))
            cand = np.where(same[:, t] & np.isfinite(gaps[:, t]))[0]
            if len(cand):
                polys = inp.agent_polygons[veh[cand], t]
                ok = polys != None  # noqa: E711
                cand = cand[ok]
                if len(cand):
                    inside = np.asarray(shapely.intersects(lead_corr[t], inp.agent_polygons[veh[cand], t]), dtype=bool)
                    cand = cand[inside]
                    if len(cand):
                        j = cand[np.argmin(gaps[cand, t])]
                        lead_gap[t], lead_speed[t] = float(gaps[j, t]), float(along[j, t])
    return Opportunity(v=v, a=st[:, AX], yaw_rate=st[:, YAW_RATE], clear=~blocked, limit=limit, connector=connector, flow=flow,
                       lead_gap=lead_gap, lead_speed=lead_speed, dt=dt)
