"""
independent_examiner/stage4_evidence/metrics/safety/evasive_severity.py -- interaction_burden facet.

  ego_evasive_severity        (behavioral_response): peak evasive effort the
                              interaction demands of ego -- executed evasive
                              acceleration or still-required deceleration (ego DRAC).
  imposed_agent_deceleration  (external_response): agent-perspective DRAC --
                              the deceleration ego's motion would force on a
                              moving vehicle/bicycle whose forward corridor ego
                              occupies. NAVSIM agents are non-reactive replays,
                              so this is the *required* response, not an
                              observed one.
"""

from __future__ import annotations

import numpy as np
import shapely

from independent_examiner.stage4_evidence.metrics.common import SceneEvidenceInputs, box_corners


def ego_evasive_severity(
    inp: SceneEvidenceInputs,
    interaction_radius_m: float = 10.0,
    corridor_margin_m: float = 0.5,
    corridor_length_m: float = 50.0,
    min_gap_m: float = 0.5,
    cap: float = 10.0,
) -> float:
    """Evasive effort the interaction demands of ego, executed or still outstanding:

        max( max_{t interacting} executed_t ,  max_t required_t ),  capped

    executed_t = sqrt(max(-a_lon,0)^2 + a_lat^2) at samples with an agent within
                 interaction_radius (the evasive manoeuvre ego actually performs);
    required_t = ego-perspective DRAC = v_close^2 / (2 max(gap, min_gap)) towards
                 agents inside ego's forward corridor (the deceleration ego would
                 still need to avoid them). A planner that does not react to a
                 conflict is therefore not rewarded: its required DRAC grows as the
                 gap closes and a collision reaches the cap.
    """
    executed = 0.0
    interacting = inp.min_distance_per_step(default=np.inf) < interaction_radius_m
    if interacting.any():
        a_lat = inp.ego_speed * inp.ego_yaw_rate
        brake = np.maximum(-inp.ego_lon_accel, 0.0)
        executed = float(np.sqrt(brake**2 + a_lat**2)[interacting].max())
    if inp.num_agents == 0:
        return float(min(executed, cap))

    front, rear, width = inp.ctx["ego_dims"]
    heading = inp.states[:, 2]
    half = corridor_length_m / 2.0
    # corridor from ego's front bumper (rear axle + front_length) forward
    cx = inp.states[:, 0] + (front + half) * np.cos(heading)
    cy = inp.states[:, 1] + (front + half) * np.sin(heading)
    corridor = shapely.polygons(box_corners(cx, cy, heading, half, width / 2.0 + corridor_margin_m))
    agent_vel = np.nan_to_num(inp.agent_velocity[:, : inp.T], nan=0.0)
    ego_along = inp.ego_velocity[:, 0] * np.cos(heading) + inp.ego_velocity[:, 1] * np.sin(heading)
    required = 0.0
    for t in range(inp.T):
        d = inp.distance[:, t]
        cand = np.where(~np.isnan(d) & (d <= corridor_length_m))[0]
        if len(cand) == 0:
            continue
        inside = np.asarray(shapely.intersects(corridor[t], inp.agent_polygons[cand, t]), dtype=bool)
        overlap = d[cand] == 0.0
        if overlap.any():
            return float(cap)  # collision: the demanded evasion was not achieved
        if not inside.any():
            continue
        idx = cand[inside]
        agent_along = agent_vel[idx, t, 0] * np.cos(heading[t]) + agent_vel[idx, t, 1] * np.sin(heading[t])
        v_close = ego_along[t] - agent_along
        gap = np.maximum(d[idx], min_gap_m)
        drac = np.where(v_close > 0.0, v_close**2 / (2.0 * gap), 0.0)
        required = max(required, float(drac.max()))
    return float(min(max(executed, required), cap))


def imposed_agent_deceleration(
    inp: SceneEvidenceInputs,
    corridor_margin_m: float = 0.5,
    corridor_length_m: float = 50.0,
    min_agent_speed: float = 1.0,
    min_gap_m: float = 0.5,
    cap: float = 10.0,
) -> float:
    if inp.num_agents == 0:
        return 0.0
    movers = np.isin(inp.agent_types, ["VEHICLE", "BICYCLE"])
    vel = inp.agent_velocity[:, : inp.T]
    speed = np.linalg.norm(vel, axis=-1)
    best = 0.0
    for a in np.where(movers)[0]:
        length, width = inp.agent_dims[a]
        if np.isnan(length):
            continue
        ts = np.where((speed[a] >= min_agent_speed) & ~np.isnan(inp.distance[a]) & (inp.distance[a] <= corridor_length_m))[0]
        if len(ts) == 0:
            continue
        heading = np.arctan2(vel[a, ts, 1], vel[a, ts, 0])
        center = inp.agent_centers[a, ts]
        # corridor: from the agent's front bumper to corridor_length ahead of it
        half = corridor_length_m / 2.0
        mid = length / 2.0 + half
        corridor = shapely.polygons(
            box_corners(center[:, 0] + mid * np.cos(heading), center[:, 1] + mid * np.sin(heading), heading, half, width / 2.0 + corridor_margin_m)
        )
        inside = np.asarray(shapely.intersects(corridor, inp.ego_polygons[ts]), dtype=bool)
        if not inside.any():
            continue
        ts_in, h_in = ts[inside], heading[inside]
        ego_along = inp.ego_velocity[ts_in, 0] * np.cos(h_in) + inp.ego_velocity[ts_in, 1] * np.sin(h_in)
        v_close = speed[a, ts_in] - ego_along
        gap = np.maximum(inp.distance[a, ts_in], min_gap_m)
        drac = np.where(v_close > 0.0, v_close**2 / (2.0 * gap), 0.0)
        best = max(best, float(drac.max()))
    return float(min(best, cap))
