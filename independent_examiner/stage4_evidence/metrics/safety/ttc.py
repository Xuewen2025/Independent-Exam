"""
independent_examiner/stage4_evidence/metrics/safety/ttc.py -- bank entry `ttc_min` (risk_exposure, temporal_geometry).

TTC_t = first tau in [0, cap] at which the ego footprint and an agent
footprint, both extrapolated at their instantaneous velocities from
sample t, overlap; metric = min_t TTC_t (cap if never).
"""

from __future__ import annotations

import numpy as np
import shapely

from independent_examiner.stage4_evidence.metrics.common import SceneEvidenceInputs, polygons_from_corners


def ttc_min(inp: SceneEvidenceInputs, cap_s: float = 3.0, step_s: float = 0.1, max_agent_distance_m: float = 50.0) -> float:
    if inp.num_agents == 0:
        return cap_s
    taus = np.arange(0.0, cap_s + 1e-9, step_s)
    ego_v = inp.ego_velocity
    agent_v = np.nan_to_num(inp.agent_velocity[:, : inp.T], nan=0.0)
    agent_speed = np.linalg.norm(agent_v, axis=-1)
    ego_speed = np.linalg.norm(ego_v, axis=-1)
    best = cap_s
    for t in range(inp.T):
        d = inp.distance[:, t]
        reach = (ego_speed[t] + agent_speed[:, t]) * cap_s + 1.0
        cand = np.where(~np.isnan(d) & (d <= np.minimum(reach, max_agent_distance_m)))[0]
        if len(cand) == 0:
            continue
        shift_e = taus[:, None] * ego_v[t]  # (K, 2)
        ego_polys = polygons_from_corners(inp.ego_corners[t][None] + shift_e[:, None, :])  # (K,)
        shift_a = taus[None, :, None] * agent_v[cand, t][:, None, :]  # (C, K, 2)
        agent_polys = polygons_from_corners(inp.agent_corners[cand, t][:, None] + shift_a[:, :, None, :])  # (C, K)
        hit = np.asarray(shapely.intersects(ego_polys[None, :], agent_polys), dtype=bool).any(axis=0)
        if hit.any():
            best = min(best, float(taus[np.argmax(hit)]))
            if best == 0.0:
                return 0.0
    return best
