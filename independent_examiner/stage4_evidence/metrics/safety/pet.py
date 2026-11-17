"""
independent_examiner/stage4_evidence/metrics/safety/pet.py -- bank entry `pet_min` (risk_exposure, temporal_geometry).

PET = min over agents and over sample pairs (t_ego, t_agent) whose
footprints overlap of |t_ego - t_agent| (agents use their full logged
forecast window). NaN if ego never shares space with any agent.
"""

from __future__ import annotations

import numpy as np
import shapely

from independent_examiner.stage4_evidence.metrics.common import SceneEvidenceInputs


def pet_min(inp: SceneEvidenceInputs, max_agent_distance_m: float = 60.0) -> float:
    if inp.num_agents == 0:
        return float("nan")
    ego_hull = shapely.convex_hull(shapely.union_all(list(inp.ego_polygons)))
    best = np.inf
    for a in range(inp.num_agents):
        polys = inp.agent_polygons[a]
        valid = np.array([p is not None for p in polys])
        if not valid.any():
            continue
        if shapely.distance(ego_hull, shapely.union_all(list(polys[valid]))) > 0.0:
            continue
        if np.nanmin(inp.distance[a]) > max_agent_distance_m:
            continue
        hit = np.asarray(shapely.intersects(inp.ego_polygons[:, None], polys[None, :]), dtype=bool)  # (T_ego, T_agent)
        if not hit.any():
            continue
        te, ta = np.nonzero(hit)
        best = min(best, float(np.min(np.abs(te * inp.ego_dt - ta * inp.agent_dt))))
    return float(best) if np.isfinite(best) else float("nan")
