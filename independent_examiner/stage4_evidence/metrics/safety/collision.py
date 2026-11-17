"""
independent_examiner/stage4_evidence/metrics/safety/collision.py

at_fault_collision: IE's own collision check, the mandatory gate of the safety exam from IE v7 on (user decision
2026-11-12). It is not a scored metric: the safety score of a plan that collides is 0 (S_v7 = (1 - collision) * S_v6).

Definition (geometry of the executed trajectory only; no PDMS code):
  - contact: ego footprint (rear-axle referenced box) overlaps the footprint of any road user or object of the scene
    context (vehicles, pedestrians, bicycles and static objects: generic objects, cones, barriers, signs);
  - objects already overlapping ego at t = 0 and the logged collided tracks are dropped (log artefacts);
  - a contact is NOT ego's fault when, at its first sample,
      (a) ego is (nearly) stopped: speed < STOP_SPEED_MPS, or
      (b) ego is hit from behind: the centroid of the overlap lies behind ego's rear axle;
  - at_fault_collision = 1.0 if any contact is ego's fault, else 0.0.
This shares the measurement principle of PDMS's no-collision term (NC); the overlap with the training objective of the
RL planners is accepted explicitly because collision is a mandatory gate (see the goal definition), not an exam metric.
"""

from __future__ import annotations

import numpy as np
import shapely

from independent_examiner.stage4_evidence.metrics.common import HEADING, VX, SceneEvidenceInputs

ALL_OBJECT_TYPES = ("VEHICLE", "PEDESTRIAN", "BICYCLE", "GENERIC_OBJECT", "TRAFFIC_CONE", "BARRIER", "CZONE_SIGN")
STOP_SPEED_MPS = 0.05  # user decision 2026-11-12: the stopped-ego threshold of the official scorer, so creeping counts


def collision_inputs(sim_states: np.ndarray, context: dict) -> SceneEvidenceInputs:
    return SceneEvidenceInputs(sim_states, context, interactive_types=ALL_OBJECT_TYPES)


def collision_events(inp: SceneEvidenceInputs, stop_speed: float = STOP_SPEED_MPS) -> list:
    """[{agent, type, t, at_fault, reason}] -- the first contact with every object ego touches."""
    out = []
    d = inp.distance
    for a in range(inp.num_agents):
        hit = np.where(d[a] == 0.0)[0]
        if len(hit) == 0:
            continue
        t = int(hit[0])
        x, y, h = inp.states[t, 0], inp.states[t, 1], inp.states[t, HEADING]
        ov = shapely.intersection(inp.ego_polygons[t], inp.agent_polygons[a, t])
        c = shapely.centroid(ov) if not shapely.is_empty(ov) else shapely.centroid(inp.agent_polygons[a, t])
        lon = (c.x - x) * np.cos(h) + (c.y - y) * np.sin(h)  # along ego's heading, from the rear axle
        if inp.states[t, VX] < stop_speed:
            fault, why = False, "ego stopped"
        elif lon < 0.0:
            fault, why = False, "hit from behind"
        else:
            fault, why = True, "ego at fault"
        out.append({"agent": a, "type": str(inp.agent_types[a]), "t": t, "at_fault": fault, "reason": why})
    return out


def at_fault_collision(inp: SceneEvidenceInputs) -> float:
    return float(any(e["at_fault"] for e in collision_events(inp)))
