"""
independent_examiner/stage4_evidence/metrics/safety/recovery_margin.py -- recoverability facet, counterfactual family.

  recovery_margin             "situation deteriorates" counterfactual (RSS-style):
                              how much distance would remain if the road user
                              ahead of ego suddenly braked hard.
  perturbation_failure_rate   fraction of small perturbations of the planner's
                              raw waypoints whose OFFICIAL re-simulation + scoring
                              fails (at-fault collision or drivable-area
                              violation). The expensive part (navsim simulator +
                              PDM scorer) runs in
                              independent_examiner/stage2_trajectory_extraction/extract_perturbation_inputs.py; this
                              module only reduces the stored outcomes.

recovery_margin, precisely. At every sample t of the executed (pdm_simulated)
trajectory and for every interactive agent inside ego's forward corridor
(from ego's front bumper, `corridor_length_m` long, ego width + 2 x
`corridor_margin_m` wide), assume the agent starts braking at
`lead_brake_decel_mps2` right now, and ego -- after a reaction delay
`reaction_time_s` at its current speed -- brakes at `ego_brake_decel_mps2`:

    v_e    = ego speed (>= 0)
    v_l    = agent speed along ego's heading (clipped at 0: crossing / oncoming
             agents are treated as stationary obstacles)
    d_req  = max(0, v_e * rho + v_e^2 / (2 a_ego) - v_l^2 / (2 a_lead))
    m(t,a) = gap(t, a) - d_req                (gap = footprint distance)

    recovery_margin = min over t, a of m(t, a)   [m]; capped to
                      [-corridor_length_m, corridor_length_m]; the upper cap
                      if no agent is ever in the corridor.

Negative = even an alert driver could not have stopped behind a hard-braking
lead (unrecoverable if the situation deteriorates); a collision (gap 0)
gives -d_req. Agents are the logged, NON-REACTIVE tracks; the deterioration
itself is hypothetical, which is what makes the evidence counterfactual.

(The first phase-2 definition -- ego brake-start margin against the logged
agents -- saturated at its cap on >= 93% of scenes for every learned planner
and was replaced on 2026-10-15.)
"""

from __future__ import annotations

import numpy as np
import shapely

from independent_examiner.stage4_evidence.metrics.common import HEADING, VX, SceneEvidenceInputs, box_corners


def recovery_margin(
    inp: SceneEvidenceInputs,
    lead_brake_decel_mps2: float = 6.0,
    ego_brake_decel_mps2: float = 4.0,
    reaction_time_s: float = 0.75,
    corridor_margin_m: float = 0.5,
    corridor_length_m: float = 50.0,
) -> float:
    cap = float(corridor_length_m)
    if inp.num_agents == 0:
        return cap
    front, rear, width = inp.ctx["ego_dims"]
    heading = inp.states[:, HEADING]
    half = corridor_length_m / 2.0
    cx = inp.states[:, 0] + (front + half) * np.cos(heading)
    cy = inp.states[:, 1] + (front + half) * np.sin(heading)
    corridor = shapely.polygons(box_corners(cx, cy, heading, half, width / 2.0 + corridor_margin_m))
    v_e = np.maximum(inp.states[:, VX], 0.0)
    ego_need = v_e * reaction_time_s + v_e**2 / (2.0 * ego_brake_decel_mps2)
    agent_vel = np.nan_to_num(inp.agent_velocity[:, : inp.T], nan=0.0)
    best = cap
    for t in range(inp.T):
        d = inp.distance[:, t]
        cand = np.where(~np.isnan(d) & (d <= corridor_length_m))[0]
        if len(cand) == 0:
            continue
        inside = np.asarray(shapely.intersects(corridor[t], inp.agent_polygons[cand, t]), dtype=bool) | (d[cand] == 0.0)
        if not inside.any():
            continue
        idx = cand[inside]
        v_l = np.maximum(agent_vel[idx, t, 0] * np.cos(heading[t]) + agent_vel[idx, t, 1] * np.sin(heading[t]), 0.0)
        d_req = np.maximum(ego_need[t] - v_l**2 / (2.0 * lead_brake_decel_mps2), 0.0)
        best = min(best, float(np.min(d[idx] - d_req)))
    return float(np.clip(best, -cap, cap))


def perturbation_failure_rate(failures: np.ndarray) -> float:
    """`failures`: (N,) bool outcomes of the N perturbed re-simulations of one (scene, source)."""
    failures = np.asarray(failures, dtype=bool)
    if failures.size == 0:
        raise ValueError("no perturbation outcomes for this scene")
    return float(failures.mean())
