"""
independent_examiner/stage4_evidence/metrics/registry.py

Binds evidence-bank `metric_name`s to their deterministic implementations
and computes every evidence value for one (scene, trajectory source):

  <metric_name>          exam evidence, on the pdm_simulated trajectory
                         (perturbation_failure_rate: on the stored outcomes of the
                         official re-simulation of perturbed raw waypoints,
                         independent_examiner/stage2_trajectory_extraction/extract_perturbation_inputs.py)
  raw__<metric_name>     comfort metrics re-run on the planner_raw waypoints (diagnostic)
  exec_*                 plan_execution_discrepancy (diagnostic)

Every `status: implemented` bank entry must be bound here (and vice
versa) -- checked by `check_bank_bindings`, so the bank the LLM sees and
the code that runs can never drift apart.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from independent_examiner.stage4_evidence.metrics.comfort.curvature_variation import curvature_variation
from independent_examiner.stage4_evidence.metrics.comfort.heading_jitter import heading_jitter
from independent_examiner.stage4_evidence.metrics.comfort.consistency import (
    replan_position_deviation,
    replan_speed_deviation,
    start_accel_discontinuity,
)
from independent_examiner.stage4_evidence.metrics.comfort.lateral_accel import lat_accel_peak, lat_accel_rms
from independent_examiner.stage4_evidence.metrics.comfort.lateral_jerk import lat_jerk_rms
from independent_examiner.stage4_evidence.metrics.comfort.longitudinal_accel import lon_accel_rms, peak_braking
from independent_examiner.stage4_evidence.metrics.comfort.longitudinal_jerk import lon_jerk_rms
from independent_examiner.stage4_evidence.metrics.comfort.signals import signals_from_raw_poses, signals_from_sim_states
from independent_examiner.stage4_evidence.metrics.common import SceneEvidenceInputs
from independent_examiner.stage4_evidence.metrics.discrepancy import plan_execution_discrepancy
from independent_examiner.stage4_evidence.metrics.safety.clearance import min_clearance
from independent_examiner.stage4_evidence.metrics.safety.evasive_severity import ego_evasive_severity, imposed_agent_deceleration
from independent_examiner.stage4_evidence.metrics.safety.pet import pet_min
from independent_examiner.stage4_evidence.metrics.safety.recovery_margin import perturbation_failure_rate, recovery_margin
from independent_examiner.stage4_evidence.metrics.safety.risk_exposure import proximity_risk_exposure
from independent_examiner.stage4_evidence.metrics.safety.ttc import ttc_min
from independent_examiner.stage4_evidence.metrics.rules.road import drivable_area_margin, lane_center_offset, road_departure_depth, wrong_way_distance
from independent_examiner.stage4_evidence.metrics.rules.signals import red_light_entry_speed, red_light_violation
from independent_examiner.stage4_evidence.metrics.rules.speed import overspeed_distance, speed_excess_max
from independent_examiner.stage4_evidence.metrics.efficiency.efficiency import EFFICIENCY_METRICS
from independent_examiner.stage4_evidence.metrics.efficiency.opportunity import opportunity
from independent_examiner.paths import IE_CONFIG
from independent_examiner.registry import load_bank

SAFETY_METRICS: Dict[str, Callable[..., float]] = {
    "ttc_min": ttc_min,
    "pet_min": pet_min,
    "min_clearance": min_clearance,
    "proximity_risk_exposure": proximity_risk_exposure,
    "ego_evasive_severity": ego_evasive_severity,
    "imposed_agent_deceleration": imposed_agent_deceleration,
    "recovery_margin": recovery_margin,
}
# Metrics computed from precomputed official re-simulation outcomes, not from SceneEvidenceInputs.
PERTURBATION_METRICS: Dict[str, Callable[..., float]] = {
    "perturbation_failure_rate": perturbation_failure_rate,
}
COMFORT_METRICS: Dict[str, Callable[..., float]] = {
    "lon_accel_rms": lon_accel_rms,
    "lon_jerk_rms": lon_jerk_rms,
    "peak_braking": peak_braking,
    "lat_accel_rms": lat_accel_rms,
    "lat_jerk_rms": lat_jerk_rms,
    "heading_jitter": heading_jitter,
    "curvature_variation": curvature_variation,
}
BINDINGS = {"safety": {**SAFETY_METRICS, **PERTURBATION_METRICS}, "comfort": COMFORT_METRICS}

# IE v2 (IE_CONFIG=v2): in-plan comfort additions, comfort metrics on the raw plan + previous frame, rule_compliance.
COMFORT_V2_SIGNAL_METRICS: Dict[str, Callable[..., float]] = {"lat_accel_peak": lat_accel_peak}
COMFORT_V2_PLAN_METRICS: Dict[str, Callable[..., float]] = {
    "start_accel_discontinuity": start_accel_discontinuity,
    "replan_position_deviation": replan_position_deviation,
    "replan_speed_deviation": replan_speed_deviation,
}
RULE_METRICS: Dict[str, Callable[..., float]] = {
    "red_light_violation": red_light_violation,
    "red_light_entry_speed": red_light_entry_speed,
    "speed_excess_max": speed_excess_max,
    "overspeed_distance": overspeed_distance,
    "drivable_area_margin": drivable_area_margin,
    "wrong_way_distance": wrong_way_distance,
    "lane_center_offset": lane_center_offset,
}
RULE_NEEDS_EGO_DIMS = ("red_light_violation", "red_light_entry_speed", "drivable_area_margin")
COMFORT_METRICS = {**COMFORT_METRICS, **COMFORT_V2_SIGNAL_METRICS}
# Every implemented metric of every config version; the active config's banks select from these.
ROAD_SAFETY_METRICS = {"road_departure_depth": road_departure_depth}  # IE v3: safety metrics on the rule context (need ego dims)
KNOWN = {"safety": {**SAFETY_METRICS, **PERTURBATION_METRICS, **ROAD_SAFETY_METRICS}, "comfort": {**COMFORT_METRICS, **COMFORT_V2_PLAN_METRICS},
         "rule_compliance": RULE_METRICS, "efficiency": EFFICIENCY_METRICS}  # efficiency: IE v4
V1_BINDINGS = BINDINGS


def check_bank_bindings() -> Dict[str, Dict[str, dict]]:
    """Return {goal: {metric_name: params}} for implemented metrics; raise on drift."""
    from independent_examiner.registry import load_goals

    out: Dict[str, Dict[str, dict]] = {}
    for goal in load_goals():
        implemented = {i.metric_name: i.params for i in load_bank(goal) if i.implemented}
        # v1 must bind exactly; later versions bind the subset of KNOWN their banks select
        funcs = V1_BINDINGS[goal] if IE_CONFIG == "v1" else {k: v for k, v in KNOWN[goal].items() if k in implemented}
        if set(implemented) != set(funcs):
            raise RuntimeError(
                f"bank/code drift for {goal}: bank-only={sorted(set(implemented) - set(funcs))}, "
                f"code-only={sorted(set(funcs) - set(implemented))}"
            )
        out[goal] = implemented
    return out


def compute_all(
    sim_states: np.ndarray,
    raw_poses: np.ndarray,
    raw_dt: float,
    context: dict,
    interactive_types,
    params: Dict[str, Dict[str, dict]],
    perturbation_failures: np.ndarray,
    initial_state: np.ndarray = None,
    rule_context: dict = None,
    prev_plan: tuple = None,
) -> Dict[str, float]:
    """prev_plan = (raw_poses, initial_state) of the same source one frame (0.5 s) earlier, or None (IE v2 only)."""
    values: Dict[str, float] = {}
    inp = SceneEvidenceInputs(sim_states, context, interactive_types=interactive_types)
    ps, pc, pr = params.get("safety", {}), params.get("comfort"), params.get("rule_compliance", {})
    for name, fn in SAFETY_METRICS.items():
        if name in ps:
            values[name] = float(fn(inp, **ps[name]))
    for name, fn in PERTURBATION_METRICS.items():
        if name in ps:
            values[name] = float(fn(perturbation_failures))
    for name, fn in ROAD_SAFETY_METRICS.items():
        if name in ps:
            values[name] = float(fn(sim_states, rule_context, context["ego_dims"], **ps[name])) if rule_context is not None else float("nan")
    if pc is not None:
        sim_sig = signals_from_sim_states(sim_states)
        raw_sig = signals_from_raw_poses(raw_poses, raw_dt)
        for name, fn in COMFORT_METRICS.items():
            if name in pc:
                values[name] = float(fn(sim_sig, **pc[name]))
                values[f"raw__{name}"] = float(fn(raw_sig, **pc[name]))
    values.update(plan_execution_discrepancy(raw_poses, raw_dt, sim_states))
    if pc is not None and "start_accel_discontinuity" in pc:
        values["start_accel_discontinuity"] = start_accel_discontinuity(raw_poses, raw_dt, initial_state, **pc["start_accel_discontinuity"])
    if pc is not None and "replan_position_deviation" in pc:
        rp, ip = prev_plan if prev_plan is not None else (None, None)
        values["replan_position_deviation"] = replan_position_deviation(raw_poses, initial_state, rp, ip, **pc["replan_position_deviation"])
        values["replan_speed_deviation"] = replan_speed_deviation(raw_poses, initial_state, rp, ip, **pc["replan_speed_deviation"])
    pe = params.get("efficiency", {})
    if pe:  # IE v4: opportunity signals need the scene context (all objects) and the rule context
        if rule_context is None:
            values.update({name: float("nan") for name in pe})
        else:
            opp = opportunity(sim_states, context, rule_context)
            for name, fn in EFFICIENCY_METRICS.items():
                if name in pe:
                    values[name] = float(fn(opp, **pe[name]))
    for name, fn in RULE_METRICS.items():
        if name in pr:
            extra = (context["ego_dims"],) if name in RULE_NEEDS_EGO_DIMS else ()
            values[name] = float(fn(sim_states, rule_context, *extra, **pr[name]))
    return values
