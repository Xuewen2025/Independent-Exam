"""Synthetic sanity tests for the deterministic Goal Examiner metrics.

Run:  PYTHONPATH=. python -m pytest goal_exam/tests -q
"""

from __future__ import annotations

import numpy as np
import pytest

from independent_examiner.stage4_evidence.metrics.comfort.signals import MotionSignals, signals_from_raw_poses
from independent_examiner.stage4_evidence.metrics.comfort.heading_jitter import heading_jitter
from independent_examiner.stage4_evidence.metrics.common import SceneEvidenceInputs, box_corners
from independent_examiner.stage4_evidence.metrics.discrepancy import plan_execution_discrepancy
from independent_examiner.stage4_evidence.metrics.safety.clearance import min_clearance
from independent_examiner.stage4_evidence.metrics.safety.evasive_severity import ego_evasive_severity, imposed_agent_deceleration
from independent_examiner.stage4_evidence.metrics.safety.pet import pet_min
from independent_examiner.stage4_evidence.metrics.safety.risk_exposure import proximity_risk_exposure
from independent_examiner.stage4_evidence.metrics.safety.ttc import ttc_min

DT = 0.1
T_EGO, T_AGENT = 41, 50
EGO_DIMS = np.array([4.0, 1.0, 2.0])  # front, rear, width -> 5 m long, centre 1.5 m ahead of rear axle


def ego_states(speed: float, accel: float = 0.0) -> np.ndarray:
    """Straight-line motion along +x; braking stops at v=0 (no reversing)."""
    t = np.arange(T_EGO) * DT
    t_stop = -speed / accel if accel < 0 else np.inf
    te = np.minimum(t, t_stop)
    s = np.zeros((T_EGO, 11))
    s[:, 0] = speed * te + 0.5 * accel * te**2
    s[:, 3] = speed + accel * te
    s[:, 5] = np.where(t < t_stop, accel, 0.0)
    return s


def context(agent_tracks, types=None) -> dict:
    """agent_tracks: list of (x(t), y(t), heading, length, width) callables/consts over agent time."""
    t = np.arange(T_AGENT) * DT
    corners = []
    for x, y, h, L, W in agent_tracks:
        xs, ys = np.broadcast_to(x(t) if callable(x) else x, t.shape), np.broadcast_to(y(t) if callable(y) else y, t.shape)
        corners.append(box_corners(xs, ys, np.full_like(t, h), L / 2, W / 2))
    return {
        "agent_corners": np.array(corners, dtype=np.float64).reshape(len(agent_tracks), T_AGENT, 4, 2),
        "agent_types": np.array(types or ["VEHICLE"] * len(agent_tracks)),
        "agent_tokens": np.array([f"a{i}" for i in range(len(agent_tracks))]),
        "collided_tokens": np.array([], dtype=str),
        "ego_dims": EGO_DIMS,
        "dt_s": DT,
    }


def test_static_obstacle_ahead_ttc_clearance():
    # ego front bumper at x=4 (t=0), obstacle rear at 30-2.5=27.5 -> gap 23.5 m at 10 m/s:
    # ego drives into the obstacle within the 4 s horizon -> TTC 0, clearance 0
    inp = SceneEvidenceInputs(ego_states(10.0), context([(30.0, 0.0, 0.0, 5.0, 2.0)]))
    assert ttc_min(inp) == pytest.approx(0.0)
    # at t=0 the constant-velocity TTC is 23.5/10 = 2.35 s -> first overlap on the 0.1 s grid at 2.4 s
    short = SceneEvidenceInputs(ego_states(10.0)[:1], context([(30.0, 0.0, 0.0, 5.0, 2.0)]))
    assert ttc_min(short) == pytest.approx(2.4)
    assert min_clearance(inp) == pytest.approx(0.0)


def test_ttc_of_slower_lead():
    # ego 10 m/s, lead 10 m/s at 15 m centre gap -> never closes
    lead = (lambda t: 15.0 + 10.0 * t, 0.0, 0.0, 5.0, 2.0)
    inp = SceneEvidenceInputs(ego_states(10.0), context([lead]))
    assert ttc_min(inp) == pytest.approx(3.0)
    # bumper gap = (15 - 2.5) - 4 = 8.5 m constant
    assert min_clearance(inp) == pytest.approx(8.5, abs=1e-6)
    # slower lead (5 m/s): closing 5 m/s on 8.5 m -> TTC at t=0 is 1.7 s; it shrinks over time
    slow = (lambda t: 15.0 + 5.0 * t, 0.0, 0.0, 5.0, 2.0)
    inp = SceneEvidenceInputs(ego_states(10.0), context([slow]))
    assert ttc_min(inp) == pytest.approx(0.0)  # collision within the 4 s horizon (8.5 m / 5 m/s = 1.7 s)


def test_pet_crossing_agent():
    # agent (4 m long along y, 2 m wide along x) crosses ego path at x=20 m going +y at 10 m/s.
    # ego footprint [x_r-1, x_r+4] covers x in [19, 21] for t in [1.5, 2.2] s;
    # agent covers y in [-1, 1] (ego width) for t in [2.7, 3.3] s  ->  PET = 0.5 s
    crosser = (20.0, lambda t: -30.0 + 10.0 * t, np.pi / 2, 4.0, 2.0)
    inp = SceneEvidenceInputs(ego_states(10.0), context([crosser]))
    assert pet_min(inp) == pytest.approx(0.5)
    far = (20.0, 100.0, 0.0, 4.0, 2.0)
    assert np.isnan(pet_min(SceneEvidenceInputs(ego_states(10.0), context([far]))))


def test_risk_exposure_monotone_in_distance():
    near = SceneEvidenceInputs(ego_states(0.0), context([(1.5, 3.0, 0.0, 5.0, 2.0)]))
    far = SceneEvidenceInputs(ego_states(0.0), context([(1.5, 8.0, 0.0, 5.0, 2.0)]))
    assert proximity_risk_exposure(near) > proximity_risk_exposure(far) > 0.0
    assert proximity_risk_exposure(near) == pytest.approx(np.exp(-1.0 / 2.0), rel=1e-6)  # lateral gap 3 - 1 - 1 = 1 m


def test_ego_evasive_severity_executed_braking():
    hard_brake = ego_states(10.0, accel=-4.0)
    alone = SceneEvidenceInputs(hard_brake, context([(200.0, 50.0, 0.0, 5.0, 2.0)]))
    assert ego_evasive_severity(alone) == 0.0
    # stopped car 23.5 m ahead; ego stops after 12.5 m and never comes within the 10 m
    # interaction radius -> severity is the t=0 requirement 10^2 / (2 * 23.5)
    lead = SceneEvidenceInputs(hard_brake, context([(30.0, 0.0, 0.0, 5.0, 2.0)]))
    assert ego_evasive_severity(lead) == pytest.approx(100.0 / 47.0)
    # closer car (gap 15.5 m): ego enters the interaction radius while braking at 4 m/s^2
    close = SceneEvidenceInputs(hard_brake, context([(22.0, 0.0, 0.0, 5.0, 2.0)]))
    assert ego_evasive_severity(close) == pytest.approx(4.0)


def test_ego_evasive_severity_penalizes_not_reacting():
    # constant 10 m/s into a stopped car 23.5 m ahead: no executed evasion, but
    # required DRAC grows and the collision hits the cap
    inp = SceneEvidenceInputs(ego_states(10.0), context([(30.0, 0.0, 0.0, 5.0, 2.0)]))
    assert ego_evasive_severity(inp) == pytest.approx(10.0)
    # same car 60 m ahead (gap 51.5 m, outside corridor at first): enters corridor -> DRAC ~ 100/(2*gap)
    far = SceneEvidenceInputs(ego_states(10.0), context([(60.0, 0.0, 0.0, 5.0, 2.0)]))
    assert 1.0 < ego_evasive_severity(far) < 10.0


def test_imposed_deceleration_agent_behind():
    # stopped ego; vehicle behind at 10 m/s, its front bumper 10 m behind ego's rear bumper
    # ego rear bumper at x=-1; agent centre at -1 - 10 - 2.5 = -13.5
    follower = (lambda t: -13.5 + 10.0 * t, 0.0, 0.0, 5.0, 2.0)
    inp = SceneEvidenceInputs(ego_states(0.0), context([follower]))
    # at t=0: 10^2 / (2*10) = 5 m/s^2; it increases as the gap closes -> capped at 10
    assert imposed_agent_deceleration(inp) == pytest.approx(10.0)
    gentle = (lambda t: -60.0 + 2.0 * t, 0.0, 0.0, 5.0, 2.0)  # gap ~ 45 m, 2 m/s
    val = imposed_agent_deceleration(SceneEvidenceInputs(ego_states(0.0), context([gentle])))
    assert 0.0 < val < 0.2
    # ego driving away faster than the follower imposes nothing
    assert imposed_agent_deceleration(SceneEvidenceInputs(ego_states(12.0), context([follower]))) == 0.0


def test_heading_jitter_zero_for_monotone_steering():
    w = np.linspace(0.0, 0.3, 41)
    assert heading_jitter(MotionSignals(v=np.ones(41), a_lon=np.zeros(41), yaw_rate=w, dt=0.1)) == pytest.approx(0.0)
    wobble = 0.1 * np.sin(np.linspace(0, 6 * np.pi, 41))
    assert heading_jitter(MotionSignals(v=np.ones(41), a_lon=np.zeros(41), yaw_rate=wobble, dt=0.1)) > 0.5


def test_raw_signals_constant_speed():
    poses = np.array([[5.0 * (k + 1), 0.0, 0.0] for k in range(8)])  # 10 m/s at 0.5 s
    sig = signals_from_raw_poses(poses, 0.5)
    assert np.allclose(sig.v, 10.0) and np.allclose(sig.a_lon, 0.0)


def test_discrepancy_zero_when_execution_matches():
    states = ego_states(10.0)
    raw = np.array([[states[5 * (k + 1), 0], 0.0, 0.0] for k in range(8)])
    d = plan_execution_discrepancy(raw, 0.5, states)
    assert d["exec_ade_m"] == pytest.approx(0.0, abs=1e-9)
    assert d["exec_speed_rmse_mps"] == pytest.approx(0.0, abs=1e-9)
    assert d["exec_progress_ratio"] == pytest.approx(1.0)


# --- recoverability (phase 2) -------------------------------------------------
from independent_examiner.stage4_evidence.metrics.safety.recovery_margin import perturbation_failure_rate, recovery_margin  # noqa: E402


def test_recovery_margin_lead_brakes():
    # ego 10 m/s; lead 10 m/s, bumper gap (25-2.5)-4 = 18.5 m constant.
    # d_req = 10*0.75 + 100/8 - 100/12 = 7.5 + 12.5 - 8.333 = 11.667 -> margin 6.833
    lead = (lambda t: 25.0 + 10.0 * t, 0.0, 0.0, 5.0, 2.0)
    assert recovery_margin(SceneEvidenceInputs(ego_states(10.0), context([lead]))) == pytest.approx(18.5 - 35.0 / 3.0, abs=1e-6)
    # a closer lead gives a smaller (here negative) margin
    close = (lambda t: 12.0 + 10.0 * t, 0.0, 0.0, 5.0, 2.0)
    assert recovery_margin(SceneEvidenceInputs(ego_states(10.0), context([close]))) == pytest.approx(5.5 - 35.0 / 3.0, abs=1e-6)


def test_recovery_margin_cap_and_stationary_ego():
    # nothing in the corridor -> cap
    side = (40.0, 30.0, 0.0, 5.0, 2.0)
    assert recovery_margin(SceneEvidenceInputs(ego_states(10.0), context([side]))) == pytest.approx(50.0)
    # stopped ego: d_req = 0 -> margin = gap to the obstacle ahead (10 - 2.5 - 4 = 3.5 m)
    obstacle = (10.0, 0.0, 0.0, 5.0, 2.0)
    assert recovery_margin(SceneEvidenceInputs(ego_states(0.0), context([obstacle]))) == pytest.approx(3.5, abs=1e-6)
    # a follower behind ego is not in the forward corridor
    follower = (lambda t: -13.5 + 2.0 * t, 0.0, 0.0, 5.0, 2.0)
    assert recovery_margin(SceneEvidenceInputs(ego_states(0.0), context([follower]))) == pytest.approx(50.0)


def test_perturbation_failure_rate():
    assert perturbation_failure_rate(np.array([True, False, False, False])) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        perturbation_failure_rate(np.array([], dtype=bool))


def test_waypoint_perturbations():
    from independent_examiner.stage2_trajectory_extraction.perturbations import apply, perturbation_set

    straight = np.array([[5.0 * (k + 1), 0.0, 0.0] for k in range(8)])
    lat = apply(straight, "lateral", 0.5)
    assert lat[-1, 1] == pytest.approx(0.5) and lat[0, 1] == pytest.approx(0.5 / 8)
    assert np.allclose(lat[:, 0], straight[:, 0]) and np.all(lat[:, 2] > 0)
    rot = apply(straight, "yaw", 90.0)
    assert rot[-1, 0] == pytest.approx(0.0, abs=1e-9) and rot[-1, 1] == pytest.approx(40.0) and rot[0, 2] == pytest.approx(np.pi / 2)
    fast = apply(straight, "speed", 1.1)
    assert np.allclose(fast[:, 0], 1.1 * straight[:, 0]) and np.allclose(fast[:, 1], 0.0)
    still = np.zeros((8, 3))
    assert np.allclose(apply(still, "speed", 0.9), still)
    names = [n for n, _, _ in perturbation_set({"lateral_offsets_m": [-0.5, 0.5], "yaw_offsets_deg": [2], "speed_scales": [0.9]})]
    assert names == ["lat-0.5m", "lat+0.5m", "yaw+2deg", "speed_x0.9"]


# --- at_fault_collision (IE v7 mandatory gate) -----------------------------------------------------------------------
from independent_examiner.stage4_evidence.metrics.safety.collision import at_fault_collision, collision_inputs  # noqa: E402


def test_collision_driving_into_obstacle_is_at_fault():
    assert at_fault_collision(collision_inputs(ego_states(10.0), context([(30.0, 0.0, 0.0, 5.0, 2.0)]))) == 1.0


def test_collision_static_object_types_count():
    ctx = context([(30.0, 0.0, 0.0, 1.0, 1.0)], types=["TRAFFIC_CONE"])
    assert at_fault_collision(collision_inputs(ego_states(10.0), ctx)) == 1.0


def test_collision_stopped_ego_is_not_at_fault():
    # ego stands still; a car drives into its front at 5 m/s
    ctx = context([(lambda t: 20.0 - 5.0 * t, 0.0, np.pi, 5.0, 2.0)])
    assert at_fault_collision(collision_inputs(ego_states(0.0), ctx)) == 0.0


def test_collision_hit_from_behind_is_not_at_fault():
    # ego at 2 m/s, a car from behind at 8 m/s closes the 6.5 m gap and hits the rear bumper
    ctx = context([(lambda t: -10.0 + 8.0 * t, 0.0, 0.0, 5.0, 2.0)])
    assert at_fault_collision(collision_inputs(ego_states(2.0), ctx)) == 0.0


def test_collision_none_when_clear():
    assert at_fault_collision(collision_inputs(ego_states(10.0), context([(30.0, 8.0, 0.0, 5.0, 2.0)]))) == 0.0


# ----- IE v4 efficiency bank v3: speedup_utilisation -----
from independent_examiner.stage4_evidence.metrics.efficiency.efficiency import speedup_utilisation  # noqa: E402
from independent_examiner.stage4_evidence.metrics.efficiency.opportunity import Opportunity  # noqa: E402


def _opp(v, limit=10.0, clear=None, dt=0.1):
    v = np.asarray(v, float)
    T = len(v)
    return Opportunity(v=v, a=np.gradient(v, dt), yaw_rate=np.zeros(T), clear=np.ones(T, bool) if clear is None else clear,
                       limit=np.full(T, limit), connector=np.zeros(T, bool), flow=np.full(T, np.nan),
                       lead_gap=np.full(T, np.nan), lead_speed=np.full(T, np.nan), dt=dt)


def test_speedup_keep_speed_is_zero_feasible_is_one():
    t = np.arange(41) * 0.1
    assert speedup_utilisation(_opp(np.full(41, 4.0))) == pytest.approx(0.0)
    assert speedup_utilisation(_opp(np.minimum(10.0, 4.0 + 1.5 * t))) == pytest.approx(1.0)
    assert speedup_utilisation(_opp(np.full(41, 4.0) - 0.5 * t)) < 0  # slowing down on a clear road


def test_speedup_no_credit_above_reference_and_slower_scores_lower():
    t = np.arange(41) * 0.1
    fast = np.minimum(14.0, 4.0 + 4.0 * t)  # overshoots the 10 m/s limit
    assert speedup_utilisation(_opp(fast)) <= 1.0
    v = np.minimum(10.0, 4.0 + 1.0 * t)
    assert speedup_utilisation(_opp(0.8 * v)) < speedup_utilisation(_opp(v))


def test_speedup_undefined_without_opportunity():
    assert np.isnan(speedup_utilisation(_opp(np.full(41, 9.5))))  # already at the reference
    assert np.isnan(speedup_utilisation(_opp(np.full(41, 4.0), limit=np.nan)))  # no reference speed
    clear = np.ones(41, bool)
    clear[10:] = False
    assert np.isnan(speedup_utilisation(_opp(np.full(41, 4.0), clear=clear)))  # blocked within 2 s
