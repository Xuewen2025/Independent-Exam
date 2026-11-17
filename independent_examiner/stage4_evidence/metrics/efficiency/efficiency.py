"""
independent_examiner/stage4_evidence/metrics/efficiency/efficiency.py

IE v4, efficiency goal (stage1_goal_definition/v4/banks/efficiency.yaml). Every metric is conditioned on the scene's
opportunity (opportunity.py) and uses no reference trajectory. NaN = the scene offers no such opportunity
(fewer than min_samples qualifying samples).

  speed_utilisation facet
    speedup_utilisation bank v3: share of the feasible extra distance (accelerating at 1.5 m/s^2 towards the reference
                        speed) gained over keeping the initial speed, on the clear prefix; only if ego starts below the
                        reference. Replaces limit_utilisation, whose variance was ~95% scene (initial speed), not planner
                                                                                                       higher better
    limit_utilisation   (banks v1, v2) mean over clear samples with a posted limit of min(v / limit, 1)  higher better
    flow_utilisation    mean over clear samples with traffic flow of min(v / flow, 1)                 higher better
  hesitation facet
    hesitation_time     seconds ego is slower than slow_mps while its path is clear                   lower better
    unnecessary_decel   speed shed [m/s] while the path is clear, ego is BELOW the reference speed (posted limit, or
                        the traffic flow where no limit is posted), on a lane (not a connector) and not turning
                        (|yaw rate| < max_yaw_rate); NaN without a reference speed. Settling back after
                        overshooting is therefore not counted (user decision 2026-11-12)        lower better
  following_gap facet (a moving same-direction lead in the corridor, ego moving)
    headway_excess      mean max(0, gap / v - target_headway_s), capped at cap_s                       lower better
    lead_speed_deficit  mean max(0, v_lead - v) / v_lead over samples with an ample gap (gap / v > ample_headway_s)
                                                                                                       lower better
Caps at 1 (utilisation) and the one-sided headway penalty mean that speeding or tailgating never earns credit.
"""

from __future__ import annotations

import numpy as np

from independent_examiner.stage4_evidence.metrics.efficiency.opportunity import Opportunity


def _mean(x: np.ndarray, mask: np.ndarray, min_samples: int) -> float:
    return float(np.mean(x[mask])) if mask.sum() >= min_samples else float("nan")


def limit_utilisation(o: Opportunity, min_samples: int = 10) -> float:
    m = o.clear & np.isfinite(o.limit) & (o.limit > 0)
    return _mean(np.minimum(np.maximum(o.v, 0) / np.where(m, o.limit, 1.0), 1.0), m, min_samples)


def _clear_prefix(o: Opportunity) -> int:
    """Number of samples from t = 0 until the corridor is first blocked."""
    b = np.flatnonzero(~o.clear)
    return len(o.clear) if len(b) == 0 else int(b[0])


def speedup_utilisation(o: Opportunity, comfort_accel: float = 1.5, min_gap_mps: float = 1.0, min_samples: int = 20) -> float:
    """Bank v3 (user decision 2026-11-12). Share of the FEASIBLE extra distance ego gains over keeping its initial speed
    v0, on the clear prefix of the horizon:
        (sum min(v, ref) - n v0) / (sum min(ref, v0 + comfort_accel t) - n v0),   clipped to [-1, 1]
    ref = median reference speed (posted limit, else traffic flow) on the prefix. Defined only if the path is clear for
    >= min_samples from t = 0 and v0 <= ref - min_gap_mps (an opportunity to speed up). Subtracting the shared initial
    speed scores the planner's own choice, not the scene; speed above ref earns nothing."""
    n = _clear_prefix(o)
    if n < min_samples:
        return float("nan")
    ref = np.where(np.isfinite(o.limit) & (o.limit > 0), o.limit, o.flow)[:n]
    if not np.isfinite(ref).any():
        return float("nan")
    ref = float(np.nanmedian(ref))
    v0 = float(o.v[0])
    if v0 > ref - min_gap_mps:
        return float("nan")
    t = np.arange(n) * o.dt
    gain = np.sum(np.minimum(o.v[:n], ref)) - n * v0
    feasible = np.sum(np.minimum(ref, v0 + comfort_accel * t)) - n * v0
    return float(np.clip(gain / feasible, -1.0, 1.0))


def flow_utilisation(o: Opportunity, min_samples: int = 10) -> float:
    m = o.clear & np.isfinite(o.flow) & (o.flow > 0)
    return _mean(np.minimum(np.maximum(o.v, 0) / np.where(m, o.flow, 1.0), 1.0), m, min_samples)


def hesitation_time(o: Opportunity, slow_mps: float = 2.0, min_samples: int = 10) -> float:
    if o.clear.sum() < min_samples:
        return float("nan")
    return float(np.sum(o.clear & (o.v < slow_mps)) * o.dt)


def unnecessary_decel(o: Opportunity, max_yaw_rate: float = 0.1, min_samples: int = 10) -> float:
    ref = np.where(np.isfinite(o.limit) & (o.limit > 0), o.limit, o.flow)  # posted limit, else traffic flow
    m = o.clear & ~o.connector & (np.abs(o.yaw_rate) < max_yaw_rate) & np.isfinite(ref) & (o.v < ref)
    if m.sum() < min_samples:
        return float("nan")
    return float(np.sum(np.maximum(-o.a[m], 0.0)) * o.dt)


def _following(o: Opportunity, min_ego_mps: float = 1.0) -> np.ndarray:
    return np.isfinite(o.lead_gap) & (o.lead_speed > 1.0) & (o.v > min_ego_mps)


def headway_excess(o: Opportunity, target_headway_s: float = 3.0, cap_s: float = 5.0, min_samples: int = 10) -> float:
    m = _following(o)
    thw = np.where(m, o.lead_gap / np.maximum(o.v, 1e-6), 0.0)
    return _mean(np.minimum(np.maximum(thw - target_headway_s, 0.0), cap_s), m, min_samples)


def lead_speed_deficit(o: Opportunity, ample_headway_s: float = 2.0, min_samples: int = 10) -> float:
    m = _following(o)
    m &= np.where(m, o.lead_gap / np.maximum(o.v, 1e-6), 0.0) > ample_headway_s
    d = np.where(m, np.maximum(o.lead_speed - o.v, 0.0) / np.maximum(o.lead_speed, 1e-6), 0.0)
    return _mean(d, m, min_samples)


EFFICIENCY_METRICS = {  # bank v3: speedup_utilisation replaces limit_utilisation (kept above for the record)
    "speedup_utilisation": speedup_utilisation,
    "flow_utilisation": flow_utilisation,
    "hesitation_time": hesitation_time,
    "unnecessary_decel": unnecessary_decel,
    "headway_excess": headway_excess,
    "lead_speed_deficit": lead_speed_deficit,
}
