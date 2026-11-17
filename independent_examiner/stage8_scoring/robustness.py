"""
independent_examiner/stage8_scoring/robustness.py

Supplementary, report-only analyses on top of the common-exam goal score
(the GoalScore itself and the frozen calibration are unchanged):

  competence-gated comfort   comfort scored only on scenes the planner
                             drives competently (official PDMS sub-scores
                             NC = 1, DAC = 1, EP >= ep_min), so a planner
                             cannot look smooth by not driving (e.g. CV).
                             Two variants: each planner on its own passing
                             scenes ("own"), and every ranked planner on the
                             scenes that ALL gate planners pass ("joint",
                             identical scene set -> no selection bias).
  controller share           how much of the simulated comfort value the
                             official LQR + bicycle execution adds on top of
                             the planner's own waypoints (sim - raw).
  safety tail                CVaR_q = mean normalized value of the worst q
                             share of scenes, and tail rate = share of scenes
                             worse than the reference population's worst q
                             (normalized < q; reference itself = q).
  log bootstrap              95% CI by resampling LOGS (scenes of one log are
                             correlated) and pairwise P(score_a > score_b).

All family / metric aggregation mirrors scorer.score_metric: metric score =
mean over its exam families, goal score = mean over common metrics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from independent_examiner.stage4_evidence.evidence_store import EvidenceStore
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration


def normalized_items(store: EvidenceStore, calib: FrozenCalibration, spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Per (common metric, family): per-scene normalized values aligned with store.tokens (NaN outside the family / undefined)."""
    goal, source = spec["goal"], spec["planner"]
    vals = store.values(source)
    out = []
    for it in spec["common_exam"]:
        v = vals[it["metric"]]
        for fam in it["scenarios"]:
            mask = store.family_mask(goal, fam) & np.isfinite(v)
            if not mask.any():
                continue
            arr = np.full(len(v), np.nan)
            arr[mask], _ = calib.normalize(it["metric"], fam, v[mask])
            out.append({"metric": it["metric"], "family": fam, "values": arr})
    return out


def _aggregate(items: List[Dict[str, Any]], stat, scene_mask: Optional[np.ndarray] = None, weights: Optional[np.ndarray] = None) -> float:
    """100 * mean over metrics of (mean over families of stat(values, weights)); families with no scene left are skipped."""
    per_metric: Dict[str, List[float]] = {}
    for it in items:
        ok = np.isfinite(it["values"])
        if scene_mask is not None:
            ok &= scene_mask
        w = None if weights is None else weights[ok]
        if not ok.any() or (w is not None and w.sum() == 0):
            continue
        per_metric.setdefault(it["metric"], []).append(stat(it["values"][ok], w))
    if not per_metric:
        return float("nan")
    return 100.0 * float(np.mean([np.mean(v) for v in per_metric.values()]))


def _mean(x: np.ndarray, w: Optional[np.ndarray]) -> float:
    return float(np.average(x, weights=w))


def _cvar(q: float):
    def stat(x: np.ndarray, w: Optional[np.ndarray]) -> float:
        if w is not None:  # expand bootstrap multiplicities
            x = np.repeat(x, w.astype(int))
        k = max(1, int(np.ceil(q * len(x))))
        return float(np.sort(x)[:k].mean())
    return stat


def _tail_rate(q: float):
    def stat(x: np.ndarray, w: Optional[np.ndarray]) -> float:
        return float(np.average(x < q, weights=w))
    return stat


def competence_mask(subscores: Dict[str, np.ndarray], ep_min: float) -> np.ndarray:
    return (subscores["no_collision"] == 1.0) & (subscores["drivable_area_compliance"] == 1.0) & (subscores["ego_progress"] >= ep_min)


def log_bootstrap_weights(logs: Sequence[str], n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_scenes) integer weights: each draw resamples logs with replacement."""
    uniq, idx = np.unique(np.asarray(logs), return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) for _ in range(n_boot)])
    return counts[:, idx].astype(float)


def _with_ci(fn, weights: Optional[np.ndarray]) -> Dict[str, float]:
    point = fn(None)
    if weights is None:
        return {"point": point}
    draws = np.array([fn(w) for w in weights])
    return {"point": point, "ci_low": float(np.nanpercentile(draws, 2.5)), "ci_high": float(np.nanpercentile(draws, 97.5)), "draws": draws}


def pairwise_prob(draws: Dict[str, np.ndarray]) -> Dict[str, float]:
    names = sorted(draws)
    return {f"{a}|{b}": float(np.mean(draws[a] > draws[b])) for i, a in enumerate(names) for b in names[i + 1 :]}


def separable_groups(points: Dict[str, float], draws: Dict[str, np.ndarray], alpha: float = 0.05) -> List[List[str]]:
    """Order planners by point score (desc) and start a new group whenever the next planner is
    significantly below EVERY member of the current group (P(a > b) >= 1 - alpha/2)."""
    order = sorted(points, key=lambda p: -points[p])
    groups: List[List[str]] = []
    for p in order:
        if groups and not all(np.mean(draws[q] > draws[p]) >= 1 - alpha / 2 for q in groups[-1]):
            groups[-1].append(p)
        else:
            groups.append([p])
    return groups


def robustness_analysis(
    store: EvidenceStore,
    calib: FrozenCalibration,
    specs: Dict[str, Dict[str, Dict[str, Any]]],
    subscores: Dict[str, Dict[str, np.ndarray]],
    logs: Sequence[str],
    *,
    ep_min: float = 0.5,
    tail_q: float = 0.10,
    gate_planners: Sequence[str] = (),
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    """specs[goal][planner] = ExamSpecification; subscores[planner][col] = PDMS sub-scores aligned with store.tokens."""
    weights = log_bootstrap_weights(logs, n_boot, seed) if n_boot > 0 else None
    out: Dict[str, Any] = {"params": {"ep_min": ep_min, "tail_q": tail_q, "n_boot": n_boot, "seed": seed, "gate_planners": list(gate_planners)}}

    for goal, by_planner in specs.items():
        items = {p: normalized_items(store, calib, s) for p, s in by_planner.items()}
        res: Dict[str, Any] = {"goal_score": {}}
        for p, it in items.items():
            res["goal_score"][p] = _with_ci(lambda w, it=it: _aggregate(it, _mean, weights=w), weights)
        if goal == "comfort":
            gates = {p: competence_mask(subscores[p], ep_min) for p in items if p in subscores}
            joint = np.logical_and.reduce([gates[p] for p in gate_planners if p in gates]) if gate_planners else None
            res["gated_own"], res["gated_joint"], res["gate_pass_rate"] = {}, {}, {}
            for p, it in items.items():
                if p not in gates:
                    continue
                res["gate_pass_rate"][p] = float(gates[p].mean())
                res["gated_own"][p] = _with_ci(lambda w, it=it, m=gates[p]: _aggregate(it, _mean, m, w), weights)
                if joint is not None:
                    res["gated_joint"][p] = _with_ci(lambda w, it=it: _aggregate(it, _mean, joint, w), weights)
            res["joint_gate_scenes"] = int(joint.sum()) if joint is not None else None
            res["controller_share"] = controller_share(store, list(items))
        if goal == "safety":
            res["cvar"] = {p: {"point": _aggregate(it, _cvar(tail_q))} for p, it in items.items()}
            res["tail_rate"] = {p: _with_ci(lambda w, it=it: _aggregate(it, _tail_rate(tail_q), weights=w), weights) for p, it in items.items()}
        if weights is not None:
            for key in ("goal_score", "gated_own", "gated_joint", "tail_rate"):
                if key in res and res[key]:
                    draws = {p: r["draws"] for p, r in res[key].items()}
                    pts = {p: r["point"] for p, r in res[key].items()}
                    if key == "tail_rate":  # lower is better: rank by negated rate
                        draws, pts = {p: -d for p, d in draws.items()}, {p: -v for p, v in pts.items()}
                    res[f"{key}_pairwise"] = pairwise_prob(draws)
                    res[f"{key}_groups"] = separable_groups(pts, draws)
            for key in ("goal_score", "gated_own", "gated_joint", "tail_rate"):
                for r in res.get(key, {}).values():
                    r.pop("draws", None)
        out[goal] = res
    return out


def controller_share(store: EvidenceStore, planners: Sequence[str], metrics=("lon_jerk_rms", "lat_jerk_rms", "heading_jitter")) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Median raw (planner waypoints) vs simulated (official LQR + bicycle) comfort value per planner."""
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for p in planners:
        v = store.values(p)
        out[p] = {}
        for m in metrics:
            sim, raw = v[m], v.get(f"raw__{m}")
            if raw is None:
                continue
            ok = np.isfinite(sim) & np.isfinite(raw)
            out[p][m] = {"raw_median": float(np.median(raw[ok])), "sim_median": float(np.median(sim[ok])), "added_median": float(np.median(sim[ok] - raw[ok]))}
    return out
