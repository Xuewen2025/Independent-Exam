"""
independent_examiner/stage8_scoring/competence.py

IE v4: Driving Competence, the composite layer above the goals (user decisions 2026-11-12). It mirrors the score the
planners were trained on, PDMS = NC x DAC x (5 EP + 5 TTC + 2 C) / 12, term for term, with every term replaced by
IE's independent evidence:

  PRIMARY  competence score (PDMS form), per scene, then the mean over scenes:
             C_scene = gate x (5 S_efficiency + 5 S_safety + 2 S_comfort) / 12
           gate = 0 if IE's own at_fault_collision = 1 (the NC analogue; no DAC analogue, user decision), else 1;
           S_g = the scene's 0-100 score in goal g's frozen exam. In a PAIRWISE comparison a scene uses only the
           metrics (paired_items) and goals (paired_goal_scores) with evidence for BOTH plans (paired_goal_scores; whether e.g. efficiency has an opportunity can depend on
           the plan's own trajectory), and the weights are renormalised over those goals. Same aggregation as PDMS, independent measurements: a
           ranking change against PDMS is then due to the measurements, not to the choice of aggregation.

  ROBUSTNESS (does the verdict depend on the weights 5 / 5 / 2?), pairwise, from JOINT bootstrap draws of the per-goal score differences d_g = S_g(A) - S_g(B) (the same log resample
for every goal, so goal differences keep their correlation):

  verdict (primary)   per goal: "better" if the 95% CI of d_g is > 0, "worse" if < 0, else "tie";
                      A dominates B  <=>  no goal worse and at least one better  -> "A better"
                      B dominates A  -> "B better";  all ties -> "equal";  better on some, worse on others -> "trade-off"
  weight-robust       w ~ Dirichlet(1, ..., 1) over the goals (every weighting equally likely, fixed seed):
                      win_share   = share of weight vectors for which sum_g w_g d_g (point estimate) > 0
                      p_a_better  = P(sum_g w_g d_g > 0) over weight vectors x bootstrap draws
Ranking of several planners (pairwise only, as the safety pair exams are composed per pair):
  Copeland points on the verdicts (A better 1, B better 0, equal / trade-off 0.5), ties broken by the mean p_a_better.

The aggregation is frozen with the exam (this file's sha256 goes into the freeze manifest) before planners are scored.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

N_WEIGHTS, WEIGHT_SEED = 2000, 0
PDMS_WEIGHTS = {"efficiency": 5.0, "safety": 5.0, "comfort": 2.0}  # EP 5, TTC 5, C 2


def paired_items(items_a: List[dict], items_b: List[dict]):
    """Normalised exam items of two plans (robustness.normalized_items, same exam), masked per (metric, family) to the
    scenes where BOTH plans have a value. Within a goal, A and B are then scored on the same metrics of every scene;
    without it a plan whose own trajectory leaves a metric undefined (e.g. no clear road left after accelerating
    towards a lead) is scored on a different metric set."""
    kb = {(it["metric"], it["family"]): it for it in items_b}
    out_a, out_b = [], []
    for ia in items_a:
        ib = kb.get((ia["metric"], ia["family"]))
        if ib is None:
            continue
        both = np.isfinite(ia["values"]) & np.isfinite(ib["values"])
        if both.any():
            out_a.append({**ia, "values": np.where(both, ia["values"], np.nan)})
            out_b.append({**ib, "values": np.where(both, ib["values"], np.nan)})
    return out_a, out_b


def paired_goal_scores(ga: Dict[str, np.ndarray], gb: Dict[str, np.ndarray]):
    """Mask every goal to the scenes where BOTH plans have a score, so A and B are composed over the same goals."""
    both = {g: np.isfinite(np.asarray(ga[g], float)) & np.isfinite(np.asarray(gb[g], float)) for g in ga}
    return ({g: np.where(both[g], ga[g], np.nan) for g in ga}, {g: np.where(both[g], gb[g], np.nan) for g in gb})


def competence_scene_scores(goal_scores: Dict[str, np.ndarray], collision: np.ndarray, weights: Dict[str, float] = PDMS_WEIGHTS) -> np.ndarray:
    """(S,) PDMS-form competence per scene. goal_scores: {goal: (S,) 0-100, NaN = no evidence}; collision: (S,) 0/1."""
    goals = list(weights)
    X = np.stack([np.asarray(goal_scores[g], float) for g in goals], axis=1)  # (S, G)
    w = np.array([weights[g] for g in goals])
    ok = np.isfinite(X)
    wsum = (ok * w).sum(axis=1)
    base = np.where(wsum > 0, (np.nan_to_num(X) * w).sum(axis=1) / np.where(wsum > 0, wsum, 1.0), np.nan)
    col = np.asarray(collision, float) == 1
    return np.where(col, 0.0, base)


def competence_score(scene_scores: np.ndarray, weights: np.ndarray = None) -> float:
    """Mean over scenes with a score (bootstrap: integer scene weights)."""
    ok = np.isfinite(scene_scores)
    if weights is not None:
        ok &= weights > 0
    if not ok.any():
        return float("nan")
    return float(np.average(scene_scores[ok], weights=None if weights is None else weights[ok]))


def goal_verdicts(draws: Dict[str, np.ndarray], level: float = 0.95) -> Dict[str, dict]:
    """draws: {goal: (B,) bootstrap draws of d_g}. Returns {goal: {ci, verdict}}."""
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    out = {}
    for g, d in draws.items():
        ci = [float(np.nanpercentile(d, lo)), float(np.nanpercentile(d, hi))]
        out[g] = {"ci": ci, "verdict": "better" if ci[0] > 0 else "worse" if ci[1] < 0 else "tie"}
    return out


def dominance(per_goal: Dict[str, dict]) -> str:
    v = [x["verdict"] for x in per_goal.values()]
    if "worse" not in v and "better" in v:
        return "A better"
    if "better" not in v and "worse" in v:
        return "B better"
    if all(x == "tie" for x in v):
        return "equal"
    return "trade-off"


def weight_vectors(n_goals: int, n: int = N_WEIGHTS, seed: int = WEIGHT_SEED) -> np.ndarray:
    return np.random.default_rng(seed).dirichlet(np.ones(n_goals), size=n)


def weight_robust(point: Dict[str, float], draws: Dict[str, np.ndarray], goals: Sequence[str]) -> dict:
    W = weight_vectors(len(goals))
    p = np.array([point[g] for g in goals])
    D = np.stack([draws[g] for g in goals], axis=1)  # (B, G)
    ok = np.isfinite(D).all(axis=1)
    return {"win_share": float(np.mean(W @ p > 0)), "p_a_better": float(np.mean((D[ok] @ W.T) > 0))}


def compare(point: Dict[str, float], draws: Dict[str, np.ndarray], goals: Sequence[str]) -> dict:
    """Competence comparison of A vs B from per-goal point differences and joint bootstrap draws."""
    per_goal = goal_verdicts({g: draws[g] for g in goals})
    for g in goals:
        per_goal[g]["diff"] = float(point[g])
    return {"per_goal": per_goal, "verdict": dominance(per_goal), **weight_robust(point, draws, goals)}


OUTCOME = {"A better": 1.0, "B better": 0.0, "equal": 0.5, "trade-off": 0.5}


def rank(planners: List[str], results: Dict[tuple, dict]) -> List[dict]:
    """results: {(a, b): compare(...)}. Copeland on verdicts, tie-break by mean p(planner better)."""
    pts = {p: 0.0 for p in planners}
    pw = {p: [] for p in planners}
    for (a, b), r in results.items():
        o = OUTCOME[r["verdict"]]
        pts[a] += o
        pts[b] += 1 - o
        pw[a].append(r["p_a_better"])
        pw[b].append(1 - r["p_a_better"])
    order = sorted(planners, key=lambda p: (-pts[p], -float(np.mean(pw[p])) if pw[p] else 0.0))
    return [{"planner": p, "points": pts[p], "mean_p_better": float(np.mean(pw[p])) if pw[p] else float("nan")} for p in order]
