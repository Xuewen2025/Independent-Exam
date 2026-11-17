"""
case1_navsim/experiments/exp1_reactive_rollout.py

Experiment 1, objective branch S-O: does a plan lead to a collision when the other road users REACT to it?

PDMS collides the executed plan against the logged, non-reactive tracks. Here every vehicle and bicycle is reactive:
    - it follows its own logged path (lateral behaviour unchanged) and replays its logged motion exactly until ego
      first enters its forward corridor (ego seen with a reaction delay);
    - from then on its speed along that path is governed by IDM with ego as the leader, combined with a tracking
      term back to its logged progress (it never drives faster than that), braking bounded at B_MAX.
Pedestrians and static objects replay the log. Ego executes the plan's executed trajectory (sim_states: the same
LQR-tracked trajectory PDMS scores). Agent-agent interactions are not modelled.

Recorded per (scene, plan): first collision under replay (check against PDMS NC) and under the reactive model, its
type (ego front/side into the agent = ego at fault; agent into ego's rear, or ego standing still = not at fault)
and the relative speed at first contact (severity).

The parameters below are fixed before any outcome is seen and are deliberately NOT the IE recovery_margin parameters
(that metric's lead-brake counterfactual is a different question: would ego stop in time, not would others).

Feasibility mode (this script): 500 uniform evaluation scenes x 8 planners; reports event counts only. Relating the
outcome to any evaluator happens in a separate pre-registered analysis, on scenes other than these 500.

Usage:
    PYTHONPATH=. python case1_navsim/experiments/exp1_reactive_rollout.py [--n 500] [--workers 16]
Output: Q/exp1_external_validity/reactive_feasibility/{rollouts.csv, summary.json, summary.md}
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT  # noqa: E402

from independent_examiner.registry import split_tokens  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.scene_context import load_scene_context  # noqa: E402
from independent_examiner.stage4_evidence.metrics.common import HEADING, VX, box_corners, ego_footprint_corners  # noqa: E402

R = RESULTS_ROOT
MAIN = R / "goal_exam_full"
OUT = R / "exp1_external_validity" / "reactive_feasibility"
PLANNERS = ("constant_velocity", "ego_status_mlp", "transfuser", "ltf", "diffusiondrive", "diffusiondrive_v2",
            "recogdrive_il", "recogdrive_rl")
REACTIVE_TYPES = ("VEHICLE", "BICYCLE")
DT = 0.1
# reactive model (fixed before any outcome was looked at)
REACTION_S = 0.5            # agents see ego's state this long ago
CORRIDOR_M = 40.0           # forward corridor length along the agent's heading
CORRIDOR_MARGIN_M = 0.3     # added to each side of the agent's half width
IDM = dict(a_max=1.5, b=2.0, s0=2.0, T=1.0, delta=4)
B_MAX = 6.0                 # hardest braking a reacting agent can apply [m/s^2]
K_P, K_V = 0.5, 1.0         # tracking back to the logged progress


# ----------------------------------------------------------------------------------- agents
def agent_tracks(corners):
    """corners (T, 4, 2) -> centers (T, 2), headings (T,), half length, half width; NaN where absent."""
    c = corners.astype(float)
    ctr = c.mean(1)
    e01 = np.linalg.norm(c[:, 1] - c[:, 0], axis=-1)
    e12 = np.linalg.norm(c[:, 2] - c[:, 1], axis=-1)
    long_is_01 = np.nanmedian(e01) >= np.nanmedian(e12)
    axis = (c[:, 1] - c[:, 0]) if long_is_01 else (c[:, 2] - c[:, 1])
    h = np.arctan2(axis[:, 1], axis[:, 0])
    # orient along motion where the agent moves; else keep the first orientation consistent over time
    mv = np.r_[ctr[1:] - ctr[:-1], [[np.nan, np.nan]]]
    md = np.arctan2(mv[:, 1], mv[:, 0])
    moving = np.linalg.norm(mv, axis=-1) > 0.05
    flip = moving & (np.cos(h - md) < 0)
    if moving.any():
        ref_flip = np.nanmedian(flip[moving].astype(float)) > 0.5
        h = np.where(np.isfinite(h), h + (np.pi if ref_flip else 0.0), h)
    half_l = 0.5 * float(np.nanmedian(np.maximum(e01, e12)))
    half_w = 0.5 * float(np.nanmedian(np.minimum(e01, e12)))
    return ctr, h, half_l, half_w


def path_interp(ctr, h, s_log, s):
    """Position and heading at arc length s along the logged path (extrapolated past its end)."""
    if s <= s_log[-1]:
        x = np.interp(s, s_log, ctr[:, 0])
        y = np.interp(s, s_log, ctr[:, 1])
        hh = np.interp(s, s_log, np.unwrap(h))
        return x, y, hh
    d = s - s_log[-1]
    return ctr[-1, 0] + d * np.cos(h[-1]), ctr[-1, 1] + d * np.sin(h[-1]), h[-1]


def idm_accel(v, v0, gap, dv):
    p = IDM
    s_star = p["s0"] + max(0.0, v * p["T"] + v * dv / (2 * np.sqrt(p["a_max"] * p["b"])))
    return p["a_max"] * (1 - (v / max(v0, 0.5)) ** p["delta"] - (s_star / max(gap, 0.1)) ** 2)


# ----------------------------------------------------------------------------------- one rollout
def rollout(ctx, ego_states):
    """ego_states (T_e, 11) global; returns dict with replay and reactive collision outcomes."""
    Te = len(ego_states)
    ego_poly = shapely.polygons(ego_footprint_corners(ego_states[:, :3], ctx["ego_dims"]))
    ego_v = np.c_[ego_states[:, VX] * np.cos(ego_states[:, HEADING]), ego_states[:, VX] * np.sin(ego_states[:, HEADING])]
    lag = int(round(REACTION_S / DT))
    corners = ctx["agent_corners"][:, :Te]
    types = np.asarray(ctx["agent_types"]).astype(str)
    out = {"replay": None, "reactive": None, "n_reacting": 0}
    events = {"replay": [], "reactive": []}
    for a in range(len(types)):
        c = corners[a]
        present = ~np.isnan(c).any(axis=(1, 2))
        if not present.any():
            continue
        polys_log = np.full(Te, None, dtype=object)
        polys_log[present] = shapely.polygons(c[present])
        # replay
        hit = np.where(present & np.asarray(shapely.intersects(ego_poly, polys_log), dtype=bool))[0]
        if len(hit):
            events["replay"].append((int(hit[0]), a, None))
        if types[a] not in REACTIVE_TYPES or not present.all():
            if len(hit):
                events["reactive"].append((int(hit[0]), a, None))
            continue
        ctr, h, hl, hw = agent_tracks(c)
        seg = np.linalg.norm(np.diff(ctr, axis=0), axis=-1)
        s_log = np.r_[0.0, np.cumsum(seg)]
        v_log = np.r_[seg / DT, seg[-1:] / DT]
        v0 = max(float(v_log.max()), 1.0)
        def corridor(x, y, hh):
            return shapely.polygons(box_corners(x + (hl + CORRIDOR_M / 2) * np.cos(hh), y + (hl + CORRIDOR_M / 2) * np.sin(hh),
                                                hh, CORRIDOR_M / 2, hw + CORRIDOR_MARGIN_M))

        s, v, reacting = 0.0, float(v_log[0]), False
        pos = np.zeros((Te, 3))
        for t in range(Te):
            if reacting:  # (s, v) is the state at t-1: integrate one step
                te = max(0, t - 1 - lag)  # what the agent sees at t-1
                x, y, hh = path_interp(ctr, h, s_log, s)
                a_cmd = K_P * (s_log[t - 1] - s) + K_V * (v_log[t - 1] - v)
                if shapely.intersects(corridor(x, y, hh), ego_poly[te]):
                    front = shapely.points(x + hl * np.cos(hh), y + hl * np.sin(hh))
                    gap = float(shapely.distance(front, ego_poly[te]))
                    ego_along = ego_v[te] @ np.array([np.cos(hh), np.sin(hh)])
                    a_cmd = min(a_cmd, idm_accel(v, v0, gap, v - ego_along))
                a_cmd = max(a_cmd, -B_MAX)
                v_new = max(0.0, v + a_cmd * DT)
                s = min(s + 0.5 * (v + v_new) * DT, s_log[t])  # never ahead of its logged progress
                v = v_new
            else:
                s, v = s_log[t], v_log[t]
            pos[t] = path_interp(ctr, h, s_log, s)
            # from the next step on, react once ego (seen with the delay) is inside the forward corridor
            if not reacting and shapely.intersects(corridor(*pos[t]), ego_poly[max(0, t - lag)]):
                reacting = True
        out["n_reacting"] += int(reacting)
        polys = shapely.polygons(box_corners(pos[:, 0], pos[:, 1], pos[:, 2], hl, hw))
        hit = np.where(np.asarray(shapely.intersects(ego_poly, polys), dtype=bool))[0]
        if len(hit):
            t = int(hit[0])
            av = (pos[min(t + 1, Te - 1), :2] - pos[max(t - 1, 0), :2]) / (DT * (min(t + 1, Te - 1) - max(t - 1, 0)) or 1)
            events["reactive"].append((t, a, (polys[t], av)))
    for kind in ("replay", "reactive"):
        if not events[kind]:
            continue
        t, a, extra = min(events[kind], key=lambda e: e[0])
        if extra is None:
            poly = polys_at(corners[a], t)
            av = agent_vel_log(corners[a], t)
        else:
            poly, av = extra
        out[kind] = classify(ego_states[t], ego_poly[t], ego_v[t], poly, av, types[a], t)
    return out


def polys_at(c, t):
    return shapely.polygons(c[t])


def agent_vel_log(c, t):
    ctr = np.nanmean(c, axis=1)
    t0, t1 = max(t - 1, 0), min(t + 1, len(c) - 1)
    if np.isnan(ctr[[t0, t1]]).any():
        return np.zeros(2)
    return (ctr[t1] - ctr[t0]) / (DT * max(t1 - t0, 1))


def classify(ego_state, ego_poly, ego_v, agent_poly, agent_v, agent_type, t):
    inter = shapely.intersection(ego_poly, agent_poly)
    cp = np.array(shapely.get_coordinates(shapely.centroid(inter if not inter.is_empty else agent_poly))[0])
    hh = ego_state[HEADING]
    local_x = (cp - ego_state[:2]) @ np.array([np.cos(hh), np.sin(hh)])
    stopped = ego_state[VX] < 0.2
    if stopped:
        kind = "ego_stopped"
    elif local_x < 0:
        kind = "rear_ended"  # contact behind ego's rear axle: the other road user ran into ego
    else:
        kind = "ego_at_fault"
    return {"t": round(t * DT, 1), "type": kind, "agent_type": agent_type,
            "rel_speed_mps": float(np.linalg.norm(ego_v - agent_v))}


# ----------------------------------------------------------------------------------- driver
def _job(args):
    token, ego = args
    ctx = load_scene_context(MAIN / "inputs" / "scene_context" / f"{token}.npz")
    return {p: rollout(ctx, ego[p]) for p in ego}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    trajs = {p: np.load(MAIN / "inputs" / "trajectories" / f"{p}.npz") for p in PLANNERS}
    tokens = [str(t) for t in trajs[PLANNERS[0]]["tokens"]]
    ev = set(split_tokens("navtest_full_logsplit_v2", "evaluation", tokens))
    exp1 = {s["token"] for s in json.load(open(R / "exp1_external_validity" / "key.json"))["scenes"].values()}
    cand = [i for i, t in enumerate(tokens) if t in ev and t not in exp1]
    pick = np.sort(np.random.default_rng(0).choice(cand, args.n, replace=False))
    sims = {p: trajs[p]["sim_states"] for p in PLANNERS}
    jobs = [(tokens[i], {p: sims[p][i] for p in PLANNERS}) for i in pick]
    rows = []
    gen = {p: pd.read_csv(R / "general_eval_full" / p / "per_scene.csv").set_index("scene_token") for p in PLANNERS}
    with ProcessPoolExecutor(args.workers) as ex:
        for (token, _), res in zip(jobs, ex.map(_job, jobs, chunksize=4)):
            for p, o in res.items():
                row = {"scene_token": token, "planner": p, "pdms_nc": float(gen[p].loc[token, "no_collision"]),
                       "n_reacting": o["n_reacting"]}
                for kind in ("replay", "reactive"):
                    e = o[kind]
                    row[f"{kind}_collision"] = e is not None
                    row[f"{kind}_type"] = e["type"] if e else ""
                    row[f"{kind}_t"] = e["t"] if e else np.nan
                    row[f"{kind}_rel_speed"] = e["rel_speed_mps"] if e else np.nan
                    row[f"{kind}_agent"] = e["agent_type"] if e else ""
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rollouts.csv", index=False)
    atf = lambda k: df[f"{k}_type"] == "ego_at_fault"  # noqa: E731
    clean = df["pdms_nc"] == 1.0
    summ = {
        "n_scenes": int(args.n), "n_rollouts": len(df), "params": {"reaction_s": REACTION_S, "corridor_m": CORRIDOR_M,
                                                                  "idm": IDM, "b_max": B_MAX, "k_p": K_P, "k_v": K_V},
        "pdms_nc_lt1": int((~clean).sum()),
        "replay_at_fault": int(atf("replay").sum()),
        "replay_at_fault_vs_pdms_nc_lt1_agreement": float(((atf("replay")) == (~clean)).mean()),
        "reactive_any": int(df["reactive_collision"].sum()),
        "reactive_at_fault": int(atf("reactive").sum()),
        "reactive_types": df.loc[df["reactive_collision"], "reactive_type"].value_counts().to_dict(),
        "agents_reacting_per_rollout": float(df["n_reacting"].mean()),
        "on_pdms_clean": {
            "n": int(clean.sum()),
            "reactive_any": int(df.loc[clean, "reactive_collision"].sum()),
            "reactive_at_fault": int(atf("reactive")[clean].sum()),
            "reactive_rear_ended": int((df.loc[clean, "reactive_type"] == "rear_ended").sum()),
        },
        "per_planner_reactive_at_fault": df[atf("reactive")].groupby("planner").size().to_dict(),
        "per_planner_reactive_any_on_clean": df[clean & df["reactive_collision"]].groupby("planner").size().to_dict(),
        "decision_rule": "proceed to the full S-O branch only if events on PDMS-clean rollouts >= 30",
    }
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
