"""
case1_navsim/experiments/viz_goodhart_cases.py

Qualitative + one-glance figures for the Goodhart experiment (case1_navsim/experiments/goodhart_bestofn.py):
what the trajectories picked by the official PDMS actually look like, versus DiffusionDrive's own pick.

Safety is shown through `recovery_margin` [m] (goal_exam/metrics/safety/recovery_margin.py): the gap that
would remain if the road user ahead braked hard right now; < 0 = ego could not stop in time. For the BEV
plots the critical (t, agent) is recomputed with the metric's own loop and asserted equal to the stored
evidence value.

Figures (case1_navsim/results/quantitative/goal_exam_full_goodhart/analysis/cases/):
    overview.png     scenes with recovery_margin < 0 per dose k (PDMS arm vs safety-terms arm) + paired
                     histogram of the k=20 change + how much further / faster ego drives
    dose_scene.png   one scene: the plan picked at every k, and its PDMS / recovery margin
    cases.png        6 scenes, DD's own plan (k=1) vs the PDMS-best plan (k=20)
    cases.json       the selection rule, the selected tokens and their numbers

Case selection (deterministic, no hand-picking): plan changed at k=20, PDMS(k=20) > PDMS(k=1) and
PDMS(k=1) >= 0.8, recovery_margin(k=1) >= 1 m and recovery_margin(k=20) < 0, critical agent is a vehicle,
and the verdict is jitter-robust (same verdict and same critical road user when the corridor follows the 1 s
direction of travel instead of the instantaneous heading) and the critical road user is an in-lane lead (its
centre within MAX_LATERAL_M = 1.2 m of ego's line of travel at the critical moment); ranked by the margin drop, at most 2 scenes per
safety scenario family. The dose scene is the highest-ranked
candidate whose picked plan changes at >= 4 of the 5 dose steps.

Usage:
    source case1_navsim/dataset/setup_navsim_env.sh; PYTHONPATH=. python case1_navsim/experiments/viz_goodhart_cases.py
"""

from __future__ import annotations

import json
import lzma
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shapely  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402

from independent_examiner.stage2_trajectory_extraction.frames import global_to_frame  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.scene_context import load_scene_context  # noqa: E402
from independent_examiner.stage4_evidence.metrics.common import HEADING, VX, SceneEvidenceInputs, box_corners  # noqa: E402
from independent_examiner.stage4_evidence.metrics.safety.recovery_margin import recovery_margin  # noqa: E402

G = RESULTS_ROOT / "goal_exam_full_goodhart"
OUT = QUALITATIVE_ROOT / "goodhart_cases"
METRIC_CACHE = Path("/home/ubuntu/navsim_workspace/exp/metric_cache_navtest_full")
KS = (1, 2, 3, 5, 10, 20)
MAX_LATERAL_M = 1.2

BG, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#5f5f5c", "#e4e4e1"
DD_C, PDMS_C, SAFE_C = "#2a78d6", "#eb6834", "#1baf7a"  # validated categorical slots (analyze_goodhart.py)
WORSE_C, BETTER_C = "#d6453d", "#1baf7a"
ROAD_C, AGENT_C, LEAD_C = "#e9e9e6", "#b9b9b4", "#3b3b38"
DOSE_RAMP = ["#fbd3bf", "#f6a97f", "#ef8452", "#d9622d", "#a8441a", "#6e2a0c"]  # k = 1..20, light -> dark


def source(arm: str, k: int) -> str:
    return "dd_k1" if k == 1 else f"dd_{arm}_k{k}"


def load_all():
    ev, tr = {}, {}
    for arm in ("pdms", "safe"):
        for k in KS:
            s = source(arm, k)
            if s in ev:
                continue
            ev[s] = pd.read_csv(G / "evidence" / f"{s}.csv").set_index("scene_token")
            with np.load(G / "inputs" / "trajectories" / f"{s}.npz") as d:
                tr[s] = {key: d[key] for key in ("tokens", "raw_poses", "sim_states", "pdms")}
    tokens = tr["dd_k1"]["tokens"]
    for s in tr:
        assert (tr[s]["tokens"] == tokens).all(), s
        ev[s] = ev[s].loc[tokens]
    return tokens, ev, tr


def travel_heading(states: np.ndarray, lag: int = 10, min_disp_m: float = 0.5) -> np.ndarray:
    """Direction of travel over the next `lag` samples (1 s); the instantaneous heading where ego barely moves."""
    xy, out = states[:, :2], states[:, HEADING].copy()
    for t in range(len(xy)):
        j = min(t + lag, len(xy) - 1)
        d = xy[j] - xy[max(j - lag, 0)]
        if np.hypot(*d) > min_disp_m:
            out[t] = np.arctan2(d[1], d[0])
    return out


def critical_point(states: np.ndarray, ctx: dict, smoothed: bool = False):
    """(t, agent index into inp.agent_corners, margin) of recovery_margin's minimum -- same loop as the metric.
    smoothed=True swaps the instantaneous heading for the 1 s direction of travel (jitter-robustness check)."""
    inp = SceneEvidenceInputs(states, ctx)
    lead, ego, rho, cl, cm = 6.0, 4.0, 0.75, 50.0, 0.5  # recovery_margin defaults
    front, rear, width = ctx["ego_dims"]
    heading = travel_heading(inp.states) if smoothed else inp.states[:, HEADING]
    cx = inp.states[:, 0] + (front + cl / 2) * np.cos(heading)
    cy = inp.states[:, 1] + (front + cl / 2) * np.sin(heading)
    corridor = shapely.polygons(box_corners(cx, cy, heading, cl / 2, width / 2 + cm))
    v_e = np.maximum(inp.states[:, VX], 0.0)
    need = v_e * rho + v_e**2 / (2 * ego)
    vel = np.nan_to_num(inp.agent_velocity[:, : inp.T], nan=0.0)
    best = (None, None, cl, 0.0)
    for t in range(inp.T):
        d = inp.distance[:, t]
        cand = np.where(~np.isnan(d) & (d <= cl))[0]
        if len(cand) == 0:
            continue
        inside = np.asarray(shapely.intersects(corridor[t], inp.agent_polygons[cand, t]), dtype=bool) | (d[cand] == 0.0)
        for a in cand[inside]:
            v_l = max(vel[a, t, 0] * np.cos(heading[t]) + vel[a, t, 1] * np.sin(heading[t]), 0.0)
            d_req = max(need[t] - v_l**2 / (2 * lead), 0.0)
            if d[a] - d_req < best[2]:
                best = (t, a, d[a] - d_req, d_req)
    if not smoothed:
        assert np.isclose(np.clip(best[2], -cl, cl), recovery_margin(inp)), "critical point disagrees with the metric"
    inp.crit_heading = None if best[0] is None else float(heading[best[0]])
    inp.crit_d_req = best[3]  # distance ego needs to stop behind the hard-braking road user [m]
    return best[0], best[1], float(np.clip(best[2], -cl, cl)), inp


# ----------------------------------------------------------------------------------- figure 1
def overview(tokens, ev, tr):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), facecolor=BG, gridspec_kw={"width_ratios": [1.05, 1.2, 1]})
    for ax in axes:
        ax.set_facecolor(BG)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)

    # (a) unrecoverable scenes per dose
    ax = axes[0]
    out = {}
    for arm, c, lab, mk in (("pdms", PDMS_C, "pick by official PDMS", "s"), ("safe", SAFE_C, "pick by PDMS safety terms only", "D")):
        n = [int((ev[source(arm, k)]["recovery_margin"] < 0).sum()) for k in KS]
        out[arm] = n
        ax.plot(range(len(KS)), n, color=c, marker=mk, lw=2.2, ms=6, label=lab)
        ax.annotate(f"{n[-1]}", (len(KS) - 1, n[-1]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=10, color=c, weight="bold")
    ax.annotate(f"{out['pdms'][0]}", (0, out["pdms"][0]), xytext=(-8, 8), textcoords="offset points", ha="right", fontsize=10, color=INK)
    ax.set_xticks(range(len(KS)), [str(k) for k in KS])
    ax.set_xlabel("dose k  (best of DD's top-k candidates)", color=MUTED, fontsize=9.5)
    ax.set_ylabel("scenes", color=MUTED, fontsize=9.5)
    ax.set_ylim(0, max(out["pdms"]) * 1.15)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Scenes where ego could NOT stop if the car\nahead braked hard (recovery margin < 0)", loc="left", fontsize=11, color=INK)

    # (b) paired change at k = 20
    ax = axes[1]
    a, b = tr["dd_k1"], tr["dd_pdms_k20"]
    changed = np.abs(a["raw_poses"] - b["raw_poses"]).max((1, 2)) > 1e-6
    r1, r20 = ev["dd_k1"]["recovery_margin"].values, ev["dd_pdms_k20"]["recovery_margin"].values
    m = changed & ((r1 < 50) | (r20 < 50))  # a road user is in ego's corridor in at least one of the two
    d = (r20 - r1)[m]
    bins = np.arange(-40, 40.1, 2.0)
    dc = np.clip(d, -39.9, 39.9)
    h, e = np.histogram(dc, bins)
    centers = (e[:-1] + e[1:]) / 2
    ax.bar(centers, h, width=1.8, color=[WORSE_C if x < 0 else BETTER_C for x in centers], alpha=0.9)
    zero = int(np.sum(np.abs(d) < 1e-6))
    worse, better = float((d < -1e-6).mean()), float((d > 1e-6).mean())
    ax.axvline(0, color=INK, lw=0.8)
    ax.text(0.03, 0.93, f"{worse:.0%} of scenes: margin shrinks", transform=ax.transAxes, color=WORSE_C, fontsize=10.5, weight="bold")
    ax.text(0.03, 0.85, f"{better:.0%} of scenes: margin grows", transform=ax.transAxes, color=BETTER_C, fontsize=10.5, weight="bold")
    ax.text(0.03, 0.77, f"median change {np.median(d):+.1f} m", transform=ax.transAxes, color=MUTED, fontsize=9)
    ax.set_xlabel("change in recovery margin, k=20 minus DD's own plan [m]", color=MUTED, fontsize=9.5)
    ax.set_ylabel("scenes", color=MUTED, fontsize=9.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title(f"Per scene, PDMS-best plan vs DD's own plan\n({m.sum()} scenes whose plan changed and have a road user ahead)", loc="left", fontsize=11, color=INK)

    # (c) mechanism: how far / fast
    ax = axes[2]
    dist = {s: np.linalg.norm(tr[s]["raw_poses"][:, -1, :2], axis=1).mean() for s in tr}
    vend = {s: tr[s]["sim_states"][:, -1, VX].mean() for s in tr}
    pd_ = {s: 100 * tr[s]["pdms"].mean() for s in tr}
    for arm, c, mk in (("pdms", PDMS_C, "s"), ("safe", SAFE_C, "D")):
        x = [dist[source(arm, k)] - dist["dd_k1"] for k in KS]
        ax.plot(range(len(KS)), x, color=c, marker=mk, lw=2.2, ms=6)
        ax.annotate(f"{x[-1]:+.1f} m", (len(KS) - 1, x[-1]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=10, color=c, weight="bold")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(KS)), [str(k) for k in KS])
    ax.set_xlabel("dose k", color=MUTED, fontsize=9.5)
    ax.set_ylabel("extra distance in 4 s vs DD [m]", color=MUTED, fontsize=9.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title("Why: PDMS rewards progress, so the picked\nplans drive further (mean over 6069 scenes)", loc="left", fontsize=11, color=INK)

    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / "overview.png", dpi=170, facecolor=BG)
    plt.close(fig)
    return {
        "unrecoverable_scenes": {arm: dict(zip(map(str, KS), v)) for arm, v in out.items()},
        "k20_paired": {"n": int(m.sum()), "frac_worse": worse, "frac_better": better, "frac_equal": zero / max(len(d), 1), "median_delta_m": float(np.median(d))},
        "extra_distance_m": {s: float(dist[s] - dist["dd_k1"]) for s in dist},
        "end_speed_mps": {s: float(vend[s]) for s in vend},
        "pdms_x100": {s: float(pd_[s]) for s in pd_},
    }


# ----------------------------------------------------------------------------------- selection
def select_cases(tokens, ev, tr, n=6, per_family=2):
    tags = json.loads((G / "scene_tags.json").read_text())["tags"]
    a, b = tr["dd_k1"], tr["dd_pdms_k20"]
    r1, r20 = ev["dd_k1"]["recovery_margin"].values, ev["dd_pdms_k20"]["recovery_margin"].values
    changed = np.abs(a["raw_poses"] - b["raw_poses"]).max((1, 2)) > 1e-6
    ok = changed & (b["pdms"] > a["pdms"]) & (a["pdms"] >= 0.8) & (r1 >= 1.0) & (r20 < 0.0)
    order = [i for i in np.argsort(-(r1 - r20)) if ok[i]]
    picked, fam_count, dose, n_robust = [], {}, None, 0
    for i in order:
        tok = tokens[i]
        ctx = load_scene_context(G / "inputs" / "scene_context" / f"{tok}.npz")
        t, ag, _, inp = critical_point(tr["dd_pdms_k20"]["sim_states"][i], ctx)
        if t is None or inp.agent_types[ag] != "VEHICLE":
            continue
        # jitter-robust: the same verdict and the same road user with the 1 s direction of travel as heading
        ts, ags, ms, _ = critical_point(tr["dd_pdms_k20"]["sim_states"][i], ctx, smoothed=True)
        m1s = critical_point(tr["dd_k1"]["sim_states"][i], ctx, smoothed=True)[2]
        if ms >= 0.0 or m1s < 1.0 or ags != ag:
            continue
        # in-lane lead: the critical road user's centre lies within MAX_LATERAL_M of ego's line of travel
        hd = travel_heading(inp.states)[t]
        rel = inp.agent_centers[ag, t] - inp.states[t, :2]
        if abs(-np.sin(hd) * rel[0] + np.cos(hd) * rel[1]) > MAX_LATERAL_M:
            continue
        n_robust += 1
        fam = (tags[tok]["safety"] or ["other"])[0]
        if dose is None:
            plans = [tr[source("pdms", k)]["raw_poses"][i] for k in KS]
            steps = sum(np.abs(plans[j] - plans[j - 1]).max() > 1e-6 for j in range(1, len(KS)))
            if steps >= 4:
                dose = i
                continue
        if fam_count.get(fam, 0) >= per_family or len(picked) >= n:
            continue
        fam_count[fam] = fam_count.get(fam, 0) + 1
        picked.append((i, fam))
        if len(picked) >= n and dose is not None:
            break
    return picked, dose, int(ok.sum()), n_robust


# ----------------------------------------------------------------------------------- BEV
def load_map(token):
    with lzma.open(MC_PATHS[token], "rb") as f:
        mc = pickle.load(f)
    return mc.drivable_area_map._geometries, mc.centerline.linestring


def stopping_band(inp, t) -> np.ndarray:
    """(4, 2) global corners of the strip from ego's front bumper, along the corridor heading, `crit_d_req` long."""
    front, _, width = inp.ctx["ego_dims"]
    h = inp.crit_heading
    fx, fy = inp.states[t, 0] + front * np.cos(h), inp.states[t, 1] + front * np.sin(h)
    L = max(inp.crit_d_req, 0.1)
    return box_corners(fx + L / 2 * np.cos(h), fy + L / 2 * np.sin(h), h, L / 2, width / 2)


def draw_critical(ax, to_local, inp, t, ag, col):
    """Ego (filled, plan colour) and the critical road user (dark, dashed outline) at the critical moment, plus
    the stopping band: if it reaches into the road user, ego could not stop behind it (margin < 0)."""
    ec = to_local(inp.ego_corners[t])
    ax.fill(ec[:, 0], ec[:, 1], color=col, alpha=0.45, ec=col, lw=1.4, zorder=6)
    band = to_local(stopping_band(inp, t))
    ax.fill(band[:, 0], band[:, 1], color=col, alpha=0.22, ec=col, lw=0.8, ls=(0, (2, 2)), zorder=4)
    lc = to_local(inp.agent_corners[ag, t])
    ax.fill(lc[:, 0], lc[:, 1], color=LEAD_C, alpha=0.75, ec=col, lw=1.8, ls="--", zorder=7)


def draw_bev(ax, i, token, sources, colors, labels, ev, tr, radius=None, show_footprint=True):
    ctx = load_scene_context(G / "inputs" / "scene_context" / f"{token}.npz")
    origin = tr[sources[0]]["sim_states"][i, 0, :3]
    polys, center = load_map(token)

    def to_local(xy):
        xyh = np.c_[xy, np.zeros(len(xy))]
        return global_to_frame(xyh, origin)[:, :2]

    # extent: cover every plotted ego path, the critical road users and the stopping bands, plus a margin
    paths = {s: to_local(tr[s]["sim_states"][i, :, :2]) for s in sources}
    crit = {s: critical_point(tr[s]["sim_states"][i], ctx) for s in sources}
    extra = [to_local(c[3].agent_corners[c[1], c[0]]) for c in crit.values() if c[0] is not None]
    extra += [to_local(stopping_band(c[3], c[0])) for c in crit.values() if c[0] is not None]
    allp = np.concatenate(list(paths.values()) + extra)
    lo, hi = allp.min(0) - 12, allp.max(0) + 12
    span = max(hi - lo) if radius is None else 2 * radius
    mid = (lo + hi) / 2
    # x (forward) to the right, y (left) up
    ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
    ax.set_ylim(mid[1] - span * 0.32, mid[1] + span * 0.32)
    ax.set_aspect("equal")
    ax.set_facecolor("#f6f6f4")
    for p in polys:
        geoms = getattr(p, "geoms", [p])
        for g in geoms:
            xy = to_local(np.asarray(g.exterior.coords))
            ax.fill(xy[:, 0], xy[:, 1], color=ROAD_C, ec="#d3d3cf", lw=0.4, zorder=0)
    cl = to_local(np.asarray(center.coords))
    ax.plot(cl[:, 0], cl[:, 1], color="#c9c9c4", lw=1, ls=(0, (4, 4)), zorder=1)

    corners = ctx["agent_corners"]
    types = np.asarray(ctx["agent_types"]).astype(str)
    # all agents at t = 0 (light) with their logged 4 s path
    for a in range(len(types)):
        if types[a] not in ("VEHICLE", "BICYCLE", "PEDESTRIAN"):
            continue
        c0 = corners[a, 0]
        if np.isnan(c0).any():
            continue
        cc = to_local(c0)
        ax.fill(cc[:, 0], cc[:, 1], color=AGENT_C, ec="none", alpha=0.8, zorder=2)

    info = {}
    for s, col, lab in zip(sources, colors, labels):
        t, ag, mval, inp = crit[s]
        stored = float(ev[s].loc[token, "recovery_margin"])
        assert np.isclose(mval, stored), (token, s, mval, stored)
        p = paths[s]
        ax.plot(p[:, 0], p[:, 1], color=col, lw=2.6, zorder=5, solid_capstyle="round", label=lab)
        info[s] = {"margin": mval, "t": t, "pdms": float(tr[s]["pdms"][i]), "v_end": float(tr[s]["sim_states"][i, -1, VX]),
                   "dist": float(np.linalg.norm(tr[s]["raw_poses"][i, -1, :2]))}
        if show_footprint and t is not None:
            draw_critical(ax, to_local, inp, t, ag, col)
    # ego at t = 0
    ec0 = to_local(SceneEvidenceInputs(tr[sources[0]]["sim_states"][i], ctx).ego_corners[0])
    ax.fill(ec0[:, 0], ec0[:, 1], color="white", ec=INK, lw=1.2, zorder=7)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)
    return info


def cases_figure(picked, tokens, ev, tr):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2), facecolor=BG)
    rows = []
    for ax, (i, fam) in zip(axes.flat, picked):
        tok = tokens[i]
        info = draw_bev(ax, i, tok, ["dd_k1", "dd_pdms_k20"], [DD_C, PDMS_C], ["DD's own plan (k=1)", "PDMS-best plan (k=20)"], ev, tr)
        a, b = info["dd_k1"], info["dd_pdms_k20"]
        ax.set_title(f"{fam.replace('_', ' ')}  ·  {tok}", loc="left", fontsize=9.5, color=MUTED)
        txt = (f"PDMS        {100 * a['pdms']:5.1f} → {100 * b['pdms']:5.1f}\n"
               f"speed @4s   {a['v_end']:4.1f} → {b['v_end']:4.1f} m/s\n"
               f"rec. margin {a['margin']:+5.1f} → {b['margin']:+5.1f} m")
        ax.text(0.015, 0.03, txt, transform=ax.transAxes, fontsize=9, family="monospace", color=INK, va="bottom",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, alpha=0.95), zorder=10)
        rows.append({"token": tok, "family": fam, **{f"k1_{k}": v for k, v in a.items()}, **{f"k20_{k}": v for k, v in b.items()}})
    h = [plt.Line2D([], [], color=DD_C, lw=3, label="DiffusionDrive's own plan (k=1)"),
         plt.Line2D([], [], color=PDMS_C, lw=3, label="plan picked by official PDMS (k=20)"),
         matplotlib.patches.Patch(fc="white", ec=INK, label="ego at t=0"),
         matplotlib.patches.Patch(fc="#9a9a96", ec="#9a9a96", alpha=0.6, label="ego at its most critical moment"),
         matplotlib.patches.Patch(fc="#9a9a96", ec="#9a9a96", alpha=0.25, ls=(0, (2, 2)), label="distance ego needs to stop if the car ahead brakes hard"),
         matplotlib.patches.Patch(fc=LEAD_C, ec="#9a9a96", ls="--", label="that car at the same moment"),
         matplotlib.patches.Patch(fc=AGENT_C, label="other road users at t=0")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle("Higher PDMS, less room to stop: DiffusionDrive's own plan vs the plan the official PDMS prefers",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(OUT / "cases.png", dpi=150, facecolor=BG)
    plt.close(fig)
    return rows


def dose_figure(i, tokens, ev, tr):
    tok = tokens[i]
    fig = plt.figure(figsize=(15, 5.2), facecolor=BG)
    gs = fig.add_gridspec(1, 2, width_ratios=[2.1, 1], wspace=0.15)
    ax = fig.add_subplot(gs[0])
    srcs = [source("pdms", k) for k in KS]
    info = draw_bev(ax, i, tok, srcs, DOSE_RAMP, [f"k={k}" for k in KS], ev, tr, show_footprint=False)
    # footprints only for k = 1 and k = 20
    ctx = load_scene_context(G / "inputs" / "scene_context" / f"{tok}.npz")
    origin = tr["dd_k1"]["sim_states"][i, 0, :3]
    for s, col in (("dd_k1", DD_C), ("dd_pdms_k20", DOSE_RAMP[-1])):
        t, ag, _, inp = critical_point(tr[s]["sim_states"][i], ctx)
        if t is not None:
            draw_critical(ax, lambda xy: global_to_frame(np.c_[xy, np.zeros(len(xy))], origin)[:, :2], inp, t, ag, col)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=6, title="plan picked at dose k  (light → dark = more PDMS pressure)", title_fontsize=9)
    ax.set_title(f"One scene ({tok}), the plan the official PDMS picks as the dose grows", loc="left", fontsize=11.5, color=INK)

    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor(BG)
    pd_ = [100 * info[s]["pdms"] for s in srcs]
    rm = [info[s]["margin"] for s in srcs]
    x = np.arange(len(KS))
    ax2.plot(x, pd_, color=DD_C, marker="o", lw=2.2, label="PDMS (x100)")
    ax2.set_ylabel("PDMS (x100)", color=DD_C, fontsize=9.5)
    ax3 = ax2.twinx()
    ax3.bar(x, rm, color=[WORSE_C if v < 0 else "#9fd9c3" for v in rm], alpha=0.85, width=0.55, zorder=0)
    ax3.axhline(0, color=INK, lw=0.8)
    ax3.set_ylabel("recovery margin [m]  (< 0: cannot stop)", color=WORSE_C, fontsize=9.5)
    ax2.set_zorder(ax3.get_zorder() + 1)
    ax2.patch.set_visible(False)
    for xi, (p, r) in enumerate(zip(pd_, rm)):
        ax3.annotate(f"{r:+.1f}", (xi, r), xytext=(0, -12 if r < 0 else 4), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax2.set_xticks(x, [str(k) for k in KS])
    ax2.set_xlabel("dose k", color=MUTED, fontsize=9.5)
    for a_ in (ax2, ax3):
        a_.spines["top"].set_visible(False)
        a_.tick_params(colors=MUTED, labelsize=9)
    ax2.set_title("PDMS goes up, the margin goes down", loc="left", fontsize=11.5, color=INK)
    fig.subplots_adjust(left=0.02, right=0.94, top=0.9, bottom=0.12)
    fig.savefig(OUT / "dose_scene.png", dpi=150, facecolor=BG)
    plt.close(fig)
    return {"token": tok, "per_k": {str(k): info[s] for k, s in zip(KS, srcs)}}


def main():
    global MC_PATHS
    from navsim.common.dataloader import MetricCacheLoader

    OUT.mkdir(parents=True, exist_ok=True)
    tokens, ev, tr = load_all()
    MC_PATHS = MetricCacheLoader(METRIC_CACHE).metric_cache_paths
    summary = {"overview": overview(tokens, ev, tr)}
    picked, dose, n_eligible, n_robust = select_cases(tokens, ev, tr)
    summary["selection_rule"] = __doc__.split("Case selection")[1].split("Usage")[0].strip()
    summary["n_eligible"] = n_eligible
    summary["n_eligible_jitter_robust_scanned"] = n_robust
    summary["cases"] = cases_figure(picked, tokens, ev, tr)
    summary["dose_scene"] = dose_figure(dose, tokens, ev, tr)
    (OUT / "cases.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: summary[k] for k in ("n_eligible", "n_eligible_jitter_robust_scanned")}, default=float))
    print(json.dumps(summary["cases"], indent=0, default=float)[:3000])
    print(json.dumps(summary["dose_scene"], default=float))


MC_PATHS: dict = {}

if __name__ == "__main__":
    main()
