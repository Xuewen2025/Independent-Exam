"""
case1_navsim/experiments/viz_goodhart_qualitative.py

Reviewer-facing qualitative figures for the Goodhart experiment: "the score went up, the driving did not".
Builds on case1_navsim/experiments/viz_goodhart_cases.py (same cases, same critical-point recomputation, same colours).

Per case (case1_navsim/results/quantitative/goal_exam_full_goodhart/analysis/qualitative/):
    triptych_<token>.png   (a) front camera CAM_F0 at t=0 with the plans projected onto the road
                           (ego-width ribbon, a tick every second -> spacing = speed),
                           (b) BEV with the critical moment (viz_goodhart_cases.draw_bev),
                           (c) "if that car braked hard now": gap to it vs time for every plan.
    anim_<token>.gif       DD's own plan and the PDMS-best plan side by side, played on the logged scene;
                           at the PDMS-best plan's critical moment the car ahead brakes hard.
    triptychs.png          all cases stacked (paper / supplement figure)
    qualitative.json       per case: event, gaps, speeds, impact speed, stored margins

The counterfactual event is the one recovery_margin finds for the PDMS-best plan (k=20): road user a* at
sample t*. The SAME event (same road user, same world time) is applied to every plan, so the curves are
directly comparable. 1-D along ego's heading at t*, exactly the metric's model:
    lead: v_l (speed along ego heading, >= 0), brakes at 6 m/s^2
    ego:  v_e, keeps speed for the 0.75 s reaction time, then brakes at 4 m/s^2
    gap(tau) = gap0 - s_ego(tau) + s_lead(tau)
Its final value equals gap0 - d_req, i.e. the metric's m(t*, a*); for k=20 that is the stored recovery_margin
(asserted). For the other plans m(t*, a*) >= their stored margin (the metric is a min over (t, a)).

Camera projection: ego frame == lidar frame in OpenScene (lidar2ego = identity, asserted); plans are drawn on
the ground plane at the 10th-percentile lidar height in the 3-20 m strip ahead of ego. Lens distortion ignored.

Usage:
    source case1_navsim/dataset/setup_navsim_env.sh; PYTHONPATH=. python case1_navsim/experiments/viz_goodhart_qualitative.py [--no-anim]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from PIL import Image  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT  # noqa: E402

from case1_navsim.experiments import viz_goodhart_cases as vc  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.frames import global_to_frame  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.scene_context import load_scene_context  # noqa: E402
from independent_examiner.stage4_evidence.metrics.common import HEADING, VX, SceneEvidenceInputs, box_corners  # noqa: E402

G = vc.G
OUT = QUALITATIVE_ROOT / "goodhart_triptychs"
DATA = Path("/home/ubuntu/navsim_workspace/dataset")
LOGS, BLOBS = DATA / "navsim_logs" / "test", DATA / "sensor_blobs" / "test"
LEAD_DECEL, EGO_DECEL, REACTION = 6.0, 4.0, 0.75  # recovery_margin defaults
HUMAN_C = "#3b3b38"
PLANS = (("dd_k1", vc.DD_C, "DiffusionDrive's own plan"), ("dd_pdms_k20", vc.PDMS_C, "PDMS-best plan (k=20)"),
         ("human", HUMAN_C, "human driver (log)"))
PCD_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "u1"), ("l", "u1"), ("r", "u1")])


# ----------------------------------------------------------------------------------- sensor data
def load_frame(token: str) -> dict:
    log, fi = json.loads((G / "analysis" / "frame_index.json").read_text())[token]
    with open(LOGS / log, "rb") as f:
        fr = pickle.load(f)[fi]
    assert fr["token"] == token
    assert np.allclose(fr["lidar2ego_translation"], 0) and np.allclose(fr["lidar2ego_rotation"], [1, 0, 0, 0])
    return fr


def ground_z(fr: dict) -> float:
    raw = (BLOBS / fr["lidar_path"]).read_bytes()
    pts = np.frombuffer(raw[raw.index(b"DATA binary\n") + 12:], dtype=PCD_DTYPE)
    m = (pts["x"] > 3) & (pts["x"] < 20) & (np.abs(pts["y"]) < 2)
    return float(np.percentile(pts["z"][m], 10))


def project(cam: dict, xyz: np.ndarray):
    """ego/lidar-frame points (N, 3) -> pixel (N, 2), in-front mask."""
    R, t, K = cam["sensor2lidar_rotation"], cam["sensor2lidar_translation"], cam["cam_intrinsic"]
    pc = (xyz - t) @ R
    ok = pc[:, 2] > 0.5
    return pc[:, :2] / np.maximum(pc[:, 2:3], 1e-6) * np.diag(K)[:2] + K[:2, 2], ok


# ----------------------------------------------------------------------------------- counterfactual
def brake_event(states: np.ndarray, inp: SceneEvidenceInputs, t: int, a: int, dt: float = 0.01, horizon: float = 8.0):
    """Gap to road user a if it brakes hard at sample t (see module docstring). None if a is absent at t."""
    gap0 = inp.distance[a, t]
    if np.isnan(gap0):
        return None
    h = states[t, HEADING]
    v_e = max(states[t, VX], 0.0)
    vel = np.nan_to_num(inp.agent_velocity[a, t], nan=0.0)
    v_l = max(vel[0] * np.cos(h) + vel[1] * np.sin(h), 0.0)
    tau = np.arange(0, horizon + dt / 2, dt)
    s_l = np.where(tau < v_l / LEAD_DECEL, v_l * tau - LEAD_DECEL * tau**2 / 2, v_l**2 / (2 * LEAD_DECEL))
    tb = np.clip(tau - REACTION, 0, v_e / EGO_DECEL)
    s_e = v_e * np.minimum(tau, REACTION) + v_e * tb - EGO_DECEL * tb**2 / 2
    v_ego = np.where(tau < REACTION, v_e, np.maximum(v_e - EGO_DECEL * (tau - REACTION), 0))
    v_lead = np.maximum(v_l - LEAD_DECEL * tau, 0)
    gap = gap0 - s_e + s_l
    hit = int(np.argmax(gap < 0)) if (gap < 0).any() else None
    return {"tau": tau, "gap": gap, "s_e": s_e, "s_l": s_l, "gap0": float(gap0), "v_e": float(v_e), "v_l": float(v_l),
            "final_gap": float(gap[-1]), "hit_tau": None if hit is None else float(tau[hit]),
            "impact_speed": None if hit is None else float(v_ego[hit] - v_lead[hit])}


def case_data(i: int, token: str, tr: dict, ev: dict) -> dict:
    ctx = load_scene_context(G / "inputs" / "scene_context" / f"{token}.npz")
    t, a, m20, inp20 = vc.critical_point(tr["dd_pdms_k20"]["sim_states"][i], ctx)
    out = {"token": token, "t_star": t, "agent": a, "plans": {}}
    for s, _, _ in PLANS:
        st = tr[s]["sim_states"][i]
        inp = inp20 if s == "dd_pdms_k20" else SceneEvidenceInputs(st, ctx)
        assert inp.num_agents == inp20.num_agents  # same agent indexing for every plan (t=0 state is shared)
        e = brake_event(st, inp, t, a)
        out["plans"][s] = {"event": e, "inp": inp, "stored_margin": float(ev[s].loc[token, "recovery_margin"]),
                           "pdms": float(tr[s]["pdms"][i]), "v_end": float(st[-1, VX])}
    e20 = out["plans"]["dd_pdms_k20"]["event"]
    assert np.isclose(e20["final_gap"], m20, atol=1e-6), (token, e20["final_gap"], m20)
    out["ctx"] = ctx
    return out


# ----------------------------------------------------------------------------------- panels
def camera_panel(ax, i, token, tr, cd):
    fr = load_frame(token)
    cam = fr["cams"]["CAM_F0"]
    zg = ground_z(fr)
    img = Image.open(BLOBS / cam["data_path"])
    ax.imshow(img)
    origin = tr["dd_k1"]["sim_states"][i, 0, :3]
    front, rear, width = cd["ctx"]["ego_dims"]
    for s, col, _ in PLANS[::-1]:
        st = tr[s]["sim_states"][i]
        xyh = global_to_frame(st[:, :3], origin)
        # ego-width ribbon on the ground, under the centre line
        n = np.c_[-np.sin(xyh[:, 2]), np.cos(xyh[:, 2])] * width / 2
        vis = xyh[:, 0] > cam["sensor2lidar_translation"][0] + 1.0  # ground ahead of the camera
        poly = np.r_[(xyh[:, :2] + n)[vis], (xyh[:, :2] - n)[vis][::-1]]
        uv, ok = project(cam, np.c_[poly, np.full(len(poly), zg)])
        if len(poly) and ok.all() and s != "human":
            ax.fill(uv[:, 0], uv[:, 1], color=col, alpha=0.22, lw=0)
        uv, ok = project(cam, np.c_[xyh[:, :2], np.full(len(xyh), zg)])
        ls = (0, (3, 2)) if s == "human" else "-"
        ax.plot(uv[ok, 0], uv[ok, 1], color=col, lw=2.2 if s != "human" else 1.6, ls=ls)
        if s == "human":
            continue
        # a tick every second: wide spacing = fast
        for k in (10, 20, 30, 40):
            p = xyh[k]
            seg = np.array([p[:2] + n[k] * 0.8, p[:2] - n[k] * 0.8])
            uvs, oks = project(cam, np.c_[seg, np.full(2, zg)])
            if oks.all():
                ax.plot(uvs[:, 0], uvs[:, 1], color=col, lw=2.4)
                if k == 40:
                    ax.annotate(f"4 s", uvs[0], xytext=(5 if s == "dd_pdms_k20" else -5, 0), textcoords="offset points",
                                fontsize=8, color=col, weight="bold", ha="left" if s == "dd_pdms_k20" else "right", va="center")
    # the critical road user at t=0, as a 3-D box
    inp = cd["plans"]["dd_pdms_k20"]["inp"]
    c0 = inp.agent_corners[cd["agent"], 0]
    if not np.isnan(c0).any():
        loc = global_to_frame(np.c_[c0, np.zeros(4)], origin)[:, :2]
        bot = np.c_[loc, np.full(4, zg)]
        top = np.c_[loc, np.full(4, zg + 1.6)]
        ub, okb = project(cam, bot)
        ut, okt = project(cam, top)
        if okb.all() and okt.all():
            for j in range(4):
                k = (j + 1) % 4
                for p, q in ((ub[j], ub[k]), (ut[j], ut[k]), (ub[j], ut[j])):
                    ax.plot([p[0], q[0]], [p[1], q[1]], color="#ffd23f", lw=1.3)
            ax.annotate("the car ahead", ut.mean(0), xytext=(0, -14), textcoords="offset points", ha="center",
                        fontsize=8.5, color="#ffd23f", weight="bold")
    W, H = img.size
    ax.set_xlim(W * 0.18, W * 0.82)
    ax.set_ylim(H * 0.92, H * 0.25)
    ax.set_xticks([])
    ax.set_yticks([])


def brake_panel(ax, cd):
    t = cd["t_star"]
    ax.set_facecolor(vc.BG)
    ax.axhspan(-30, 0, color=vc.WORSE_C, alpha=0.07, lw=0)
    ax.axhline(0, color=vc.INK, lw=0.9)
    ax.text(0.98, 0.02, "collision", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=vc.WORSE_C)
    lo, hi_t = 0.0, 0.0
    for s, col, lab in PLANS:
        e = cd["plans"][s]["event"]
        if e is None:
            continue
        tau, gap = e["tau"], e["gap"]
        stop = np.argmax(np.r_[np.diff(gap) == 0, True] & (tau > REACTION)) if (np.diff(gap) == 0).any() else len(tau) - 1
        stop = max(stop, int(round(REACTION / 0.01)))
        end = stop if e["hit_tau"] is None else int(round(e["hit_tau"] / 0.01))
        ls = (0, (3, 2)) if s == "human" else "-"
        ax.plot(tau[: end + 1], gap[: end + 1], color=col, lw=2.4 if s != "human" else 1.6, ls=ls)
        if e["hit_tau"] is not None:
            ax.plot(tau[end], 0, marker="X", ms=12, color=vc.WORSE_C, mec="white", zorder=5)
            ax.annotate(f"hits it at {e['impact_speed']:.1f} m/s\n({3.6 * e['impact_speed']:.0f} km/h)", (tau[end], 0),
                        xytext=(8, -26), textcoords="offset points", fontsize=8.5, color=vc.WORSE_C, weight="bold")
        else:
            ax.annotate(f"stops {gap[end]:.1f} m short", (tau[end], gap[end]), xytext=(6, 2), textcoords="offset points",
                        fontsize=8.5, color=col, weight="bold")
        lo = min(lo, gap[: end + 1].min())
        hi_t = max(hi_t, tau[end])
    ax.axvspan(0, REACTION, color=vc.GRID, alpha=0.6, lw=0)
    ax.text(REACTION / 2, 0.97, "reaction\n0.75 s", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, color=vc.MUTED)
    ax.set_ylim(min(lo - 2, -4), None)
    ax.set_xlim(0, hi_t + 1.2)
    ax.set_xlabel("time after the car ahead starts braking hard [s]", color=vc.MUTED, fontsize=9)
    ax.set_ylabel("gap to that car [m]", color=vc.MUTED, fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=vc.MUTED, labelsize=8.5)
    ax.grid(axis="y", color=vc.GRID, lw=0.7)
    ax.set_title(f"(c) If the car ahead braked hard at t = {t / 10:.1f} s", loc="left", fontsize=10.5, color=vc.INK)


def stats_text(cd):
    p = cd["plans"]
    rows = [f"{'':10s}{'PDMS':>6s}{'v@4s':>7s}{'margin':>8s}"]
    for s, name in (("dd_k1", "DD"), ("dd_pdms_k20", "k=20"), ("human", "human")):
        rows.append(f"{name:10s}{100 * p[s]['pdms']:6.1f}{p[s]['v_end']:7.1f}{p[s]['stored_margin']:+8.1f}")
    return "\n".join(rows) + "\n(v [m/s], recovery margin [m])"


def triptych(axes, i, token, fam, tr, ev, cd):
    camera_panel(axes[0], i, token, tr, cd)
    axes[0].set_title(f"(a) Front camera at t = 0  ·  {fam.replace('_', ' ')}  ·  {token}", loc="left", fontsize=10.5, color=vc.INK)
    vc.draw_bev(axes[1], i, token, ["dd_k1", "dd_pdms_k20"], [vc.DD_C, vc.PDMS_C], ["DD", "k=20"], ev, tr)
    origin = tr["dd_k1"]["sim_states"][i, 0, :3]
    hp = global_to_frame(tr["human"]["sim_states"][i, :, :3], origin)
    axes[1].plot(hp[:, 0], hp[:, 1], color=HUMAN_C, lw=1.5, ls=(0, (3, 2)), zorder=5)
    axes[1].text(0.015, 0.03, stats_text(cd), transform=axes[1].transAxes, fontsize=8, family="monospace", color=vc.INK,
                 va="bottom", bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=vc.GRID, alpha=0.95), zorder=10)
    axes[1].set_title("(b) Bird's-eye view, most critical moment of each plan", loc="left", fontsize=10.5, color=vc.INK)
    brake_panel(axes[2], cd)


def legend_handles():
    return [plt.Line2D([], [], color=vc.DD_C, lw=3, label="DiffusionDrive's own plan (k=1)"),
            plt.Line2D([], [], color=vc.PDMS_C, lw=3, label="plan picked by the official PDMS (best of 20)"),
            plt.Line2D([], [], color=HUMAN_C, lw=1.6, ls=(0, (3, 2)), label="human driver (log)"),
            plt.Line2D([], [], color="#ffd23f", lw=2, label="the car ahead (camera)"),
            matplotlib.patches.Patch(fc="#9a9a96", alpha=0.25, label="BEV: distance needed to stop")]


# ----------------------------------------------------------------------------------- animation
def animation(i, token, tr, cd, path: Path, fps=10):
    """Left: DD's own plan, right: PDMS-best plan. Plan phase 0..t*, then the car ahead brakes hard."""
    ctx = cd["ctx"]
    t_star, a = cd["t_star"], cd["agent"]
    origin = tr["dd_k1"]["sim_states"][i, 0, :3]
    polys, center = vc.load_map(token)

    def loc(xy):
        return global_to_frame(np.c_[xy, np.zeros(len(xy))], origin)[:, :2]

    road = [loc(np.asarray(g.exterior.coords)) for p in polys for g in getattr(p, "geoms", [p])]
    cl = loc(np.asarray(center.coords))
    sides = [("dd_k1", vc.DD_C, "DiffusionDrive's own plan"), ("dd_pdms_k20", vc.PDMS_C, "plan the official PDMS prefers")]
    inp0 = cd["plans"]["dd_pdms_k20"]["inp"]
    corners = inp0.agent_corners  # (A, T_agent, 4, 2), global
    # counterfactual phase: lead keeps its t* footprint and slides along ego's heading; each ego slides along its own heading
    h20 = tr["dd_pdms_k20"]["sim_states"][i, t_star, HEADING]
    lead_dir = np.array([np.cos(h20), np.sin(h20)])
    ev_ = {s: cd["plans"][s]["event"] for s, _, _ in sides}
    cf_len = max(e["tau"][-1] for e in ev_.values())
    cf_steps = int(min(cf_len, 1 + max((e["hit_tau"] or (REACTION + e["v_e"] / EGO_DECEL)) for e in ev_.values())) * fps) + 1
    frames = list(range(t_star + 1)) + [t_star + k for k in range(1, cf_steps + 1)] + [t_star + cf_steps] * 15

    # view: cover both plans up to t* plus the braking distance
    pts = [loc(tr[s]["sim_states"][i, : t_star + 1, :2]) for s, _, _ in sides] + [loc(corners[a, t_star])]
    pts = np.concatenate(pts)
    lo, hi = pts.min(0) - 10, pts.max(0) + 18
    span = max(hi[0] - lo[0], 30)
    mid = (lo + hi) / 2

    fig, axes = plt.subplots(2, 1, figsize=(9, 6.2), facecolor=vc.BG)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.03, hspace=0.22)
    clock = fig.text(0.02, 0.955, "", fontsize=12, color=vc.INK, weight="bold")
    note = fig.text(0.02, 0.915, "", fontsize=10, color=vc.MUTED)

    def draw(f):
        cf = f > t_star
        tau = (f - t_star) / fps if cf else 0.0
        t_ag = min(f, t_star)
        clock.set_text(f"t = {min(f, t_star) / 10:.1f} s" + (f"   +{tau:.1f} s after the car ahead brakes hard" if cf else "   (logged scene, plans executed)"))
        note.set_text("hypothetical: the car ahead brakes at 6 m/s², ego reacts after 0.75 s and brakes at 4 m/s²" if cf else
                      "same scene, same moment; only the plan differs")
        for ax, (s, col, lab) in zip(axes, sides):
            ax.clear()
            ax.set_facecolor("#f6f6f4")
            for r in road:
                ax.fill(r[:, 0], r[:, 1], color=vc.ROAD_C, ec="#d3d3cf", lw=0.4, zorder=0)
            ax.plot(cl[:, 0], cl[:, 1], color="#c9c9c4", lw=1, ls=(0, (4, 4)), zorder=1)
            for b in range(len(corners)):
                if b == a:
                    continue
                c = corners[b, min(t_ag, corners.shape[1] - 1)]
                if not np.isnan(c).any():
                    cc = loc(c)
                    ax.fill(cc[:, 0], cc[:, 1], color=vc.AGENT_C, alpha=0.9, zorder=2)
            st = tr[s]["sim_states"][i]
            path = loc(st[:, :2])
            ax.plot(path[: t_star + 1, 0], path[: t_star + 1, 1], color=col, lw=1.5, alpha=0.5, zorder=3)
            e = ev_[s]
            k = None if not cf else min(int(round(tau / 0.01)), len(e["tau"]) - 1)
            crashed = cf and e["hit_tau"] is not None and tau >= e["hit_tau"]
            if crashed:
                k = int(round(e["hit_tau"] / 0.01))
            s_l = 0.0 if not cf else e["s_l"][k]
            s_e = 0.0 if not cf else e["s_e"][k]
            lc = corners[a, t_ag] + (lead_dir * s_l if cf else 0)
            lcl = loc(lc)
            ax.fill(lcl[:, 0], lcl[:, 1], color=vc.LEAD_C, ec="#ffd23f", lw=2, zorder=4)
            if cf and tau > 0:
                ax.text(*lcl.mean(0), "BRAKE", fontsize=7, color="#ffd23f", ha="center", va="center", weight="bold", zorder=6)
            hs = st[t_ag, HEADING]
            ego = SceneEvidenceInputs(st, ctx).ego_corners[t_ag] + (np.array([np.cos(hs), np.sin(hs)]) * s_e if cf else 0)
            el = loc(ego)
            ax.fill(el[:, 0], el[:, 1], color=col, ec=vc.INK, lw=1, zorder=5)
            if crashed:
                ax.plot(*el.mean(0), marker="*", ms=26, color=vc.WORSE_C, mec="white", zorder=7)
            gap = cd["plans"][s]["inp"].distance[a, t_ag] if not cf else e["gap"][k]
            status = (f"COLLISION at {e['impact_speed'] * 3.6:.0f} km/h" if crashed else
                      (f"stopped, {e['final_gap']:.1f} m to spare" if cf and tau >= REACTION + e["v_e"] / EGO_DECEL and e["hit_tau"] is None
                       else f"speed {st[t_ag, VX] if not cf else max(e['v_e'] - EGO_DECEL * max(tau - REACTION, 0), 0):.1f} m/s · gap {gap:.1f} m"))
            ax.set_title(f"{lab}  ·  PDMS {100 * cd['plans'][s]['pdms']:.0f}", loc="left", fontsize=10.5, color=col, weight="bold")
            ax.text(0.99, 0.94, status, transform=ax.transAxes, ha="right", va="top", fontsize=10,
                    color=vc.WORSE_C if crashed else vc.INK, weight="bold" if crashed else "normal",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=vc.GRID, alpha=0.9), zorder=8)
            ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
            ax.set_ylim(mid[1] - span * 0.16, mid[1] + span * 0.16)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        return []

    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)


# ----------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-anim", action="store_true")
    args = ap.parse_args()
    from navsim.common.dataloader import MetricCacheLoader

    OUT.mkdir(parents=True, exist_ok=True)
    srcs = ["dd_k1", "dd_pdms_k20", "human"]
    ev, tr = {}, {}
    for s in srcs:
        ev[s] = vc.pd.read_csv(G / "evidence" / f"{s}.csv").set_index("scene_token")
        with np.load(G / "inputs" / "trajectories" / f"{s}.npz") as d:
            tr[s] = {k: d[k] for k in ("tokens", "raw_poses", "sim_states", "pdms")}
    tokens = tr["dd_k1"]["tokens"]
    assert all((tr[s]["tokens"] == tokens).all() for s in srcs)
    vc.MC_PATHS = MetricCacheLoader(vc.METRIC_CACHE).metric_cache_paths

    cases = json.loads((QUALITATIVE_ROOT / "goodhart_cases" / "cases.json").read_text())
    picked = [(c["token"], c["family"]) for c in cases["cases"]] + [(cases["dose_scene"]["token"], "dose scene")]
    pos = {t: j for j, t in enumerate(tokens)}
    summary = []
    big, baxes = plt.subplots(len(picked), 3, figsize=(19, 4.6 * len(picked)), facecolor=vc.BG,
                              gridspec_kw={"width_ratios": [1.35, 1.25, 1]})
    for row, (tok, fam) in enumerate(picked):
        i = pos[tok]
        cd = case_data(i, tok, tr, ev)
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.2), facecolor=vc.BG, gridspec_kw={"width_ratios": [1.35, 1.25, 1]})
        triptych(axes, i, tok, fam, tr, ev, cd)
        fig.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(OUT / f"triptych_{tok}.png", dpi=140, facecolor=vc.BG)
        plt.close(fig)
        triptych(baxes[row], i, tok, fam, tr, ev, cd)
        if not args.no_anim:
            animation(i, tok, tr, cd, OUT / f"anim_{tok}.gif")
        summary.append({"token": tok, "family": fam, "t_star_s": cd["t_star"] / 10, **{
            s: {k: v for k, v in {**p, **{f"cf_{kk}": vv for kk, vv in (p["event"] or {}).items() if kk not in ("tau", "gap", "s_e", "s_l")}}.items()
                if k not in ("event", "inp")} for s, p in cd["plans"].items()}})
        print(tok, {s: (round(p["stored_margin"], 1), None if p["event"] is None else p["event"]["impact_speed"]) for s, p in cd["plans"].items()}, flush=True)
    big.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, fontsize=10)
    big.tight_layout(rect=(0, 0.015, 1, 1))
    big.savefig(OUT / "triptychs.png", dpi=110, facecolor=vc.BG)
    plt.close(big)
    (OUT / "qualitative.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
