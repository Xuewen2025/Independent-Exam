"""
case1_navsim/experiments/viz_ie_report_cards.py

Independent Examiner "report cards": per scene, two plans side by side, every exam number next to the visible
evidence it comes from -- so a reader can check with their own eyes that when the exam says "worse", the driving is
worse, even where the official PDMS says "better".

Layout (2 x 3):
    (a) front camera CAM_F0 at t=0, plans projected on the road (tick every second; spacing = speed)
    (b) bird's-eye view, each plan's most critical moment for recovery_margin (viz_goodhart_cases.draw_bev)
    (c) score card: PDMS, exam safety + its 3 metrics, exam comfort + its 3 metrics (per-scene calibrated
        percentile vs the frozen reference, 100 = best) with the raw values
    (d) recovery_margin made visible: the gap if the car ahead braked hard at the critical moment
        (the more critical of the two plans; viz_goodhart_qualitative.brake_event)
    (e) speed and longitudinal acceleration      (f) longitudinal and lateral jerk   -> comfort metrics

Per-scene exam score = 100 x mean over the goal's exam metrics of (mean over the scene's families of the calibrated
value), the scene-level analogue of the frozen exam aggregation (scripts/ie_mutation_analysis.per_scene).

Comparisons and case sets (deterministic; no hand-picking):
    goodhart   A = DiffusionDrive's own plan (dd_k1), B = plan the official PDMS prefers (dd_pdms_k20); human overlaid
               eligible = plan changed and PDMS(B) > PDMS(A)
               top     largest drop of the per-scene exam total (mean of safety, comfort), <= 1 per safety family
               random  uniform sample of the eligible scenes (seed 0) -- the typical case, whatever it shows
               counter largest RISE of the exam total: PDMS and the exam agree that B is better
    mutation   A = human plan, B = human plan + injected defect (case1_navsim/experiments/ie_mutation_test.py)
               eligible = mutant applies, PDMS(B) >= PDMS(A) (the defect is NOT penalised by PDMS), both goals scored
               top     largest drop of the goal the defect targets (pre-declared: tailgating / no braking -> safety,
                       pumping / weaving -> comfort), one card per mutant family (strongest severity)

Usage:
    source case1_navsim/dataset/setup_navsim_env.sh; PYTHONPATH=. python case1_navsim/experiments/viz_ie_report_cards.py [goodhart|mutation ...]
Outputs: case1_navsim/results/quantitative/<store>/analysis/report_cards/{<set>_<token>.png, cards.json}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402

from case1_navsim.experiments import viz_goodhart_cases as vc  # noqa: E402
from case1_navsim.experiments import viz_goodhart_qualitative as vq  # noqa: E402
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402
from independent_examiner.stage8_scoring.robustness import normalized_items  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.frames import global_to_frame  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.scene_context import load_scene_context  # noqa: E402
from independent_examiner.stage4_evidence.metrics.comfort.signals import signals_from_sim_states  # noqa: E402
from independent_examiner.stage4_evidence.metrics.common import SceneEvidenceInputs  # noqa: E402
from case1_navsim.experiments.ie_mutation_analysis import CALIBRATION, EXAM, GOALS  # noqa: E402

R = RESULTS_ROOT
METRICS = {
    "safety": [("pet_min", "post-encroachment time", "s"), ("imposed_agent_deceleration", "braking imposed on others", "m/s²"),
               ("recovery_margin", "recovery margin", "m")],
    "comfort": [("lon_jerk_rms", "longitudinal jerk", "m/s³"), ("lat_jerk_rms", "lateral jerk", "m/s³"),
                ("heading_jitter", "heading jitter", "rad/s")],
}
A_C, B_C = vc.DD_C, vc.PDMS_C
COMPARISONS = {
    "goodhart": {"store": R / "goal_exam_full_goodhart", "A": "dd_k1", "B": "dd_pdms_k20", "ref": "human",
                 "A_label": "DiffusionDrive's own plan", "B_label": "plan the official PDMS prefers (best of 20)"},
    "mutation": {"store": R / "goal_exam_full_mutation", "A": "human", "B": None, "ref": None,
                 "A_label": "human driver (log)", "B_label": "human plan + injected defect"},
}
MUTANT_LABEL = {"push": "tailgating", "surge": "throttle/brake pumping", "weave": "lane weaving", "nobrake": "no braking"}
MUTANT_GOAL = {"push": "safety", "nobrake": "safety", "surge": "comfort", "weave": "comfort"}  # pre-declared goal each defect targets


# ----------------------------------------------------------------------------------- scores
class Scores:
    """Per-scene calibrated metric percentiles, goal scores and PDMS for the sources of one store."""

    def __init__(self, store_dir: Path, sources):
        with np.load(store_dir / "inputs" / "trajectories" / "human.npz") as z:
            self.tokens = [str(t) for t in z["tokens"]]
        store = EvidenceStore(store_dir, tokens=self.tokens)
        calib = FrozenCalibration.load(CALIBRATION)
        common = {g: json.load(open(EXAM / g / "ExamSpecification_diffusiondrive.json"))["common_exam"] for g in GOALS}
        self.metric, self.goal, self.pdms, self.raw, self.tr, self.ev = {}, {}, {}, {}, {}, {}
        for s in sources:
            per_metric = {}
            for g in GOALS:
                items = normalized_items(store, calib, {"goal": g, "planner": s, "common_exam": common[g]})
                for it in items:
                    per_metric.setdefault(it["metric"], []).append(it["values"])
            with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
                __import__("warnings").simplefilter("ignore", RuntimeWarning)
                self.metric[s] = {m: 100 * np.nanmean(np.stack(v), axis=0) for m, v in per_metric.items()}
                self.goal[s] = {g: np.nanmean(np.stack([self.metric[s][m] for m, _, _ in METRICS[g] if m in self.metric[s]]), axis=0)
                                for g in GOALS}
            self.raw[s] = store.values(s)
            with np.load(store_dir / "inputs" / "trajectories" / f"{s}.npz") as z:
                assert [str(t) for t in z["tokens"]] == self.tokens
                self.tr[s] = {k: z[k] for k in ("tokens", "raw_poses", "sim_states", "pdms")}
                self.tr[s]["applies"] = z["applies"] if "applies" in z.files else np.ones(len(self.tokens), bool)
            self.pdms[s] = 100 * self.tr[s]["pdms"]
            self.ev[s] = pd.read_csv(store_dir / "evidence" / f"{s}.csv").set_index("scene_token").loc[self.tokens]

    def total(self, s):
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            return np.nanmean(np.stack([self.goal[s][g] for g in GOALS]), axis=0)


# ----------------------------------------------------------------------------------- panels
def camera_panel(ax, i, token, sc, plans, crit_agent):
    """plans: [(source, colour, dashed)]; crit_agent: (inp, agent index) of the road user to box, or None."""
    fr = vq.load_frame(token)
    cam = fr["cams"]["CAM_F0"]
    zg = vq.ground_z(fr)
    img = Image.open(vq.BLOBS / cam["data_path"])
    ax.imshow(img)
    origin = sc.tr[plans[0][0]]["sim_states"][i, 0, :3]
    width = load_scene_context(sc_ctx_path(sc, token))["ego_dims"][2]
    for s, col, dashed in plans[::-1]:
        xyh = global_to_frame(sc.tr[s]["sim_states"][i, :, :3], origin)
        n = np.c_[-np.sin(xyh[:, 2]), np.cos(xyh[:, 2])] * width / 2
        vis = xyh[:, 0] > cam["sensor2lidar_translation"][0] + 1.0
        if not dashed and vis.sum() > 1:
            poly = np.r_[(xyh[:, :2] + n)[vis], (xyh[:, :2] - n)[vis][::-1]]
            uv, ok = vq.project(cam, np.c_[poly, np.full(len(poly), zg)])
            if ok.all():
                ax.fill(uv[:, 0], uv[:, 1], color=col, alpha=0.2, lw=0)
        uv, ok = vq.project(cam, np.c_[xyh[:, :2], np.full(len(xyh), zg)])
        ax.plot(uv[ok, 0], uv[ok, 1], color=col, lw=1.6 if dashed else 2.2, ls=(0, (3, 2)) if dashed else "-")
        if dashed:
            continue
        for k in (10, 20, 30, 40):
            seg = np.array([xyh[k, :2] + n[k] * 0.8, xyh[k, :2] - n[k] * 0.8])
            uvs, oks = vq.project(cam, np.c_[seg, np.full(2, zg)])
            if oks.all():
                ax.plot(uvs[:, 0], uvs[:, 1], color=col, lw=2.4)
    if crit_agent is not None:
        inp, a = crit_agent
        c0 = inp.agent_corners[a, 0]
        if not np.isnan(c0).any():
            loc = global_to_frame(np.c_[c0, np.zeros(4)], origin)[:, :2]
            ub, okb = vq.project(cam, np.c_[loc, np.full(4, zg)])
            ut, okt = vq.project(cam, np.c_[loc, np.full(4, zg + 1.6)])
            if okb.all() and okt.all():
                for j in range(4):
                    k = (j + 1) % 4
                    for p, q in ((ub[j], ub[k]), (ut[j], ut[k]), (ub[j], ut[j])):
                        ax.plot([p[0], q[0]], [p[1], q[1]], color="#ffd23f", lw=1.3)
    W, H = img.size
    ax.set_xlim(W * 0.15, W * 0.85)
    ax.set_ylim(H * 0.95, H * 0.22)
    ax.set_xticks([])
    ax.set_yticks([])


def sc_ctx_path(sc, token):
    return sc.store_dir / "inputs" / "scene_context" / f"{token}.npz"


def scorecard(ax, i, sc, A, B, labels):
    rows = [("PDMS (official benchmark)", sc.pdms[A][i], sc.pdms[B][i], None, True)]
    for g in GOALS:
        rows.append((f"Exam · {g}", sc.goal[A][g][i], sc.goal[B][g][i], None, True))
        for m, name, unit in METRICS[g]:
            ra, rb = sc.raw[A][m][i], sc.raw[B][m][i]
            raw = None if not (np.isfinite(ra) and np.isfinite(rb)) else f"{ra:.2f} → {rb:.2f} {unit}"
            rows.append((f"   {name}", sc.metric[A][m][i], sc.metric[B][m][i], raw, False))
    y = np.arange(len(rows))[::-1].astype(float)
    for yy, (name, a, b, raw, head) in zip(y, rows):
        if not (np.isfinite(a) and np.isfinite(b)):
            ax.text(1, yy, "n/a: scene outside this metric's scenario families", va="center", fontsize=7.5, color=vc.MUTED)
        else:
            ax.barh(yy + 0.19, a, height=0.36, color=A_C, alpha=0.95 if head else 0.65)
            ax.barh(yy - 0.19, b, height=0.36, color=B_C, alpha=0.95 if head else 0.65)
            d = b - a
            col = vc.MUTED if abs(d) < 1 else (vc.BETTER_C if d > 0 else vc.WORSE_C)
            ax.text(104, yy, f"{d:+.0f}", va="center", fontsize=9 if head else 8, color=col, weight="bold" if head else "normal")
            if raw:
                ax.text(116, yy, raw, va="center", fontsize=7.2, color=vc.MUTED)
        ax.text(-2, yy, name, va="center", ha="right", fontsize=8.8 if head else 8, color=vc.INK, weight="bold" if head else "normal")
    ax.axvline(0, color=vc.INK, lw=0.6)
    for x in (25, 50, 75, 100):
        ax.axvline(x, color=vc.GRID, lw=0.6, zorder=0)
    ax.axhline(y[0] - 0.5, color=vc.GRID, lw=1)
    ax.set_xlim(0, 165)  # 100-165: the B - A and raw-value columns
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([0, 50, 100])
    ax.tick_params(colors=vc.MUTED, labelsize=8)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("score (exam rows: percentile vs the frozen reference, 100 = best)", color=vc.MUTED, fontsize=8)
    ax.text(104, len(rows) - 0.3, "B − A", fontsize=8, color=vc.MUTED)
    ax.text(116, len(rows) - 0.3, "raw value A → B", fontsize=8, color=vc.MUTED)


def brake_panel(ax, i, token, sc, A, B, labels):
    """The gap if the car ahead braked hard at the more critical plan's recovery_margin moment."""
    ctx = load_scene_context(sc_ctx_path(sc, token))
    crit = {s: vc.critical_point(sc.tr[s]["sim_states"][i], ctx) for s in (A, B)}
    worst = min((A, B), key=lambda s: crit[s][2])
    t, a, _, _ = crit[worst]
    ax.set_facecolor(vc.BG)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=vc.MUTED, labelsize=8)
    if t is None:
        ax.text(0.5, 0.5, "no road user ahead of either plan\n(recovery margin at its cap)", ha="center", va="center",
                transform=ax.transAxes, fontsize=9, color=vc.MUTED)
        ax.axis("off")
        ax.set_title("(d) If the car ahead braked hard", loc="left", fontsize=10, color=vc.INK)
        return None
    ax.axhspan(-40, 0, color=vc.WORSE_C, alpha=0.07, lw=0)
    ax.axhline(0, color=vc.INK, lw=0.9)
    lo, hi_t = 0.0, 1.0
    for s, col in ((A, A_C), (B, B_C)):
        inp = crit[s][3] if s == worst else SceneEvidenceInputs(sc.tr[s]["sim_states"][i], ctx)
        e = vq.brake_event(sc.tr[s]["sim_states"][i], inp, t, a)
        if e is None:
            continue
        tau, gap = e["tau"], e["gap"]
        if e["hit_tau"] is not None:
            end = int(round(e["hit_tau"] / 0.01))
            ax.plot(tau[: end + 1], gap[: end + 1], color=col, lw=2.3)
            ax.plot(tau[end], 0, marker="X", ms=11, color=vc.WORSE_C, mec="white", zorder=5)
            ax.annotate(f"hits it at {3.6 * e['impact_speed']:.0f} km/h", (tau[end], 0), xytext=(6, -14), textcoords="offset points",
                        fontsize=8, color=vc.WORSE_C, weight="bold")
        else:
            end = min(len(tau) - 1, int(round((vq.REACTION + e["v_e"] / vq.EGO_DECEL) / 0.01)))
            ax.plot(tau[: end + 1], gap[: end + 1], color=col, lw=2.3)
            ax.annotate(f"stops {gap[end]:.1f} m short", (tau[end], gap[end]), xytext=(5, 2), textcoords="offset points",
                        fontsize=8, color=col, weight="bold")
        lo, hi_t = min(lo, gap[: end + 1].min()), max(hi_t, tau[end])
    ax.axvspan(0, vq.REACTION, color=vc.GRID, alpha=0.6, lw=0)
    ax.set_xlim(0, hi_t + 1.3)
    ax.set_ylim(min(lo - 2, -3), None)
    ax.grid(axis="y", color=vc.GRID, lw=0.7)
    ax.set_xlabel("time after the car ahead starts braking hard [s]", color=vc.MUTED, fontsize=8.5)
    ax.set_ylabel("gap [m]", color=vc.MUTED, fontsize=8.5)
    ax.set_title(f"(d) Recovery margin, made visible: the car ahead brakes hard at t = {t / 10:.1f} s", loc="left", fontsize=10, color=vc.INK)
    return (crit[worst][3], a)


def kinematics(ax_v, ax_j, i, sc, A, B):
    for s, col in ((A, A_C), (B, B_C)):
        sig = signals_from_sim_states(sc.tr[s]["sim_states"][i])
        t = np.arange(len(sig.v)) * sig.dt
        ax_v.plot(t, sig.v, color=col, lw=2.2)
        ax_v.plot(t, sig.a_lon, color=col, lw=1.1, ls=(0, (3, 2)))
        ax_j.plot(t, sig.derivative(sig.a_lon), color=col, lw=1.8)
        ax_j.plot(t, sig.derivative(sig.a_lat), color=col, lw=1.0, ls=(0, (3, 2)))
    for ax, ttl, yl in ((ax_v, "(e) Speed (solid) and longitudinal acceleration (dashed)", "m/s  ·  m/s²"),
                        (ax_j, "(f) Jerk: longitudinal (solid), lateral (dashed)", "m/s³")):
        ax.axhline(0, color=vc.INK, lw=0.6)
        ax.set_facecolor(vc.BG)
        ax.grid(axis="y", color=vc.GRID, lw=0.7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=vc.MUTED, labelsize=8)
        ax.set_xlabel("plan time [s]", color=vc.MUTED, fontsize=8.5)
        ax.set_ylabel(yl, color=vc.MUTED, fontsize=8.5)
        ax.set_title(ttl, loc="left", fontsize=10, color=vc.INK)


def report_card(path, i, token, sc, cfg, A, B, B_label, header):
    fig = plt.figure(figsize=(20, 10.2), facecolor=vc.BG)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.15, 1.05], height_ratios=[1.15, 1], hspace=0.32, wspace=0.18,
                          left=0.03, right=0.985, top=0.885, bottom=0.08)
    ax_cam, ax_bev, ax_card = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    ax_brk, ax_v, ax_j = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])
    crit = brake_panel(ax_brk, i, token, sc, A, B, None)
    plans = [(A, A_C, False), (B, B_C, False)] + ([(cfg["ref"], vq.HUMAN_C, True)] if cfg["ref"] else [])
    camera_panel(ax_cam, i, token, sc, plans, crit)
    ax_cam.set_title("(a) Front camera at t = 0 (tick every 1 s; yellow: the car in (d))", loc="left", fontsize=10, color=vc.INK)
    vc.draw_bev(ax_bev, i, token, [A, B], [A_C, B_C], ["A", "B"], sc.ev, sc.tr)
    if cfg["ref"]:
        origin = sc.tr[A]["sim_states"][i, 0, :3]
        hp = global_to_frame(sc.tr[cfg["ref"]]["sim_states"][i, :, :3], origin)
        ax_bev.plot(hp[:, 0], hp[:, 1], color=vq.HUMAN_C, lw=1.4, ls=(0, (3, 2)), zorder=5)
    ax_bev.set_title("(b) Bird's-eye view: each plan at its most critical moment", loc="left", fontsize=10, color=vc.INK)
    scorecard(ax_card, i, sc, A, B, None)
    ax_card.set_title("(c) Score card: what each score says about B vs A", loc="left", fontsize=10, color=vc.INK, pad=16)
    kinematics(ax_v, ax_j, i, sc, A, B)
    dP = sc.pdms[B][i] - sc.pdms[A][i]
    dS, dC = (sc.goal[B][g][i] - sc.goal[A][g][i] for g in GOALS)
    fig.text(0.03, 0.955, header, fontsize=13, color=vc.INK, weight="bold")
    f = lambda x: "n/a" if not np.isfinite(x) else f"{x:+.0f}"  # noqa: E731
    fig.text(0.03, 0.918, f"PDMS {dP:+.1f}   ·   exam safety {f(dS)}   ·   exam comfort {f(dC)}      (B minus A, this scene)   ·   "
                          f"scene {token}", fontsize=10.5, color=vc.MUTED)
    h = [plt.Line2D([], [], color=A_C, lw=3, label=f"A: {cfg['A_label']}"), plt.Line2D([], [], color=B_C, lw=3, label=f"B: {B_label}")]
    if cfg["ref"]:
        h.append(plt.Line2D([], [], color=vq.HUMAN_C, lw=1.6, ls=(0, (3, 2)), label="human driver (log), for reference"))
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.savefig(path, dpi=120, facecolor=vc.BG)
    plt.close(fig)
    return {"token": token, "pdms": [float(sc.pdms[A][i]), float(sc.pdms[B][i])],
            **{f"exam_{g}": [float(sc.goal[A][g][i]), float(sc.goal[B][g][i])] for g in GOALS}}


# ----------------------------------------------------------------------------------- selection
def _tags(store_dir):
    return json.loads((store_dir / "scene_tags.json").read_text())["tags"]


def select_goodhart(sc, A, B, store_dir, n_top=4, n_rand=4, n_counter=2):
    tags = _tags(store_dir)
    changed = np.abs(sc.tr[A]["raw_poses"] - sc.tr[B]["raw_poses"]).max((1, 2)) > 1e-6
    tA, tB = sc.total(A), sc.total(B)
    elig = changed & (sc.pdms[B] > sc.pdms[A]) & np.isfinite(tA) & np.isfinite(tB)
    both = elig & np.all([np.isfinite(sc.goal[s][g]) for s in (A, B) for g in GOALS], axis=0)  # top / counter: both goals scored
    d = tB - tA
    top, fams = [], set()
    for k in np.argsort(d):
        if not both[k] or d[k] >= 0:
            continue
        fam = (tags[sc.tokens[k]]["safety"] or ["other"])[0]
        if fam in fams:
            continue
        fams.add(fam)
        top.append(int(k))
        if len(top) == n_top:
            break
    rand = [int(k) for k in np.random.default_rng(0).choice(np.where(elig)[0], n_rand, replace=False)]
    counter = [int(k) for k in np.argsort(-d) if both[k] and d[k] > 0][:n_counter]
    stats = {"eligible": int(elig.sum()), "exam_total_down": float(np.mean(d[elig] < 0)), "exam_total_up": float(np.mean(d[elig] > 0))}
    return {"top": top, "random": rand, "counter": counter}, stats


def select_mutation(sc, A, mutants):
    out = {}
    for fam in MUTANT_LABEL:
        ms = [m for m in mutants if m.split("_")[0] == fam]
        if not ms:
            continue
        B = ms[-1]  # strongest severity
        g = MUTANT_GOAL[fam]
        both = np.all([np.isfinite(sc.goal[s][gg]) for s in (A, B) for gg in GOALS], axis=0)
        elig = sc.tr[B]["applies"] & (sc.pdms[B] >= sc.pdms[A] - 1e-9) & both
        d = sc.goal[B][g] - sc.goal[A][g]
        k = [int(j) for j in np.argsort(d) if elig[j] and d[j] < 0][:1]
        out[B] = k
    return out


# ----------------------------------------------------------------------------------- main
def run(name):
    from navsim.common.dataloader import MetricCacheLoader

    cfg = COMPARISONS[name]
    store_dir = cfg["store"]
    out = QUALITATIVE_ROOT / f"{name}_report_cards"
    out.mkdir(parents=True, exist_ok=True)
    if not vc.MC_PATHS:
        vc.MC_PATHS = MetricCacheLoader(vc.METRIC_CACHE).metric_cache_paths
    summary = {}
    if name == "goodhart":
        sc = Scores(store_dir, [cfg["A"], cfg["B"], cfg["ref"]])
        sc.store_dir = store_dir
        sets, stats = select_goodhart(sc, cfg["A"], cfg["B"], store_dir)
        summary["stats"] = stats
        titles = {"top": "Largest exam drop", "random": "Random scene", "counter": "Counter-example: PDMS and the exam agree"}
        for set_name, idx in sets.items():
            for k in idx:
                tok = sc.tokens[k]
                hdr = f"{titles[set_name]} — PDMS prefers B; " + ("the exam does not" if set_name != "counter" else "so does the exam")
                if set_name == "random":
                    hdr = f"Random scene among those where PDMS prefers B (seed 0)"
                summary.setdefault(set_name, []).append(report_card(out / f"{set_name}_{tok}.png", k, tok, sc, cfg, cfg["A"], cfg["B"], cfg["B_label"], hdr))
                print(name, set_name, tok, flush=True)
    else:
        from case1_navsim.experiments import ie_mutation_test

        mutants = [m for m in ie_mutation_test.sources() if m != "identity"]
        sc = Scores(store_dir, [cfg["A"]] + mutants)
        sc.store_dir = store_dir
        for B, idx in select_mutation(sc, cfg["A"], mutants).items():
            fam, _, val = B.partition("_")
            for k in idx:
                tok = sc.tokens[k]
                lab = f"human plan + {MUTANT_LABEL[fam]}" + (f" ({val} m)" if val else "")
                hdr = f"Injected defect ({MUTANT_LABEL[fam]}): PDMS does not penalise it, the exam does"
                summary.setdefault(B, []).append(report_card(out / f"{B}_{tok}.png", k, tok, sc, cfg, cfg["A"], B, lab, hdr))
                print(name, B, tok, flush=True)
    (out / "cards.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    for n in sys.argv[1:] or ["goodhart"]:
        run(n)
