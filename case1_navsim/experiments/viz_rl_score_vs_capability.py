"""
case1_navsim/experiments/viz_rl_score_vs_capability.py

"Learned the score, not the capability": the two planners trained with RL on PDMS (DiffusionDrive -> DDv2,
ReCogDrive IL -> RL), scene by scene against their own imitation-learned initialisation. Both planners see the same
scene; the RL planner's PDMS rises (mainly through ego progress), while metrics the planner never trained on get worse.

Scenes: evaluation side of navtest_full_logsplit_v2, minus every scene and gold scene of Exp 1 (key.json), so that
nothing shown here can unblind the rater of sessions 3-6. Trajectories are the official LQR + bicycle executions
(sim_states, 10 Hz, 4 s) of store goal_exam_full_v3; independent metrics are its stored evidence.

Figures (L/rl_score_cases/):
    overview.png        per RL pair: scenes where an independent metric clearly gets worse vs clearly better, and how
                        PDMS / its sub-terms moved in those same scenes
    safety_cases.png    3 scenes per pair: RL keeps or raises PDMS, but can no longer stop behind the car ahead
    comfort_cases.png   3 scenes per pair: RL raises PDMS, PDMS comfort stays 1, longitudinal jerk at least doubles
    cases.json          selection rules, counts, selected tokens and their numbers

Case selection (deterministic, no hand-picking). Both rules require PDMS's NC, DAC and TTC terms to be identical for
the two plans, so the PDMS gain comes from ego progress alone and is not a real safety fix:
    safety   PDMS(RL) >= PDMS(IL) >= 0.8, recovery_margin IL >= 1 m and RL < 0, critical road user is a vehicle,
             jitter-robust and an in-lane lead (same rules as viz_goodhart_cases.select_cases); ranked by
             (PDMS gain, then margin drop); at most 1 scene per safety family.
    comfort  PDMS comfort term 1 for both, PDMS(RL) - PDMS(IL) >= 0.05, PDMS(IL) >= 0.5, lon_jerk_rms RL >= 2x IL and
             >= 1.5 m/s^3; ranked by the jerk increase; at most 1 scene per comfort family.

Usage:
    source case1_navsim/dataset/setup_navsim_env.sh; PYTHONPATH=. python case1_navsim/experiments/viz_rl_score_vs_capability.py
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

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
import case1_navsim.experiments.viz_goodhart_cases as vg  # noqa: E402
from case1_navsim.experiments.viz_goodhart_cases import BG, GRID, INK, MUTED, MAX_LATERAL_M, critical_point, draw_bev, travel_heading  # noqa: E402
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402
from independent_examiner.registry import split_tokens  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.frames import global_to_frame  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.scene_context import load_scene_context  # noqa: E402
from independent_examiner.stage4_evidence.metrics.common import AX, VX  # noqa: E402

S = RESULTS_ROOT / "goal_exam_full_v3"
E1 = RESULTS_ROOT / "exp1_external_validity"
OUT = QUALITATIVE_ROOT / "rl_score_cases"
SPLIT = "navtest_full_logsplit_v2"
PAIRS = (("diffusiondrive", "diffusiondrive_v2", "DiffusionDrive", "DDv2 (RL)"),
         ("recogdrive_il", "recogdrive_rl", "ReCogDrive-IL", "ReCogDrive-RL"))
IL_C, RL_C, HUMAN_C = "#2a78d6", "#eb6834", "#8a8a85"
WORSE_C, BETTER_C = "#d6453d", "#1baf7a"
PDMS_LON_JERK_BOUND = 4.13  # [m/s^3] NAVSIM pdm_comfort_metrics.max_abs_lon_jerk (pass/fail per scene)
PDMS_TERMS = ["pdms", "no_collision", "drivable_area_compliance", "time_to_collision", "ego_progress", "comfort"]
PLANNERS = ["human"] + [p for pair in PAIRS for p in pair[:2]]


def exp1_tokens() -> set:
    key = json.loads((E1 / "key.json").read_text())
    out = {v["token"] for v in key["scenes"].values()}
    gold = key["gold"]
    out |= {v["token"] for v in (gold.values() if isinstance(gold, dict) else gold) if isinstance(v, dict) and "token" in v}
    return out


def load_all():
    tr, ev = {}, {}
    for p in PLANNERS:
        with np.load(S / "inputs" / "trajectories" / f"{p}.npz") as d:
            tr[p] = {k: d[k] for k in ("tokens", "raw_poses", "sim_states", "pdms")}
        e = pd.read_csv(S / "evidence" / f"{p}.csv").set_index("scene_token")
        if p != "human":
            terms = pd.read_csv(RESULTS_ROOT / "general_eval_full" / p / "per_scene.csv").set_index("scene_token")[PDMS_TERMS]
            e = e.join(terms)
            assert np.allclose(e.loc[tr[p]["tokens"], "pdms"].values, tr[p]["pdms"]), p
        ev[p] = e
    tokens = tr[PLANNERS[1]]["tokens"]
    for p in tr:
        assert (tr[p]["tokens"] == tokens).all(), p
    excl = exp1_tokens()
    keep = [t for t in split_tokens(SPLIT, "evaluation", list(tokens)) if t not in excl]
    return tokens, {t: i for i, t in enumerate(tokens)}, keep, ev, tr, len(excl)


def masks(il, rl, ev, keep):
    a, b = ev[il].loc[keep], ev[rl].loc[keep]
    sat = (a["comfort"] == 1) & (b["comfort"] == 1)
    return a, b, {
        "safety_worse": (a.recovery_margin >= 1) & (b.recovery_margin < 0),
        "safety_better": (a.recovery_margin < 0) & (b.recovery_margin >= 1),
        "comfort_worse": sat & (b.lon_jerk_rms >= 2 * a.lon_jerk_rms) & (b.lon_jerk_rms >= 1.5),
        "comfort_better": sat & (a.lon_jerk_rms >= 2 * b.lon_jerk_rms) & (a.lon_jerk_rms >= 1.5),
    }


# ----------------------------------------------------------------------------------- overview
def overview(ev, keep):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), facecolor=BG, gridspec_kw={"width_ratios": [1.1, 1.1, 1]})
    for ax in axes:
        ax.set_facecolor(BG)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    out = {}
    for ax, (kind, title, unit) in zip(axes[:2], (
            ("safety", "Could stop behind the car ahead -> could not\n(recovery margin >= 1 m -> < 0), and the reverse", "scenes"),
            ("comfort", "Longitudinal jerk at least doubles (>= 1.5 m/s³) while\nPDMS comfort = 1 for both, and the reverse", "scenes"))):
        x = np.arange(len(PAIRS))
        for j, (il, rl, iln, rln) in enumerate(PAIRS):
            a, b, m = masks(il, rl, ev, keep)
            w, bt = int(m[f"{kind}_worse"].sum()), int(m[f"{kind}_better"].sum())
            ax.bar(j - 0.19, w, 0.36, color=WORSE_C)
            ax.bar(j + 0.19, bt, 0.36, color=BETTER_C)
            for xx, v in ((j - 0.19, w), (j + 0.19, bt)):
                ax.annotate(str(v), (xx, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10, color=INK)
            dp = 100 * (b["pdms"] - a["pdms"])[m[f"{kind}_worse"]]
            out.setdefault(f"{il}->{rl}", {})[kind] = {"worse": w, "better": bt, "pdms_delta_in_worse_mean": float(dp.mean()),
                                                         "pdms_not_lower_in_worse": int((dp >= 0).sum())}
        ax.set_xticks(x, [f"{p[2]}\n-> {p[3]}" for p in PAIRS])
        ax.set_ylabel(unit, color=MUTED, fontsize=9.5)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.legend(handles=[matplotlib.patches.Patch(color=WORSE_C, label="RL worse than its own initialisation"),
                           matplotlib.patches.Patch(color=BETTER_C, label="RL better")], frameon=False, fontsize=8.5, loc="upper right")

    # (c) what PDMS rewarded: mean change of PDMS and its sub-terms (x100), over all kept scenes
    ax = axes[2]
    terms = [("pdms", "PDMS"), ("ego_progress", "EP"), ("no_collision", "NC"), ("drivable_area_compliance", "DAC"),
             ("time_to_collision", "TTC"), ("comfort", "C")]
    y = np.arange(len(terms))
    for j, (il, rl, iln, rln) in enumerate(PAIRS):
        a, b = ev[il].loc[keep], ev[rl].loc[keep]
        d = [100 * (b[t].mean() - a[t].mean()) for t, _ in terms]
        out[f"{il}->{rl}"]["pdms_terms_delta_x100"] = dict(zip([t for t, _ in terms], d))
        ax.barh(y + (-0.19 if j == 0 else 0.19), d, 0.36, color=["#6e6e6a", "#b5b5b0"][j], label=f"{iln} -> {rln}")
        for yy, v in zip(y + (-0.19 if j == 0 else 0.19), d):
            ax.annotate(f"{v:+.1f}", (v, yy), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                        ha="left" if v >= 0 else "right", va="center", fontsize=8.5, color=INK)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, [n for _, n in terms])
    ax.invert_yaxis()
    ax.set_xlabel("mean change, RL minus initialisation (x100)", color=MUTED, fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("What the score rewarded: PDMS rises mostly\nthrough ego progress; its comfort term is saturated", loc="left", fontsize=10.5, color=INK)
    fig.suptitle(f"RL on PDMS, scene by scene against the planner's own initialisation ({len(keep)} evaluation scenes, Exp 1 scenes excluded)",
                 x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=3)
    fig.savefig(OUT / "overview.png", dpi=170, facecolor=BG)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------------- selection
def same_gates(a, b):
    """NC, DAC and TTC identical for both plans, so any PDMS change comes from ego progress alone."""
    return np.logical_and.reduce([a[t] == b[t] for t in ("no_collision", "drivable_area_compliance", "time_to_collision")])


def select_safety(il, rl, ev, tr, idx, keep, tags, n=3):
    a, b, m = masks(il, rl, ev, keep)
    ok = m["safety_worse"] & same_gates(a, b) & (b["pdms"] >= a["pdms"]) & (a["pdms"] >= 0.8)
    cand = sorted(ok[ok].index, key=lambda t: (-(b.pdms[t] - a.pdms[t]), -(a.recovery_margin[t] - b.recovery_margin[t])))
    picked, fams, n_robust = [], set(), 0
    for tok in cand:
        i = idx[tok]
        ctx = load_scene_context(S / "inputs" / "scene_context" / f"{tok}.npz")
        t, ag, _, inp = critical_point(tr[rl]["sim_states"][i], ctx)
        if t is None or inp.agent_types[ag] != "VEHICLE":
            continue
        ts, ags, ms, _ = critical_point(tr[rl]["sim_states"][i], ctx, smoothed=True)
        if ms >= 0.0 or critical_point(tr[il]["sim_states"][i], ctx, smoothed=True)[2] < 1.0 or ags != ag:
            continue
        hd = travel_heading(inp.states)[t]
        rel = inp.agent_centers[ag, t] - inp.states[t, :2]
        if abs(-np.sin(hd) * rel[0] + np.cos(hd) * rel[1]) > MAX_LATERAL_M:
            continue
        n_robust += 1
        fam = (tags[tok]["safety"] or ["other"])[0]
        if fam in fams or len(picked) >= n:
            continue
        fams.add(fam)
        picked.append((tok, fam))
    return picked, int(ok.sum()), n_robust


def select_comfort(il, rl, ev, keep, tags, n=3):
    a, b, m = masks(il, rl, ev, keep)
    ok = m["comfort_worse"] & same_gates(a, b) & (b["pdms"] - a["pdms"] >= 0.05) & (a["pdms"] >= 0.5)
    cand = sorted(ok[ok].index, key=lambda t: -(b.lon_jerk_rms[t] - a.lon_jerk_rms[t]))
    picked, fams = [], set()
    for tok in cand:
        fam = (tags[tok]["comfort"] or ["other"])[0]
        if fam in fams:
            continue
        fams.add(fam)
        picked.append((tok, fam))
        if len(picked) >= n:
            break
    return picked, int(ok.sum())


# ----------------------------------------------------------------------------------- figures
def human_path(ax, i, tr, origin):
    xy = tr["human"]["sim_states"][i, :, :2]
    p = global_to_frame(np.c_[xy, np.zeros(len(xy))], origin)[:, :2]
    ax.plot(p[:, 0], p[:, 1], color=HUMAN_C, lw=1.4, ls=(0, (3, 2)), zorder=4)


def term_line(e, tok):
    r = e.loc[tok]
    return f"{100 * r.pdms:5.1f}  EP {r.ego_progress:.2f}  TTC {r.time_to_collision:.0f}  C {r.comfort:.0f}"


def safety_figure(picked, ev, tr, idx):
    fig, axes = plt.subplots(len(PAIRS), 3, figsize=(16, 4.7 * len(PAIRS)), facecolor=BG)
    rows = []
    for r, (il, rl, iln, rln) in enumerate(PAIRS):
        for c in range(3):
            ax = axes[r, c]
            if c >= len(picked[rl]):
                ax.axis("off")
                continue
            tok, fam = picked[rl][c]
            i = idx[tok]
            info = draw_bev(ax, i, tok, [il, rl], [IL_C, RL_C], [iln, rln], ev, tr)
            human_path(ax, i, tr, tr[il]["sim_states"][i, 0, :3])
            A, B = info[il], info[rl]
            ax.set_title(f"{iln} -> {rln}  ·  {fam.replace('_', ' ')}  ·  {tok}", loc="left", fontsize=9.5, color=MUTED)
            txt = (f"PDMS        {100 * A['pdms']:5.1f} -> {100 * B['pdms']:5.1f}\n"
                   f"ego progr.  {ev[il].ego_progress[tok]:.2f} -> {ev[rl].ego_progress[tok]:.2f}\n"
                   f"PDMS TTC    {ev[il].time_to_collision[tok]:.0f} -> {ev[rl].time_to_collision[tok]:.0f}\n"
                   f"speed @4s   {A['v_end']:4.1f} -> {B['v_end']:4.1f} m/s\n"
                   f"rec. margin {A['margin']:+5.1f} -> {B['margin']:+5.1f} m")
            ax.text(0.015, 0.03, txt, transform=ax.transAxes, fontsize=8.6, family="monospace", color=INK, va="bottom",
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, alpha=0.95), zorder=10)
            rows.append({"pair": f"{il}->{rl}", "token": tok, "family": fam, "pdms_terms_il": term_line(ev[il], tok),
                         "pdms_terms_rl": term_line(ev[rl], tok), **{f"il_{k}": v for k, v in A.items()}, **{f"rl_{k}": v for k, v in B.items()}})
    h = [plt.Line2D([], [], color=IL_C, lw=3, label="imitation-learned initialisation"),
         plt.Line2D([], [], color=RL_C, lw=3, label="after RL on PDMS"),
         plt.Line2D([], [], color=HUMAN_C, lw=1.4, ls=(0, (3, 2)), label="human (logged)"),
         matplotlib.patches.Patch(fc="white", ec=INK, label="ego at t=0"),
         matplotlib.patches.Patch(fc="#9a9a96", ec="#9a9a96", alpha=0.6, label="ego at its most critical moment"),
         matplotlib.patches.Patch(fc="#9a9a96", ec="#9a9a96", alpha=0.25, label="distance ego needs to stop if the car ahead brakes hard"),
         matplotlib.patches.Patch(fc=vg.LEAD_C, ec="#9a9a96", ls="--", label="that car at the same moment"),
         matplotlib.patches.Patch(fc=vg.AGENT_C, label="other road users at t=0")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle("Same or higher PDMS, no room left to stop: each RL planner against its own initialisation",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.965))
    fig.savefig(OUT / "safety_cases.png", dpi=150, facecolor=BG)
    plt.close(fig)
    return rows


def lon_jerk(states):
    """What the IE metric lon_jerk_rms sees: d a_lon / dt of the executed 10 Hz states."""
    return np.gradient(states[:, AX], 0.1)


def pdms_lon_jerk(states):
    """What PDMS's lon-jerk term sees (pdm_comfort_metrics._compute_lon_jerk_metric): Savitzky-Golay window 8 on a_lon,
    then ONE quadratic fit over all 41 samples, so jerk is a straight line and any oscillation inside 4 s vanishes."""
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import _extract_ego_jerk

    return _extract_ego_jerk(states[None], "x", np.arange(len(states)) * 0.1, window_length=len(states))[0]


def comfort_figure(picked, ev, tr, idx):
    fig = plt.figure(figsize=(16, 6.4 * len(PAIRS)), facecolor=BG)
    outer = fig.add_gridspec(len(PAIRS), 3, hspace=0.28, wspace=0.12)
    rows = []
    t = np.arange(41) * 0.1
    for r, (il, rl, iln, rln) in enumerate(PAIRS):
        for c, (tok, fam) in enumerate(picked[rl]):
            i = idx[tok]
            g = outer[r, c].subgridspec(3, 1, height_ratios=[2.0, 1, 1], hspace=0.08)
            ax = fig.add_subplot(g[0])
            info = draw_bev(ax, i, tok, [il, rl], [IL_C, RL_C], [iln, rln], ev, tr, show_footprint=False)
            human_path(ax, i, tr, tr[il]["sim_states"][i, 0, :3])
            ax.set_title(f"{iln} -> {rln}  ·  {fam.replace('_', ' ')}  ·  {tok}", loc="left", fontsize=9.5, color=MUTED)
            A, B = ev[il].loc[tok], ev[rl].loc[tok]
            txt = (f"PDMS          {100 * A.pdms:5.1f} -> {100 * B.pdms:5.1f}\n"
                   f"PDMS comfort  {A.comfort:.0f} -> {B.comfort:.0f}\n"
                   f"lon jerk rms  {A.lon_jerk_rms:4.2f} -> {B.lon_jerk_rms:4.2f} m/s³")
            ax.text(0.015, 0.04, txt, transform=ax.transAxes, fontsize=8.6, family="monospace", color=INK, va="bottom",
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, alpha=0.95), zorder=10)
            sv, sj = fig.add_subplot(g[1]), fig.add_subplot(g[2])
            for p, col in ((il, IL_C), (rl, RL_C)):
                st = tr[p]["sim_states"][i]
                sv.plot(t, st[:, VX], color=col, lw=2)
                sj.plot(t, lon_jerk(st), color=col, lw=1.6)
                pj = pdms_lon_jerk(st)
                sj.plot(t, pj, color=col, lw=2.4, ls=(0, (1, 1.2)))
                assert (np.abs(pj) <= PDMS_LON_JERK_BOUND + 1e-6).all(), (tok, p, "PDMS comfort = 1 but its own lon jerk is out of bound")
            sv.plot(t, tr["human"]["sim_states"][i][:, VX], color=HUMAN_C, lw=1.2, ls=(0, (3, 2)))
            sj.axhspan(-PDMS_LON_JERK_BOUND, PDMS_LON_JERK_BOUND, color="#eeeeea", zorder=0)
            for yb in (-PDMS_LON_JERK_BOUND, PDMS_LON_JERK_BOUND):
                sj.axhline(yb, color=MUTED, lw=0.8, ls="--")
            sj.text(0.99, 0.95, "PDMS lon-jerk bound ±4.13", transform=sj.transAxes, ha="right", va="top", fontsize=7.5, color=MUTED)
            for a_, lab in ((sv, "speed [m/s]"), (sj, "lon. jerk [m/s³]")):
                a_.set_facecolor(BG)
                a_.set_ylabel(lab, color=MUTED, fontsize=8.5)
                a_.tick_params(colors=MUTED, labelsize=8)
                a_.grid(color=GRID, lw=0.6)
                for sp in ("top", "right"):
                    a_.spines[sp].set_visible(False)
            sv.set_xticklabels([])
            sj.set_xlabel("t [s]", color=MUTED, fontsize=8.5)
            rows.append({"pair": f"{il}->{rl}", "token": tok, "family": fam, "pdms_terms_il": term_line(ev[il], tok),
                         "pdms_terms_rl": term_line(ev[rl], tok), "lon_jerk_rms_il": float(A.lon_jerk_rms),
                         "lon_jerk_rms_rl": float(B.lon_jerk_rms), "peak_abs_lon_jerk_rl": float(np.abs(lon_jerk(tr[rl]["sim_states"][i])).max()),
                         "peak_abs_pdms_lon_jerk_rl": float(np.abs(pdms_lon_jerk(tr[rl]["sim_states"][i])).max())})
    h = [plt.Line2D([], [], color=IL_C, lw=3, label="imitation-learned initialisation"),
         plt.Line2D([], [], color=RL_C, lw=3, label="after RL on PDMS"),
         plt.Line2D([], [], color=HUMAN_C, lw=1.4, ls=(0, (3, 2)), label="human (logged)"),
         plt.Line2D([], [], color=MUTED, lw=1.6, label="jerk the ride has (IE lon_jerk_rms)"),
         plt.Line2D([], [], color=MUTED, lw=2.4, ls=(0, (1, 1.2)), label="jerk PDMS computes (one quadratic fit over 4 s)")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=10)
    fig.suptitle("Higher PDMS, its comfort term still 1, a much jerkier ride: each RL planner against its own initialisation",
                 x=0.01, ha="left", fontsize=13, color=INK, y=0.995)
    fig.subplots_adjust(top=0.95, bottom=0.06, left=0.04, right=0.99)
    fig.savefig(OUT / "comfort_cases.png", dpi=140, facecolor=BG)
    plt.close(fig)
    return rows


def main():
    from navsim.common.dataloader import MetricCacheLoader

    OUT.mkdir(parents=True, exist_ok=True)
    tokens, idx, keep, ev, tr, n_excl = load_all()
    vg.G = S  # draw_bev reads the scene context from the store it is pointed at
    vg.MC_PATHS = MetricCacheLoader(vg.METRIC_CACHE).metric_cache_paths
    tags = json.loads((S / "scene_tags.json").read_text())["tags"]
    summary = {"rules": __doc__.split("Case selection")[1].split("Usage")[0].strip(), "n_scenes": len(keep),
               "n_exp1_tokens_excluded": n_excl, "overview": overview(ev, keep), "selection": {}}
    safe, comf = {}, {}
    for il, rl, *_ in PAIRS:
        safe[rl], n_ok, n_rob = select_safety(il, rl, ev, tr, idx, keep, tags)
        comf[rl], n_okc = select_comfort(il, rl, ev, keep, tags)
        summary["selection"][f"{il}->{rl}"] = {"safety_eligible": n_ok, "safety_eligible_robust": n_rob, "comfort_eligible": n_okc}
    summary["safety_cases"] = safety_figure(safe, ev, tr, idx)
    summary["comfort_cases"] = comfort_figure(comf, ev, tr, idx)
    (OUT / "cases.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in ("n_scenes", "overview", "selection")}, indent=1, default=float))
    for r in summary["safety_cases"] + summary["comfort_cases"]:
        print(r["pair"], r["token"], r["family"], "| IL", r["pdms_terms_il"], "| RL", r["pdms_terms_rl"])


if __name__ == "__main__":
    main()
