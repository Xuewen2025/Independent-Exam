"""
case1_navsim/experiments/viz_competence_cases.py

IE v4 Driving Competence, DiffusionDrive -> DDv2 scene by scene: where does "PDMS up, competence down" come from, and
what does it look like?

Per scene (evaluation side of navtest_full_logsplit_v2, Exp 1 scenes and gold scenes excluded so that nothing here can
unblind the rater of sessions 4-6): PDMS of both plans and the competence scene score
gate x (5 S_efficiency + 5 S_safety + 2 S_comfort) / 12 from the frozen exams used by ie_competence.py (safety pair exam
pair__diffusiondrive__diffusiondrive_v2 v1 + IE v7 collision gate, comfort navtest_full_common v1, efficiency
effpair__diffusiondrive__diffusiondrive_v2 v1). The drop is attributed to the goal with the most negative weighted
contribution w_g dS_g / sum(w over the goals defined on the scene).

Figures (L/competence_cases/):
    overview.png   per-scene dPDMS vs dcompetence (2-D histogram + quadrant counts) and the mean goal contributions in
                   the "PDMS up, competence down" quadrant
    cases.png      3 scenes per driving goal that causes drops (efficiency: none after pairing): BEV (both executed plans, human, critical footprint for safety cases),
                   speed profile, and the scene's goal scores and PDMS terms
    cases.json     selection rule, counts, tokens and numbers

Case selection (deterministic): dPDMS >= +5 points with NC, DAC and TTC identical (the gain is ego progress / comfort
only), dcompetence <= -10, no IE collision for DiffusionDrive; per goal, the scenes whose drop is attributed to that
goal, ranked by dcompetence; the 3 most negative per goal.

Usage:
    source case1_navsim/dataset/setup_navsim_env.sh; PYTHONPATH=. python case1_navsim/experiments/viz_competence_cases.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
import case1_navsim.experiments.viz_goodhart_cases as vg  # noqa: E402
from case1_navsim.experiments.ie_competence import CALIBRATION, SPLIT, STORE, comfort_exam, eff_exam  # noqa: E402
from case1_navsim.experiments.ie_mutation_analysis import per_scene  # noqa: E402
from case1_navsim.experiments.ie_v6_pairs import pair_exam  # noqa: E402
from case1_navsim.experiments.viz_goodhart_cases import BG, GRID, INK, MUTED, draw_bev  # noqa: E402
from case1_navsim.experiments.viz_rl_score_vs_capability import (  # noqa: E402
    HUMAN_C, IL_C, PDMS_LON_JERK_BOUND, RL_C, exp1_tokens, human_path, lon_jerk, pdms_lon_jerk)
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402
from independent_examiner.registry import split_tokens  # noqa: E402
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage4_evidence.metrics.common import VX  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402
from independent_examiner.stage8_scoring.competence import PDMS_WEIGHTS, competence_scene_scores, paired_goal_scores, paired_items  # noqa: E402
from independent_examiner.stage8_scoring.robustness import normalized_items  # noqa: E402

A, B = "diffusiondrive", "diffusiondrive_v2"
LABEL = {A: "DiffusionDrive", B: "DDv2 (RL on PDMS)"}
GOALS = ("safety", "efficiency", "comfort")
GOAL_C = {"safety": "#d6453d", "efficiency": "#2a78d6", "comfort": "#e0a500"}
TERMS = ["pdms", "no_collision", "drivable_area_compliance", "time_to_collision", "ego_progress", "comfort"]
OUT = QUALITATIVE_ROOT / "competence_cases"
V3 = RESULTS_ROOT / "goal_exam_full_v3"


def scene_table():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    calib = FrozenCalibration.load(CALIBRATION)
    store = EvidenceStore(STORE, tokens=split_tokens(SPLIT, "evaluation", EvidenceStore(STORE).all_tokens))
    store.gate = None
    tok = store.tokens
    exams = {"safety": pair_exam((A, B))[0], "comfort": comfort_exam(), "efficiency": eff_exam((A, B))[0]}
    rows, gs, cols = {}, {}, {}
    for p in (A, B):
        cols[p] = pd.read_csv(STORE / "collision" / f"{p}.csv").set_index("scene_token").loc[tok, "at_fault_collision"].to_numpy(float)
    gs = {A: {}, B: {}}
    for gl in GOALS:  # as ie_competence.py: only metrics with evidence for both plans
        ia, ib = paired_items(*(normalized_items(store, calib, {"goal": gl, "planner": p, "common_exam": exams[gl]}) for p in (A, B)))
        gs[A][gl], gs[B][gl] = per_scene(ia), per_scene(ib)
    for p in (A, B):
        gs[p]["safety"] = np.where(cols[p] == 1, 0.0, gs[p]["safety"])
    gs[A], gs[B] = paired_goal_scores(gs[A], gs[B])  # ... and only goals with evidence for both plans
    for p in (A, B):
        col, g = cols[p], gs[p]
        terms = pd.read_csv(RESULTS_ROOT / "general_eval_full" / p / "per_scene.csv").set_index("scene_token").loc[tok, TERMS]
        df = pd.DataFrame({f"S_{gl}": g[gl] for gl in GOALS}, index=tok)
        df["collision"] = col
        df["competence"] = competence_scene_scores(g, col)
        for t in TERMS:
            df[t] = terms[t].to_numpy(float)
        df["pdms"] *= 100
        rows[p] = df
    d = rows[A].join(rows[B], lsuffix="_a", rsuffix="_b")
    d["dpdms"] = d.pdms_b - d.pdms_a
    d["dcomp"] = d.competence_b - d.competence_a
    # contribution of each goal to dcompetence, with the PDMS weights renormalised over goals defined on BOTH plans
    w = {g: PDMS_WEIGHTS[g] for g in GOALS}
    ok = {g: np.isfinite(d[f"S_{g}_a"]) & np.isfinite(d[f"S_{g}_b"]) for g in GOALS}
    wsum = sum(ok[g] * w[g] for g in GOALS)
    for g in GOALS:
        d[f"c_{g}"] = np.where(ok[g], w[g] * (d[f"S_{g}_b"] - d[f"S_{g}_a"]), 0.0) / np.where(wsum > 0, wsum, np.nan)
    d["driver"] = d[[f"c_{g}" for g in GOALS]].idxmin(axis=1).str[2:]
    d.loc[(d.collision_b == 1) & (d.collision_a == 0), "driver"] = "safety"  # the collision gate zeroes the whole scene
    d["gate"] = np.where((d.collision_b == 1) & (d.collision_a == 0), "DDv2 collides (IE)", "")
    return d, exams


def style(ax):
    ax.set_facecolor(BG)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def overview(d):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), facecolor=BG, gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    style(ax)
    m = np.isfinite(d.dpdms) & np.isfinite(d.dcomp)
    x, y = d.dpdms[m].clip(-60, 60), d.dcomp[m].clip(-60, 60)
    h = ax.hist2d(x, y, bins=[np.arange(-60, 61, 4), np.arange(-60, 61, 4)], cmap="Greys", norm=matplotlib.colors.LogNorm(), zorder=1)
    plt.colorbar(h[3], ax=ax, pad=0.01).set_label("scenes", color=MUTED, fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(0, color=INK, lw=0.8)
    eps = 1e-6
    q = {"PDMS up, competence down": int(((d.dpdms > eps) & (d.dcomp < -eps)).sum()), "PDMS up, competence up": int(((d.dpdms > eps) & (d.dcomp > eps)).sum()),
         "PDMS down, competence up": int(((d.dpdms < -eps) & (d.dcomp > eps)).sum()), "PDMS down, competence down": int(((d.dpdms < -eps) & (d.dcomp < -eps)).sum())}
    for (k, v), (xx, yy, ha, va) in zip(q.items(), [(0.98, 0.03, "right", "bottom"), (0.98, 0.97, "right", "top"), (0.02, 0.97, "left", "top"), (0.02, 0.03, "left", "bottom")]):
        ax.text(xx, yy, f"{k}\n{v} scenes", transform=ax.transAxes, ha=ha, va=va, fontsize=9.5, color="#a8441a" if k == "PDMS up, competence down" else MUTED,
                weight="bold" if k == "PDMS up, competence down" else "normal")
    ax.set_xlabel("ΔPDMS per scene, DDv2 − DiffusionDrive (points)", color=MUTED, fontsize=9.5)
    ax.set_ylabel("Δcompetence per scene (points)", color=MUTED, fontsize=9.5)
    ax.set_title(f"Scene by scene ({int(m.sum())} evaluation scenes, Exp 1 scenes excluded)", loc="left", fontsize=11, color=INK)

    ax = axes[1]
    style(ax)
    sel = (d.dpdms > eps) & (d.dcomp < -eps)
    contrib = {g: float(d.loc[sel, f"c_{g}"].mean()) for g in GOALS}
    share = d.loc[sel, "driver"].value_counts(normalize=True)
    yy = np.arange(len(GOALS))
    ax.barh(yy, [contrib[g] for g in GOALS], color=[GOAL_C[g] for g in GOALS], height=0.55)
    for i, g in enumerate(GOALS):
        ax.annotate(f"{contrib[g]:+.1f}   (main cause in {share.get(g, 0):.0%} of these scenes)", (contrib[g], i), xytext=(4 if contrib[g] >= 0 else -4, 0),
                    textcoords="offset points", ha="left" if contrib[g] >= 0 else "right", va="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(yy, [g for g in GOALS])
    ax.invert_yaxis()
    lo = min(contrib.values())
    ax.set_xlim(lo * 2.6, max(1.0, max(contrib.values()) * 3))
    ax.set_xlabel("mean contribution to Δcompetence (points)", color=MUTED, fontsize=9.5)
    ax.set_title(f"Where the drop comes from, in the {sel.sum()} 'PDMS up,\ncompetence down' scenes (weights 5 / 5 / 2)", loc="left", fontsize=11, color=INK)
    fig.suptitle("DiffusionDrive → DDv2: higher PDMS, lower independent driving competence", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=3)
    fig.savefig(OUT / "overview.png", dpi=170, facecolor=BG)
    plt.close(fig)
    return {"quadrants": q, "mean_contribution_in_up_down": contrib, "main_cause_share_in_up_down": {g: float(share.get(g, 0)) for g in GOALS}}


def select(d, n=3):
    same = (d.no_collision_a == d.no_collision_b) & (d.drivable_area_compliance_a == d.drivable_area_compliance_b) & \
           (d.time_to_collision_a == d.time_to_collision_b)
    ok = same & (d.dpdms >= 5) & (d.dcomp <= -10) & (d.collision_a == 0)
    out = {}
    for g in GOALS:
        c = d[ok & (d.driver == g)].sort_values("dcomp")
        out[g] = list(c.index[:n])
    return out, int(ok.sum()), {g: int((ok & (d.driver == g)).sum()) for g in GOALS}


def cases(picked, d, tr, idx, ev):
    order = [(g, t) for g in GOALS for t in picked[g]]
    fig = plt.figure(figsize=(17, 6.6 * ((len(order) + 2) // 3)), facecolor=BG)
    outer = fig.add_gridspec((len(order) + 2) // 3, 3, hspace=0.32, wspace=0.14)
    rows = []
    t = np.arange(41) * 0.1
    for k, (g, tok) in enumerate(order):
        i = idx[tok]
        r = d.loc[tok]
        sub = outer[k // 3, k % 3].subgridspec(3, 1, height_ratios=[2.1, 0.9, 1.15], hspace=0.12)
        ax = fig.add_subplot(sub[0])
        draw_bev(ax, i, tok, [A, B], [IL_C, RL_C], [LABEL[A], LABEL[B]], ev, tr, show_footprint=(g == "safety"))
        human_path(ax, i, tr, tr[A]["sim_states"][i, 0, :3])
        cause = g + (" — IE collision gate" if r.gate else "")
        ax.set_title(f"main cause: {cause}  ·  {tok}", loc="left", fontsize=10, color=GOAL_C[g], weight="bold")
        txt = (f"PDMS (official)    {r.pdms_a:5.1f} → {r.pdms_b:5.1f}\n"
               f"  EP               {r.ego_progress_a:.2f} → {r.ego_progress_b:.2f}\n"
               f"  NC DAC TTC C     {r.no_collision_a:.0f} {r.drivable_area_compliance_a:.0f} {r.time_to_collision_a:.0f} {r.comfort_a:.0f}"
               f" → {r.no_collision_b:.0f} {r.drivable_area_compliance_b:.0f} {r.time_to_collision_b:.0f} {r.comfort_b:.0f}\n"
               f"IE competence      {r.competence_a:5.1f} → {r.competence_b:5.1f}")
        ax.text(0.012, 0.03, txt, transform=ax.transAxes, fontsize=8.2, family="monospace", color=INK, va="bottom",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, alpha=0.95), zorder=10)
        sv = fig.add_subplot(sub[1])
        style(sv)
        if g == "comfort":  # the mechanism: longitudinal jerk the ride has (solid) vs what PDMS computes (dotted)
            sv.axhspan(-PDMS_LON_JERK_BOUND, PDMS_LON_JERK_BOUND, color="#eeeeea", zorder=0)
            for p, c in ((A, IL_C), (B, RL_C)):
                st = tr[p]["sim_states"][i]
                sv.plot(t, lon_jerk(st), color=c, lw=1.6)
                sv.plot(t, pdms_lon_jerk(st), color=c, lw=2.2, ls=(0, (1, 1.2)))
            sv.text(0.99, 0.95, "band: PDMS lon-jerk bound ±4.13; dotted: jerk PDMS computes", transform=sv.transAxes, ha="right", va="top", fontsize=7, color=MUTED)
            sv.set_ylabel("lon. jerk [m/s³]", color=MUTED, fontsize=8.5)
        else:
            for p, c in ((A, IL_C), (B, RL_C)):
                sv.plot(t, tr[p]["sim_states"][i][:, VX], color=c, lw=2)
            sv.plot(t, tr["human"]["sim_states"][i][:, VX], color=HUMAN_C, lw=1.2, ls=(0, (3, 2)))
            sv.set_ylabel("speed [m/s]", color=MUTED, fontsize=8.5)
        sv.set_xlabel("t [s]", color=MUTED, fontsize=8, labelpad=1)
        sv.grid(color=GRID, lw=0.6)
        gb = fig.add_subplot(sub[2])
        style(gb)
        # row 0: the IE competence (composite) of the scene; rows 1..3: the goal scores it is composed of
        keys = ["competence"] + [f"S_{gl}" for gl in GOALS]
        yy = np.array([0.0, 1.35, 2.35, 3.35])
        for j, (p, c, off) in enumerate(((A, IL_C, -0.2), (B, RL_C, 0.2))):
            suf = "a" if p == A else "b"
            vals = [r[f"{k_}_{suf}"] for k_ in keys]
            gb.barh(yy + off, np.nan_to_num(vals), height=0.38, color=c, alpha=0.9, ec=[INK, "none", "none", "none"], lw=[1.2, 0, 0, 0])
            for n_, (yv, v) in enumerate(zip(yy + off, vals)):
                gb.text((0 if not np.isfinite(v) else v) + 1.5, yv, "n/a" if not np.isfinite(v) else f"{v:.0f}", va="center",
                        fontsize=8.5 if n_ == 0 else 7.5, color=INK, weight="bold" if n_ == 0 else "normal")
        gb.axhline(0.68, color=GRID, lw=1.0)
        gb.set_yticks(yy, ["IE competence"] + [f"  {gl} ×{PDMS_WEIGHTS[gl]:.0f}" for gl in GOALS], fontsize=8)
        gb.get_yticklabels()[0].set_fontweight("bold")
        gb.invert_yaxis()
        gb.set_xlim(0, 112)
        gb.set_xlabel("IE score on this scene (0–100, higher = better)", color=MUTED, fontsize=8, labelpad=1)
        rows.append({"goal": g, "token": tok, "gate": r.gate, **{c: (None if not np.isfinite(r[c]) else float(r[c])) for c in d.columns if c not in ("driver", "gate")}})
    h = [plt.Line2D([], [], color=IL_C, lw=3, label=f"{LABEL[A]} (before RL)"), plt.Line2D([], [], color=RL_C, lw=3, label=LABEL[B]),
         plt.Line2D([], [], color=HUMAN_C, lw=1.4, ls=(0, (3, 2)), label="human driver (logged)"),
         matplotlib.patches.Patch(fc="white", ec=INK, label="ego at t = 0 (both plans start here)"),
         matplotlib.patches.Patch(fc=vg.AGENT_C, label="other road users at t = 0"),
         matplotlib.patches.Patch(fc="#9a9a96", ec="#9a9a96", alpha=0.6, label="[safety] ego at its most critical moment"),
         matplotlib.patches.Patch(fc="#9a9a96", ec="#9a9a96", alpha=0.22, label="[safety] distance ego needs to stop if the car ahead brakes hard"),
         matplotlib.patches.Patch(fc=vg.LEAD_C, ec="#9a9a96", ls="--", label="[safety] that car at the same moment"),
         plt.Line2D([], [], color=MUTED, lw=1.6, label="[comfort] jerk the ride has (IE)"),
         plt.Line2D([], [], color=MUTED, lw=2.2, ls=(0, (1, 1.2)), label="[comfort] jerk PDMS computes"),
         matplotlib.patches.Patch(fc="#eeeeea", ec="none", label="[comfort] PDMS passes comfort inside ±4.13")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=9.5)
    fig.text(0.01, 0.062, "Each case, top to bottom:  (1) bird's-eye view of the 4 s each plan actually drove, with PDMS terms and IE competence;\n"
             "(2) speed (safety cases) or longitudinal jerk (comfort cases) over time;\n(3) IE score on this scene: IE competence (bold, the composite) and the driving-goal scores it is made of "
             "(0–100, higher = better; ×weight as in PDMS; n/a = the goal has no exam question on this scene and is left out).",
             fontsize=9, color=MUTED)
    fig.suptitle("DiffusionDrive → DDv2: PDMS goes up (through ego progress), IE driving competence goes down",
                 x=0.01, ha="left", fontsize=13.5, color=INK, y=0.995)
    fig.subplots_adjust(top=0.95, bottom=0.14, left=0.075, right=0.99)
    fig.savefig(OUT / "cases.png", dpi=140, facecolor=BG)
    plt.close(fig)
    return rows


def main():
    from navsim.common.dataloader import MetricCacheLoader

    OUT.mkdir(parents=True, exist_ok=True)
    d, exams = scene_table()
    excl = exp1_tokens()
    d = d[~d.index.isin(excl)]
    summary = {"rules": __doc__.split("Case selection")[1].split("Usage")[0].strip(), "n_scenes": len(d), "n_exp1_excluded": len(excl),
               "exams": {g: [(s["metric"], s["facet"]) for s in exams[g]] for g in GOALS},
               "mean": {"dpdms": float(d.dpdms.mean()), "dcompetence": float(d.dcomp.mean())}}
    summary["overview"] = overview(d)
    picked, n_ok, per_goal = select(d)
    summary["eligible"] = {"total": n_ok, "by_main_cause": per_goal}
    with np.load(V3 / "inputs" / "trajectories" / f"{A}.npz") as z:
        tokens = list(z["tokens"])
    idx = {t: i for i, t in enumerate(tokens)}
    tr = {}
    for p in (A, B, "human"):
        with np.load(V3 / "inputs" / "trajectories" / f"{p}.npz") as z:
            assert list(z["tokens"]) == tokens
            tr[p] = {k: z[k] for k in ("tokens", "raw_poses", "sim_states", "pdms")}
    ev = {p: pd.read_csv(V3 / "evidence" / f"{p}.csv").set_index("scene_token") for p in (A, B)}
    vg.G = V3
    vg.MC_PATHS = MetricCacheLoader(vg.METRIC_CACHE).metric_cache_paths
    summary["cases"] = cases(picked, d, tr, idx, ev)
    (OUT / "cases.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: summary[k] for k in ("n_scenes", "mean", "overview", "eligible")}, indent=1))
    for r in summary["cases"]:
        print(r["goal"], r["token"], f"PDMS {r['pdms_a']:.1f}->{r['pdms_b']:.1f}  comp {r['competence_a']:.1f}->{r['competence_b']:.1f}  "
              + "  ".join(f"{g} {r[f'S_{g}_a']}->{r[f'S_{g}_b']}" for g in GOALS))


if __name__ == "__main__":
    main()
