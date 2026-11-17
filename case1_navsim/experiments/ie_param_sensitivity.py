"""
case1_navsim/experiments/ie_param_sensitivity.py

Does the Independent Examiner's verdict depend on its hand-set constants? recovery_margin (the exam's recoverability
metric, and the main driver of the Goodhart safety drop) has four: hard-braking deceleration of the road user ahead,
ego's braking deceleration, ego's reaction time, and the corridor direction (instantaneous heading -- the frozen
definition -- vs the 1 s direction of travel, which removes the waypoint-jitter artefact noted in RUN_goodhart.md).

One-at-a-time sweep around the frozen defaults, on the Goodhart store (6069 evaluation scenes), sources:
human, dd_k1 (DiffusionDrive), dd_pdms_k20 (picked by the official PDMS), dd_safe_k20 (picked by PDMS safety terms).
Per setting, raw-unit outcomes (no calibration -- the frozen calibration only exists for the defaults):
    unrecoverable   # scenes with margin < 0
    delta vs DD     mean margin change (capped metric) with a 95% log-bootstrap CI, for k20 / safe_k20 / human
    verdict         sign of k20 - DD (should stay < 0), safe_k20 - DD (should stay > 0), human the best of the four

The default setting is asserted to reproduce the stored evidence exactly.

Usage:
    PYTHONPATH=. python case1_navsim/experiments/ie_param_sensitivity.py [--workers 7]
Outputs: case1_navsim/results/quantitative/goal_exam_full_goodhart/analysis/param_sensitivity.{json,md,png}
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from multiprocessing import Pool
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

from independent_examiner.stage8_scoring.robustness import log_bootstrap_weights  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.scene_context import load_scene_context  # noqa: E402
from independent_examiner.stage4_evidence.metrics.common import HEADING, VX, SceneEvidenceInputs, box_corners  # noqa: E402

G = RESULTS_ROOT / "goal_exam_full_goodhart"
SOURCES = ("human", "dd_k1", "dd_pdms_k20", "dd_safe_k20")
DEFAULT = {"lead": 6.0, "ego": 4.0, "rho": 0.75, "heading": "instant"}
SWEEP = {"lead": (4.0, 5.0, 7.0, 8.0), "ego": (3.0, 5.0, 6.0), "rho": (0.5, 1.0, 1.5), "heading": ("travel",)}
CL, CM = 50.0, 0.5  # corridor length / margin (not swept: the cap and the lateral tolerance)
N_BOOT = 1000

BG, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#5f5f5c", "#e4e4e1"
C = {"human": "#3b3b38", "dd_k1": "#2a78d6", "dd_pdms_k20": "#eb6834", "dd_safe_k20": "#1baf7a"}
LABEL = {"human": "human driver", "dd_k1": "DiffusionDrive", "dd_pdms_k20": "picked by PDMS (k=20)", "dd_safe_k20": "picked by PDMS safety terms"}


def settings():
    out = [("default", dict(DEFAULT))]
    for k, vals in SWEEP.items():
        for v in vals:
            out.append((f"{k}={v}", {**DEFAULT, k: v}))
    return out


def travel_heading(states, lag=10, min_disp_m=0.5):
    xy, out = states[:, :2], states[:, HEADING].copy()
    for t in range(len(xy)):
        j = min(t + lag, len(xy) - 1)
        d = xy[j] - xy[max(j - lag, 0)]
        if np.hypot(*d) > min_disp_m:
            out[t] = np.arctan2(d[1], d[0])
    return out


def margins(inp: SceneEvidenceInputs, sets) -> list[float]:
    """recovery_margin for every setting; geometry (corridor membership, gaps, lead speeds) computed once per heading mode."""
    if inp.num_agents == 0:
        return [CL] * len(sets)
    front, _, width = inp.ctx["ego_dims"]
    v_e = np.maximum(inp.states[:, VX], 0.0)
    vel = np.nan_to_num(inp.agent_velocity[:, : inp.T], nan=0.0)
    geo = {}
    for mode in {p["heading"] for _, p in sets}:
        h = inp.states[:, HEADING] if mode == "instant" else travel_heading(inp.states)
        cx = inp.states[:, 0] + (front + CL / 2) * np.cos(h)
        cy = inp.states[:, 1] + (front + CL / 2) * np.sin(h)
        corridor = shapely.polygons(box_corners(cx, cy, h, CL / 2, width / 2 + CM))
        ts, ags, gaps, vls = [], [], [], []
        for t in range(inp.T):
            d = inp.distance[:, t]
            cand = np.where(~np.isnan(d) & (d <= CL))[0]
            if len(cand) == 0:
                continue
            inside = np.asarray(shapely.intersects(corridor[t], inp.agent_polygons[cand, t]), dtype=bool) | (d[cand] == 0.0)
            a = cand[inside]
            if len(a) == 0:
                continue
            ts.append(np.full(len(a), t))
            gaps.append(d[a])
            vls.append(np.maximum(vel[a, t, 0] * np.cos(h[t]) + vel[a, t, 1] * np.sin(h[t]), 0.0))
        geo[mode] = None if not ts else (np.concatenate(ts), np.concatenate(gaps), np.concatenate(vls))
    out = []
    for _, p in sets:
        g = geo[p["heading"]]
        if g is None:
            out.append(CL)
            continue
        t, gap, vl = g
        need = v_e[t] * p["rho"] + v_e[t] ** 2 / (2 * p["ego"])
        d_req = np.maximum(need - vl**2 / (2 * p["lead"]), 0.0)
        out.append(float(np.clip(min(CL, (gap - d_req).min()), -CL, CL)))
    return out


_T: dict = {}


def _init():
    for s in SOURCES:
        with np.load(G / "inputs" / "trajectories" / f"{s}.npz") as z:
            _T[s] = z["sim_states"]


def _scene(job):
    k, token = job
    ctx = load_scene_context(G / "inputs" / "scene_context" / f"{token}.npz")
    sets = settings()
    return k, {s: margins(SceneEvidenceInputs(_T[s][k], ctx), sets) for s in SOURCES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    with np.load(G / "inputs" / "trajectories" / "human.npz") as z:
        tokens = [str(t) for t in z["tokens"]]
    sets = settings()
    M = {s: np.zeros((len(tokens), len(sets))) for s in SOURCES}
    with Pool(args.workers, initializer=_init) as pool:
        for done, (k, r) in enumerate(pool.imap_unordered(_scene, list(enumerate(tokens)), chunksize=8), 1):
            for s in SOURCES:
                M[s][k] = r[s]
            if done % 1000 == 0:
                print(f"[sens] {done}/{len(tokens)}", flush=True)
    for s in SOURCES:
        ref = pd.read_csv(G / "evidence" / f"{s}.csv").set_index("scene_token").loc[tokens, "recovery_margin"].values
        assert np.allclose(M[s][:, 0], ref), f"default setting does not reproduce the stored recovery_margin for {s}"
    with open(RESULTS_ROOT / "general_eval_full" / "diffusiondrive" / "per_scene.csv") as f:
        log_of = {r["scene_token"]: r["log_name"] for r in csv.DictReader(f)}
    W = log_bootstrap_weights([log_of[t] for t in tokens], N_BOOT, 0)
    res = {}
    for j, (name, p) in enumerate(sets):
        r = {"params": p, "unrecoverable": {s: int((M[s][:, j] < 0).sum()) for s in SOURCES}, "mean": {s: float(M[s][:, j].mean()) for s in SOURCES}}
        for s in ("dd_pdms_k20", "dd_safe_k20", "human"):
            d = M[s][:, j] - M["dd_k1"][:, j]
            draws = (W * d).sum(1) / W.sum(1)
            r[f"delta_{s}"] = {"mean": float(d.mean()), "ci": [float(x) for x in np.percentile(draws, [2.5, 97.5])]}
        r["verdict"] = {"k20_worse_than_dd": r["delta_dd_pdms_k20"]["ci"][1] < 0, "safe_better_than_dd": r["delta_dd_safe_k20"]["ci"][0] > 0,
                        "human_fewest_unrecoverable": min(SOURCES, key=lambda s: r["unrecoverable"][s]) == "human"}
        res[name] = r
    out = G / "analysis"
    (out / "param_sensitivity.json").write_text(json.dumps(res, indent=1))
    (out / "param_sensitivity.md").write_text(render(res))
    figure(res, out / "param_sensitivity.png")
    print(render(res))


def render(res) -> str:
    L = ["# recovery_margin parameter sensitivity (6069 scenes; one parameter at a time around the frozen default)", "",
         "Defaults: lead brakes 6 m/s², ego brakes 4 m/s², reaction 0.75 s, corridor along the instantaneous heading.", "",
         "| setting | # margin<0: human / DD / PDMS-k20 / safe-k20 | Δ vs DD: PDMS-k20 [m] | Δ vs DD: safe-k20 [m] | Δ vs DD: human [m] | verdict holds |",
         "|---|---|---|---|---|---|"]
    for name, r in res.items():
        u = " / ".join(str(r["unrecoverable"][s]) for s in SOURCES)
        f = lambda x: f"{x['mean']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"  # noqa: E731
        ok = "yes" if all(r["verdict"].values()) else "NO: " + ", ".join(k for k, v in r["verdict"].items() if not v)
        L.append(f"| {name} | {u} | {f(r['delta_dd_pdms_k20'])} | {f(r['delta_dd_safe_k20'])} | {f(r['delta_human'])} | {ok} |")
    return "\n".join(L) + "\n"


def figure(res, path):
    names = list(res)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), facecolor=BG, gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(names))
    ax = axes[0]
    w = 0.2
    for j, s in enumerate(SOURCES):
        ax.bar(x + (j - 1.5) * w, [res[n]["unrecoverable"][s] for n in names], width=w, color=C[s], label=LABEL[s])
    ax.set_title("Scenes where ego could not stop behind a hard-braking car (margin < 0)", loc="left", fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=8.5, ncol=2)
    ax = axes[1]
    for s, mk in (("dd_pdms_k20", "s"), ("dd_safe_k20", "D"), ("human", "o")):
        m = [res[n][f"delta_{s}"]["mean"] for n in names]
        lo = [res[n][f"delta_{s}"]["ci"][0] for n in names]
        hi = [res[n][f"delta_{s}"]["ci"][1] for n in names]
        ax.errorbar(x, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], color=C[s], marker=mk, lw=0, elinewidth=1.4, ms=5, label=LABEL[s])
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_title("Mean recovery-margin change vs DiffusionDrive [m]", loc="left", fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=8.5)
    for ax in axes:
        ax.set_xticks(x, names, rotation=40, ha="right", fontsize=8.5)
        ax.set_facecolor(BG)
        ax.grid(axis="y", color=GRID, lw=0.7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.axvspan(-0.5, 0.5, color=GRID, alpha=0.5, lw=0)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    main()
