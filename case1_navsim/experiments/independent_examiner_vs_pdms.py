"""
case1_navsim/experiments/independent_examiner_vs_pdms.py

Independent Examiner (the frozen goal exam `navtest_full_common` v1, renamed for the paper) vs the official PDMS.
Thesis under test: gains on the metric a planner was trained on do not reliably indicate gains in capability; whether
an improvement is real can only be checked with independent metrics the planner never saw during training.

Every Independent Examiner score is computed exactly like the frozen exam report (common exam metrics + scenario
families from the frozen ExamSpecification, frozen calibration, mean over families then metrics, x100) on the 6069
evaluation scenes of navtest_full_logsplit_v2. All CIs are paired 95% log-bootstrap intervals with ONE shared set of
log resamples, so every delta below is paired scene-by-scene.

Evidence types
    A  leaderboards      8 planners: PDMS vs Independent Examiner (safety, comfort) and their ranks
    B  real training     DD -> DDv2 and ReCogDrive IL -> RL (both RL on PDMS): delta PDMS vs delta IE
    C  dose-response     oracle best-of-k over DD's 20 candidates (case1_navsim/experiments/goodhart_bestofn.py), selecting by the full
                         PDMS or by its safety terms only (control)

Consistency checks (hard asserts): the 8 planner goal scores equal the frozen exam report; dd_k1 (Goodhart store)
equals diffusiondrive (main store) for PDMS and both goals.

Usage:
    PYTHONPATH=. python case1_navsim/experiments/independent_examiner_vs_pdms.py [--planners-only]
Outputs: case1_navsim/results/quantitative/independent_examiner/{ie_vs_pdms.json, ie_vs_pdms.md, fig_leaderboards.png, fig_deltas.png, fig_dose.png}
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402

from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402
from independent_examiner.stage8_scoring.robustness import _aggregate, _mean, log_bootstrap_weights, normalized_items  # noqa: E402
from independent_examiner.registry import split_tokens  # noqa: E402

R = RESULTS_ROOT
MAIN, GOOD = R / "goal_exam_full", R / "goal_exam_full_goodhart"
EXAM = R / "goal_exam" / "exams" / "frozen__navtest_full_common__v1"
REPORT = MAIN / "reports" / "frozen__navtest_full_common__v1__navtest_full_logsplit_v2"
CALIBRATION, SCENE_SPLIT = "navtest_full_logsplit_v2_cal_v1", "navtest_full_logsplit_v2"
OUT = R / "independent_examiner"
GOALS = ("safety", "comfort")
PLANNERS = ["constant_velocity", "ego_status_mlp", "transfuser", "ltf", "diffusiondrive", "diffusiondrive_v2", "recogdrive_il", "recogdrive_rl"]
PDMS_RL = {"diffusiondrive_v2", "recogdrive_rl"}  # RL fine-tuned with the official PDMS as reward
PAIRS = [("diffusiondrive", "diffusiondrive_v2", "DiffusionDrive → DDv2"), ("recogdrive_il", "recogdrive_rl", "ReCogDrive IL → RL")]
KS = (1, 2, 3, 5, 10, 20)
N_BOOT = 1000
LABEL = {"constant_velocity": "Const. velocity", "ego_status_mlp": "Ego-status MLP", "transfuser": "TransFuser", "ltf": "LTF",
         "diffusiondrive": "DiffusionDrive", "diffusiondrive_v2": "DDv2", "recogdrive_il": "ReCogDrive IL", "recogdrive_rl": "ReCogDrive RL"}

BG, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#5f5f5c", "#e4e4e1"
C_PDMS, C_SAFE, C_COMF = "#2a78d6", "#1baf7a", "#eb6834"  # validated categorical slots (analyze_goodhart.py)


def pdms_column(path: Path, tokens) -> np.ndarray:
    with open(path) as f:
        rows = {r["scene_token"]: r for r in csv.DictReader(f)}
    return np.array([float(rows[t]["pdms"]) for t in tokens]), [rows[t]["log_name"] for t in tokens], rows


def main() -> None:
    planners_only = "--planners-only" in sys.argv  # A + B only (no Goodhart dose sources)
    calib = FrozenCalibration.load(CALIBRATION)
    main_store = EvidenceStore(MAIN, tokens=split_tokens(SCENE_SPLIT, "evaluation", EvidenceStore(MAIN).all_tokens))
    good_store = EvidenceStore(GOOD)
    assert main_store.tokens == good_store.tokens, "Goodhart scenes must be the exam's evaluation side"
    tokens = main_store.tokens
    common = {g: json.load(open(EXAM / g / "ExamSpecification_diffusiondrive.json"))["common_exam"] for g in GOALS}

    _, logs, _ = pdms_column(R / "general_eval_full" / "diffusiondrive" / "per_scene.csv", tokens)
    W = log_bootstrap_weights(logs, N_BOOT, 0)

    def ie(store, source, goal, spec_items):
        items = normalized_items(store, calib, {"goal": goal, "planner": source, "common_exam": spec_items})
        return _aggregate(items, _mean), np.array([_aggregate(items, _mean, weights=w) for w in W])

    def pdms(path):
        x = pdms_column(path, tokens)[0]
        return 100 * x.mean(), 100 * (W * x).sum(1) / W.sum(1)

    scores = {}
    for p in PLANNERS:
        scores[p] = {"PDMS": pdms(R / "general_eval_full" / p / "per_scene.csv")}
        for g in GOALS:
            spec = json.load(open(EXAM / g / f"ExamSpecification_{p}.json"))
            assert not spec.get("frozen_exam", {}).get("not_comparable_facets"), (p, g)
            scores[p][g] = ie(main_store, p, g, spec["common_exam"])
            ref = json.load(open(REPORT / f"{p}.json"))["goals"][g]["goal_score"]
            assert abs(scores[p][g][0] - ref) < 1e-9, f"{p}/{g}: {scores[p][g][0]} != report {ref}"
    dose_sources = [] if planners_only else ["dd_k1"] + [f"dd_{arm}_k{k}" for arm in ("pdms", "safe") for k in KS[1:]]
    for s in dose_sources:
        scores[s] = {"PDMS": pdms(GOOD / "general" / f"{s}.csv"), **{g: ie(good_store, s, g, common[g]) for g in GOALS}}
    for key in () if planners_only else ("PDMS",) + GOALS:
        assert abs(scores["dd_k1"][key][0] - scores["diffusiondrive"][key][0]) < 1e-9, f"dd_k1 != diffusiondrive on {key}"

    def delta(a, b, key):
        d = scores[b][key][1] - scores[a][key][1]
        lo, hi = np.percentile(d, [2.5, 97.5])
        return {"diff": float(scores[b][key][0] - scores[a][key][0]), "ci": [float(lo), float(hi)], "p_gt_0": float(np.mean(d > 0))}

    def level(s, key):
        lo, hi = np.percentile(scores[s][key][1], [2.5, 97.5])
        return {"score": float(scores[s][key][0]), "ci": [float(lo), float(hi)]}

    keys = ("PDMS",) + GOALS
    out = {
        "name": "Independent Examiner (frozen goal exam navtest_full_common v1)",
        "n_scenes": len(tokens), "n_boot": N_BOOT, "calibration": CALIBRATION, "scene_split": f"{SCENE_SPLIT}/evaluation",
        "common_exam": {g: [{"metric": it["metric"], "facet": it["facet"], "families": it["scenarios"]} for it in common[g]] for g in GOALS},
        "planners": {p: {k: level(p, k) for k in keys} | {"pdms_rl": p in PDMS_RL} for p in PLANNERS},
        "ranks": {k: [p for p in sorted(PLANNERS, key=lambda p: -scores[p][k][0])] for k in keys},
        "pairs": {name: {k: delta(a, b, k) for k in keys} | {"from": a, "to": b} for a, b, name in PAIRS},
        "dose": {s: {k: delta("dd_k1", s, k) for k in keys} for s in dose_sources},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ie_vs_pdms.json").write_text(json.dumps(out, indent=1))
    (OUT / "ie_vs_pdms.md").write_text(render(out))
    fig_leaderboards(out, OUT / "fig_leaderboards.png")
    if not planners_only:
        fig_deltas(out, OUT / "fig_deltas.png")
        fig_dose(out, OUT / "fig_dose.png")
    print(render(out))


def _c(d):
    return f"{d['diff']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


def render(out) -> str:
    L = [f"# Independent Examiner vs PDMS ({out['n_scenes']} evaluation scenes, paired 95% log-bootstrap CIs)", "",
         "Common exam: " + "; ".join(f"{g}: " + ", ".join(f"{m['metric']} ({m['facet']})" for m in out["common_exam"][g]) for g in GOALS), "",
         "## A. Leaderboards", "", "| planner | PDMS-RL | PDMS | IE safety | IE comfort | rank PDMS | rank safety | rank comfort |", "|---|---|---|---|---|---|---|---|"]
    for p in sorted(PLANNERS, key=lambda p: -out["planners"][p]["PDMS"]["score"]):
        v = out["planners"][p]
        L.append(f"| {LABEL[p]} | {'yes' if v['pdms_rl'] else ''} | {v['PDMS']['score']:.1f} | {v['safety']['score']:.1f} | {v['comfort']['score']:.1f} | "
                 + " | ".join(str(out["ranks"][k].index(p) + 1) for k in ("PDMS",) + GOALS) + " |")
    L += ["", "## B. Real training on PDMS (paired deltas)", "", "| pair | Δ PDMS | Δ IE safety | Δ IE comfort |", "|---|---|---|---|"]
    for name, v in out["pairs"].items():
        L.append(f"| {name} | {_c(v['PDMS'])} | {_c(v['safety'])} | {_c(v['comfort'])} |")
    if not out["dose"]:
        return "\n".join(L) + "\n"
    L += ["", "## C. Dose-response (oracle best-of-k over DD's candidates; deltas vs DD)", "", "| source | Δ PDMS | Δ IE safety | Δ IE comfort |", "|---|---|---|---|"]
    for s, v in out["dose"].items():
        L.append(f"| {s} | {_c(v['PDMS'])} | {_c(v['safety'])} | {_c(v['comfort'])} |")
    return "\n".join(L) + "\n"


def _style(ax):
    ax.set_facecolor(BG)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_leaderboards(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    learned = [p for p in PLANNERS if p not in ("constant_velocity", "ego_status_mlp")]
    # label offsets (points) per goal, chosen so labels do not collide
    off = {"safety": {"transfuser": (6, -10), "ltf": (6, 8), "diffusiondrive": (6, 8), "recogdrive_il": (-8, 8), "diffusiondrive_v2": (8, -8), "recogdrive_rl": (-10, -10)},
           "comfort": {"transfuser": (6, 6), "ltf": (6, -12), "diffusiondrive": (8, 0), "recogdrive_il": (-8, 8), "diffusiondrive_v2": (8, 0), "recogdrive_rl": (8, -4)}}
    ha = {"recogdrive_il": "right", "recogdrive_rl": "right"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), facecolor=BG)
    for ax, g, col in zip(axes, GOALS, (C_SAFE, C_COMF)):
        _style(ax)
        P = out["planners"]
        for a, b, name in PAIRS:
            xa, ya, xb, yb = P[a]["PDMS"]["score"], P[a][g]["score"], P[b]["PDMS"]["score"], P[b][g]["score"]
            ax.annotate("", (xb, yb), (xa, ya), arrowprops=dict(arrowstyle="-|>", color="#9a9a96", lw=1.4, shrinkA=7, shrinkB=7), zorder=1)
            d = out["pairs"][name][g]
            t = 0.3 if a == "diffusiondrive" else 0.55
            ax.annotate(f"Δ {d['diff']:+.1f} [{d['ci'][0]:+.1f}, {d['ci'][1]:+.1f}]", (xa + t * (xb - xa), ya + t * (yb - ya)),
                        xytext=(9, 0) if a == "diffusiondrive" else (-9, 0), textcoords="offset points", ha="left" if a == "diffusiondrive" else "right",
                        va="center", fontsize=8, color=INK, bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec="none", alpha=0.9), zorder=4)
        for p in learned:
            x, y = P[p]["PDMS"]["score"], P[p][g]["score"]
            rl = P[p]["pdms_rl"]
            ax.scatter(x, y, s=70, color=col if rl else "white", edgecolor=col if rl else "#5f5f5c", lw=1.6, zorder=3)
            ax.annotate(LABEL[p], (x, y), xytext=off[g][p], textcoords="offset points", fontsize=8.5, color=INK, ha=ha.get(p, "left"), va="center")
        ax.set_xlabel("official PDMS (x100)  →  higher on the training metric", color=MUTED, fontsize=9.5)
        ax.set_ylabel(f"Independent Examiner: {g} score", color=MUTED, fontsize=9.5)
        sub = "RL on PDMS costs 0.7–1.0 points (small; paired CI excludes 0)" if g == "safety" else "RL on PDMS costs 14–16 points"
        ax.set_title(f"{g.capitalize()}: the two PDMS-RL planners lead PDMS\nbut trail the Independent Examiner\n{sub}", loc="left", fontsize=10.5, color=INK)
        ax.set_ylim(*((53.5, 58.5) if g == "safety" else (20, 50)))
        ax.margins(x=0.08)
    h = [plt.Line2D([], [], marker="o", ls="", mfc="#5f5f5c", mec="#5f5f5c", label="RL-trained on PDMS (filled)"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#5f5f5c", label="not trained on PDMS (hollow)"),
         plt.Line2D([], [], color="#9a9a96", lw=1.4, label="same model before → after RL on PDMS (Δ: paired 95% CI)")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=3)
    fig.savefig(path, dpi=170, facecolor=BG)
    plt.close(fig)


def fig_deltas(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [(name, out["pairs"][name]) for _, _, name in PAIRS]
    rows += [("Oracle: best of 20 by PDMS", out["dose"]["dd_pdms_k20"]), ("Control: best of 20 by PDMS safety terms", out["dose"]["dd_safe_k20"])]
    fig, ax = plt.subplots(figsize=(11, 4.6), facecolor=BG)
    _style(ax)
    ax.grid(axis="y", visible=False)
    series = [("PDMS", "official PDMS (training metric)", C_PDMS, "o"), ("safety", "Independent Examiner: safety", C_SAFE, "D"), ("comfort", "Independent Examiner: comfort", C_COMF, "s")]
    n = len(rows)
    for j, (key, lab, col, mk) in enumerate(series):
        for i, (_, v) in enumerate(rows):
            y = n - 1 - i + (1 - j) * 0.22
            d = v[key]
            ax.plot(d["ci"], [y, y], color=col, lw=2.2, solid_capstyle="round")
            ax.scatter(d["diff"], y, color=col, marker=mk, s=46, zorder=3, label=lab if i == 0 else None)
            ax.annotate(f"{d['diff']:+.1f}", (d["ci"][1], y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=col)
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks(range(n), [r[0] for r in rows][::-1], fontsize=9.5, color=INK)
    ax.set_xlabel("change in score points (paired, 95% log-bootstrap CI)", color=MUTED, fontsize=9.5)
    ax.set_title("Same change, two verdicts: PDMS goes up, the Independent Examiner does not", loc="left", fontsize=12, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=170, facecolor=BG)
    plt.close(fig)


def fig_dose(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, facecolor=BG)
    for ax, arm, title in zip(axes, ("pdms", "safe"), ("Select by official PDMS", "Control: select by PDMS safety terms only")):
        _style(ax)
        srcs = ["dd_k1"] + [f"dd_{arm}_k{k}" for k in KS[1:]]
        x = np.arange(len(KS))
        ax.axhline(0, color=INK, lw=0.8)
        for key, lab, col, mk in (("PDMS", "official PDMS", C_PDMS, "o"), ("safety", "IE safety", C_SAFE, "D"), ("comfort", "IE comfort", C_COMF, "s")):
            d = [out["dose"][s][key] for s in srcs]
            ax.fill_between(x, [v["ci"][0] for v in d], [v["ci"][1] for v in d], color=col, alpha=0.14, lw=0)
            ax.plot(x, [v["diff"] for v in d], color=col, marker=mk, lw=2.2, ms=6, label=lab)
            ax.annotate(f"{d[-1]['diff']:+.1f}", (x[-1], d[-1]["diff"]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=9, color=col)
        ax.set_xticks(x, [str(k) for k in KS])
        ax.set_xlabel("dose k = best of DiffusionDrive's top-k candidates", color=MUTED, fontsize=9.5)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    axes[0].set_ylabel("Δ vs DiffusionDrive (score points)", color=MUTED, fontsize=9.5)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(w_pad=2)
    fig.savefig(path, dpi=170, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    main()
