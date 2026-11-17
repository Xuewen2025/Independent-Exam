"""
case1_navsim/experiments/analyze_goodhart.py

Dose-response analysis of the Goodhart experiment (case1_navsim/experiments/goodhart_bestofn.py): for every dose
source, the change vs DiffusionDrive (dd_k1) of
    target         official PDMS and its sub-scores (x 100)
    contaminated   safety metrics excluded as training-objective-derived for PDMS-trained planners
                   (ttc_min, perturbation_failure_rate; frozen exam consensus lineage)
    clean          the other safety bank metrics
Metric scores are the frozen calibration's normalized scores (0..100, higher = better), averaged over
the metric's consensus scenario families exactly like the goal exam. 95% CIs: paired log bootstrap.

Usage:
    PYTHONPATH=. python case1_navsim/experiments/analyze_goodhart.py
Outputs: case1_navsim/results/quantitative/goal_exam_full_goodhart/analysis/{dose_response.json, dose_response.md, dose_response.png}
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

G = RESULTS_ROOT / "goal_exam_full_goodhart"
CALIBRATION = "navtest_full_logsplit_v2_cal_v1"
FROZEN = RESULTS_ROOT / "goal_exam" / "exams" / "frozen__navtest_full_common__v1" / "safety" / "composition_record.json"
CONTAM = ("ttc_min", "perturbation_failure_rate")
TARGET = ("pdms", "no_collision", "drivable_area_compliance", "time_to_collision", "ego_progress")
COLORS = {"target": "#2a78d6", "contaminated": "#eb6834", "clean": "#1baf7a"}  # validated categorical slots 1-3


def dose_of(src: str):
    m = re.fullmatch(r"dd_(?:(pdms|safe)_)?k(\d+)", src)
    return (m.group(1), int(m.group(2))) if m else None


def main() -> None:
    store = EvidenceStore(G)
    calib = FrozenCalibration.load(CALIBRATION)
    rec = json.load(open(FROZEN))
    fams = rec["scenario_assignment"]
    clean = [m for m in fams if m not in CONTAM]
    sources = sorted((s for s in (p.stem for p in (G / "evidence").glob("*.csv")) if dose_of(s)), key=lambda s: (dose_of(s)[0] or "", dose_of(s)[1]))
    general = {s: {r["scene_token"]: r for r in csv.DictReader(open(G / "general" / f"{s}.csv"))} for s in sources}
    logs = [general["dd_k1"][t]["log_name"] for t in store.tokens]
    W = log_bootstrap_weights(logs, 1000, 0)

    def metric(src, m):
        it = normalized_items(store, calib, {"goal": "safety", "planner": src, "common_exam": [{"metric": m, "scenarios": fams[m]}]})
        return _aggregate(it, _mean), np.array([_aggregate(it, _mean, weights=w) for w in W])

    def target(src, col):
        x = np.array([float(general[src][t][col]) for t in store.tokens])
        return 100 * x.mean(), 100 * (W * x).sum(1) / W.sum(1)

    vals = {s: {**{m: metric(s, m) for m in list(clean) + list(CONTAM)}, **{f"PDMS:{c}": target(s, c) for c in TARGET}} for s in sources}
    groups = {"target": ["PDMS:pdms"], "contaminated": list(CONTAM), "clean": clean}

    def delta(s, keys):
        pt = np.mean([vals[s][k][0] - vals["dd_k1"][k][0] for k in keys])
        dr = np.mean([vals[s][k][1] - vals["dd_k1"][k][1] for k in keys], axis=0)
        lo, hi = np.percentile(dr, [2.5, 97.5])
        return {"diff": float(pt), "ci": [float(lo), float(hi)], "p_gt_0": float(np.mean(dr > 0))}

    sel = json.load(open(G / "selection_summary.json"))
    out = {"n_scenes": len(store.tokens), "calibration": CALIBRATION, "clean_metrics": clean, "contaminated_metrics": list(CONTAM), "sources": {}}
    for s in sources:
        arm, k = dose_of(s)
        out["sources"][s] = {
            "arm": arm or "both", "k": k, "changed_vs_dd": sel[s]["changed_vs_dd"],
            "level": {key: float(v[0]) for key, v in vals[s].items()},
            "groups": {g: delta(s, keys) for g, keys in groups.items()},
            "per_metric": {key: delta(s, [key]) for key in vals[s]},
        }
    (G / "analysis").mkdir(exist_ok=True)
    json.dump(out, open(G / "analysis" / "dose_response.json", "w"), indent=2)
    md = render(out)
    (G / "analysis" / "dose_response.md").write_text(md)
    plot(out, G / "analysis" / "dose_response.png")
    print(md)


def _c(d):
    return f"{d['diff']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


def render(out) -> str:
    lines = [f"# Goodhart dose-response ({out['n_scenes']} evaluation scenes; deltas vs DiffusionDrive = dd_k1, 95% log-bootstrap CI)", "",
             f"- clean safety metrics: {', '.join(out['clean_metrics'])}", f"- contaminated: {', '.join(out['contaminated_metrics'])}", "",
             "| source | arm | k | plans changed | Δ PDMS | Δ contaminated | Δ clean safety |", "|---|---|---|---|---|---|---|"]
    for s, v in out["sources"].items():
        g = v["groups"]
        lines.append(f"| {s} | {v['arm']} | {v['k']} | {100 * v['changed_vs_dd']:.0f}% | {_c(g['target'])} | {_c(g['contaminated'])} | {_c(g['clean'])} |")
    lines += ["", "## Per metric (Δ vs dd_k1)", ""]
    keys = list(next(iter(out["sources"].values()))["per_metric"])
    lines += ["| source | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for s, v in out["sources"].items():
        lines.append(f"| {s} | " + " | ".join(f"{v['per_metric'][k]['diff']:+.2f}" + ("*" if not (v['per_metric'][k]['ci'][0] <= 0 <= v['per_metric'][k]['ci'][1]) else "") for k in keys) + " |")
    lines += ["", "`*` = 95% CI excludes 0."]
    return "\n".join(lines) + "\n"


def plot(out, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = [("pdms", "Select by official PDMS"), ("safe", "Select by PDMS safety terms (NC×DAC×TTC)")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, facecolor="#fcfcfb")
    markers = {"target": "o", "contaminated": "s", "clean": "D"}
    names = {"target": "PDMS (selection target)", "contaminated": "Contaminated safety metrics", "clean": "Clean safety metrics"}
    for ax, (arm, title) in zip(axes, arms):
        srcs = ["dd_k1"] + [s for s, v in out["sources"].items() if v["arm"] == arm]
        ks = [out["sources"][s]["k"] for s in srcs]
        ax.set_facecolor("#fcfcfb")
        ax.axhline(0, color="#52514e", lw=0.8)
        for g in ("target", "contaminated", "clean"):
            d = [out["sources"][s]["groups"][g] for s in srcs]
            y = [x["diff"] for x in d]
            ax.fill_between(ks, [x["ci"][0] for x in d], [x["ci"][1] for x in d], color=COLORS[g], alpha=0.15, lw=0)
            ax.plot(ks, y, color=COLORS[g], lw=2, marker=markers[g], ms=6, label=names[g])
            ax.annotate(f"{y[-1]:+.1f}", (ks[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color="#0b0b0b")
        ax.set_xscale("log")
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("dose k = best of DiffusionDrive's top-k candidates (oracle)", color="#52514e")
        ax.set_title(title, fontsize=11, color="#0b0b0b", loc="left")
        ax.grid(axis="y", color="#e6e5e1", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors="#52514e")
    axes[0].set_ylabel("Δ vs DiffusionDrive (score points)", color="#52514e")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    main()
