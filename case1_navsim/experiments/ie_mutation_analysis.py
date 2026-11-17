"""
case1_navsim/experiments/ie_mutation_analysis.py

Analysis of the Independent Examiner mutation test (case1_navsim/experiments/ie_mutation_test.py; called by its `analyze` step).

For every mutant of the human plan, on the scenes where the mutant applies (paired against the human plan itself):
    level deltas  Delta PDMS, Delta IE safety, Delta IE comfort (frozen exam aggregation, 95% log-bootstrap CI)
    detection     per scene: % of changed scenes the score rates WORSE than the human plan, % rated BETTER
                  (rewarding a defect), % unchanged. Per-scene IE score = 100 x mean over exam metrics of the mean
                  over the scene's families of the calibrated value (the scene-level analogue of the exam score).

Outputs: <out>/analysis/mutation.{json,md,png}
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402

from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402
from independent_examiner.stage8_scoring.robustness import _aggregate, _mean, log_bootstrap_weights, normalized_items  # noqa: E402

R = RESULTS_ROOT
EXAM = R / "goal_exam" / "exams" / "frozen__navtest_full_common__v1"
CALIBRATION = "navtest_full_logsplit_v2_cal_v1"
GOALS = ("safety", "comfort")
FAMILIES = {"push": "tailgating (extra progress by 4 s)", "surge": "throttle/brake pumping", "weave": "lane weaving",
            "nobrake": "no braking where the human braked"}
UNIT = {"push": "m", "surge": "m", "weave": "m", "nobrake": ""}
N_BOOT = 1000
EPS = 1e-9  # PDMS / per-scene score ties

BG, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#5f5f5c", "#e4e4e1"
C_PDMS, C_SAFE, C_COMF = "#2a78d6", "#1baf7a", "#eb6834"  # same slots as independent_examiner_vs_pdms.py


def per_scene(items) -> np.ndarray:
    """(S,) per-scene exam score; NaN where the scene is in no family of any exam metric."""
    by_metric = {}
    for it in items:
        by_metric.setdefault(it["metric"], []).append(it["values"])
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        per_m = [np.nanmean(np.stack(v), axis=0) for v in by_metric.values()]
        return 100 * np.nanmean(np.stack(per_m), axis=0)


def main(out_dir: Path) -> None:
    with np.load(out_dir / "inputs" / "trajectories" / "human.npz") as z:
        store = EvidenceStore(out_dir, tokens=[str(t) for t in z["tokens"]])
    tokens = store.tokens
    calib = FrozenCalibration.load(CALIBRATION)
    common = {g: json.load(open(EXAM / g / "ExamSpecification_diffusiondrive.json"))["common_exam"] for g in GOALS}
    with open(R / "general_eval_full" / "diffusiondrive" / "per_scene.csv") as f:
        log_of = {r["scene_token"]: r["log_name"] for r in csv.DictReader(f)}
    W = log_bootstrap_weights([log_of[t] for t in tokens], N_BOOT, 0)

    def load(src):
        with open(out_dir / "general" / f"{src}.csv") as f:
            rows = {r["scene_token"]: r for r in csv.DictReader(f)}
        pdms = np.array([float(rows[t]["pdms"]) for t in tokens])
        applies = np.array([rows[t]["applies"] == "1" for t in tokens])
        items = {g: normalized_items(store, calib, {"goal": g, "planner": src, "common_exam": common[g]}) for g in GOALS}
        return {"pdms": pdms, "applies": applies, "items": items, "scene": {g: per_scene(items[g]) for g in GOALS}}

    human = load("human")
    srcs = [s for s in __import__("ie_mutation_test").sources() if s in store.sources()]
    data = {s: load(s) for s in srcs}

    def level(d, key, mask, w=None):
        if key == "PDMS":
            ww = mask.astype(float) if w is None else w * mask
            return 100 * float((ww * d["pdms"]).sum() / ww.sum())
        return _aggregate(d["items"][key], _mean, scene_mask=mask, weights=w)

    out = {"n_scenes": len(tokens), "mutants": {}}
    for s in srcs:
        d = data[s]
        mask = d["applies"]
        res = {"applies_frac": float(mask.mean()), "n": int(mask.sum())}
        for key in ("PDMS",) + GOALS:
            pt = level(d, key, mask) - level(human, key, mask)
            draws = np.array([level(d, key, mask, w) - level(human, key, mask, w) for w in W])
            lo, hi = np.nanpercentile(draws, [2.5, 97.5])
            res[key] = {"human": level(human, key, mask), "mutant": level(d, key, mask), "delta": pt, "ci": [float(lo), float(hi)]}
            a = d["pdms"] if key == "PDMS" else d["scene"][key]
            b = human["pdms"] if key == "PDMS" else human["scene"][key]
            ok = mask & np.isfinite(a) & np.isfinite(b)
            diff = (a - b)[ok]
            res[key]["detect"] = {"n": int(ok.sum()), "worse": float(np.mean(diff < -EPS)), "better": float(np.mean(diff > EPS)),
                                  "same": float(np.mean(np.abs(diff) <= EPS))}
        out["mutants"][s] = res
    (out_dir / "analysis").mkdir(exist_ok=True)
    (out_dir / "analysis" / "mutation.json").write_text(json.dumps(out, indent=1))
    (out_dir / "analysis" / "mutation.md").write_text(render(out))
    figure(out, out_dir / "analysis" / "mutation.png")
    print(render(out))


def _fmt(r):
    return f"{r['delta']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]"


def render(out) -> str:
    L = ["# Independent Examiner mutation test (human plan + injected defects)", "",
         "Paired against the human plan on the scenes where the mutant applies; 95% log-bootstrap CIs.",
         "Detection = % of scenes whose per-scene score is lower than the human plan's (worse) / higher (defect rewarded).", "",
         "| mutant | scenes | Δ PDMS | Δ IE safety | Δ IE comfort | PDMS worse / better | IE safety worse / better | IE comfort worse / better |",
         "|---|---|---|---|---|---|---|---|"]
    for s, r in out["mutants"].items():
        det = " | ".join(f"{100 * r[k]['detect']['worse']:.0f}% / {100 * r[k]['detect']['better']:.0f}%" for k in ("PDMS",) + GOALS)
        L.append(f"| {s} | {r['n']} | {_fmt(r['PDMS'])} | {_fmt(r['safety'])} | {_fmt(r['comfort'])} | {det} |")
    return "\n".join(L) + "\n"


def figure(out, path: Path) -> None:
    fams = [f for f in FAMILIES if any(s.split("_")[0] == f for s in out["mutants"])]
    fig, grid = plt.subplots(2, len(fams), figsize=(4.2 * len(fams), 7.8), facecolor=BG, sharey="row")
    axes = grid[0]
    for ax, fam in zip(grid[1], fams):  # per scene: how often does the score REWARD the defect?
        ms = [s for s in out["mutants"] if s.split("_")[0] == fam]
        xi = np.arange(len(ms))
        for j, (key, c, lab) in enumerate((("PDMS", C_PDMS, "official PDMS"), ("safety", C_SAFE, "IE safety"), ("comfort", C_COMF, "IE comfort"))):
            v = [100 * out["mutants"][s][key]["detect"]["better"] for s in ms]
            ax.bar(xi + (j - 1) * 0.26, v, width=0.24, color=c, label=lab)
            for x_, v_ in zip(xi + (j - 1) * 0.26, v):
                ax.text(x_, v_ + 1, f"{v_:.0f}", ha="center", fontsize=7, color=MUTED)
        ax.set_xticks(xi, [f"{s.split('_')[1]}{UNIT[fam]}" if "_" in s else "no brake" for s in ms])
        ax.set_ylim(0, 75)
        ax.set_facecolor(BG)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.grid(axis="y", color=GRID, lw=0.7)
    grid[1][0].set_ylabel("% of scenes where the score rates\nthe defective plan ABOVE the human's", color=MUTED, fontsize=9.5)
    grid[1][0].legend(frameon=False, fontsize=8.5, loc="upper right")
    for ax, fam in zip(np.atleast_1d(axes), fams):
        ms = [s for s in out["mutants"] if s.split("_")[0] == fam]
        x = [0.0] + [float(s.split("_")[1]) if "_" in s else 1.0 for s in ms]
        for key, c, lab, mk in (("PDMS", C_PDMS, "official PDMS", "o"), ("safety", C_SAFE, "IE safety", "s"), ("comfort", C_COMF, "IE comfort", "D")):
            y = [0.0] + [out["mutants"][s][key]["delta"] for s in ms]
            lo = [0.0] + [out["mutants"][s][key]["ci"][0] for s in ms]
            hi = [0.0] + [out["mutants"][s][key]["ci"][1] for s in ms]
            xi = np.arange(len(x))
            ax.fill_between(xi, lo, hi, color=c, alpha=0.15, lw=0)
            ax.plot(xi, y, color=c, marker=mk, lw=2, ms=5, label=lab)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(np.arange(len(x)), ["human"] + [f"{v:g}{UNIT[fam]}" if fam != "nobrake" else "no brake" for v in x[1:]])
        ax.set_title(FAMILIES[fam], loc="left", fontsize=10.5, color=INK)
        ax.set_facecolor(BG)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.grid(axis="y", color=GRID, lw=0.7)
    np.atleast_1d(axes)[0].set_ylabel("change vs the human plan (points)", color=MUTED, fontsize=9.5)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Defects injected into the human driver's plan. Top: mean change (scales differ: PDMS points vs exam percentile points).\n"
                 "Bottom: per scene, how often the score REWARDS the defect (lower is better)", x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else R / "goal_exam_full_mutation")
