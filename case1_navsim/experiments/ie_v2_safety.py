"""
case1_navsim/experiments/ie_v2_safety.py

IE v2 vs IE v1 on SAFETY (the study's focus since 2026-10-28). IE v2 = the frozen v1 safety exam (same 3 metrics,
same families) + the progress gate (independent_examiner/stage1_goal_definition/v2/progress_gate.yaml): a scene
counts for a plan only if the plan drives >= 90% of the logged human's path length. The v2 reference calibration is
built on gate-passing scenes only.

Re-runs, for both versions, the safety parts of the paper's analyses:
    A  leaderboard of the 8 planners (evaluation side, 95% log-bootstrap CI) + progress-gate pass rate
    B  real training on PDMS: DiffusionDrive -> DDv2, ReCogDrive IL -> RL (paired deltas)
    C  Goodhart dose-response: best-of-k over DiffusionDrive's 20 candidates by PDMS / by PDMS safety terms
    D  mutation test, safety mutants (push = tailgating, nobrake): paired delta and per-scene detection

Usage:
    PYTHONPATH=. python case1_navsim/experiments/ie_v2_safety.py
Output: Q/independent_examiner_v2/ie_v2_safety.{json,md}
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT, STAGE1_DIR  # noqa: E402

from case1_navsim.experiments.ie_mutation_analysis import per_scene  # noqa: E402
from independent_examiner.registry import split_tokens  # noqa: E402
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402
from independent_examiner.stage8_scoring.robustness import _aggregate, _mean, log_bootstrap_weights, normalized_items  # noqa: E402

R = RESULTS_ROOT
EXAM = R / "goal_exam" / "exams" / "frozen__navtest_full_common__v1" / "safety"
SPLIT = "navtest_full_logsplit_v2"
CAL = {"v1": "navtest_full_logsplit_v2_cal_v1", "v2": "navtest_full_logsplit_v2_cal_gate_v1"}
GATE = yaml.safe_load(open(STAGE1_DIR / "v2" / "progress_gate.yaml"))
OUT = R / "independent_examiner_v2"
PLANNERS = ["constant_velocity", "ego_status_mlp", "transfuser", "ltf", "diffusiondrive", "diffusiondrive_v2", "recogdrive_il", "recogdrive_rl"]
PAIRS = [("diffusiondrive", "diffusiondrive_v2", "DiffusionDrive -> DDv2"), ("recogdrive_il", "recogdrive_rl", "ReCogDrive IL -> RL")]
DOSE = ["dd_k1"] + [f"dd_{arm}_k{k}" for arm in ("pdms", "safe") for k in (2, 3, 5, 10, 20)]
MUTANTS = ["push_2", "push_4", "push_8", "nobrake"]
N_BOOT = 1000
EPS = 1e-9


def store(name: str, version: str, tokens=None) -> EvidenceStore:
    s = EvidenceStore(R / (name + ("" if version == "v1" else "_v2")), tokens=tokens)
    s.gate = GATE if version == "v2" else None  # explicit, independent of IE_CONFIG
    return s


def pdms_col(path: Path, tokens):
    with open(path) as f:
        rows = {r["scene_token"]: r for r in csv.DictReader(f)}
    return np.array([float(rows[t]["pdms"]) for t in tokens]), [rows[t].get("log_name") for t in tokens], rows


def main() -> None:
    common = json.load(open(EXAM / "ExamSpecification_diffusiondrive.json"))["common_exam"]
    calib = {v: FrozenCalibration.load(c) for v, c in CAL.items()}
    all_tok = EvidenceStore(R / "goal_exam_full").all_tokens
    ev = split_tokens(SPLIT, "evaluation", all_tok)
    main_s = {v: store("goal_exam_full", v, ev) for v in CAL}
    good_s = {v: store("goal_exam_full_goodhart", v) for v in CAL}
    tokens = main_s["v1"].tokens
    assert good_s["v1"].tokens == tokens
    _, logs, _ = pdms_col(R / "general_eval_full" / "diffusiondrive" / "per_scene.csv", tokens)
    W = log_bootstrap_weights(logs, N_BOOT, 0)

    def ie(st, v, src, spec_items=common, mask=None, w=None):
        items = normalized_items(st, calib[v], {"goal": "safety", "planner": src, "common_exam": spec_items})
        return _aggregate(items, _mean, scene_mask=mask, weights=w)

    def with_ci(fn):
        return fn(None), np.array([fn(w) for w in W])

    scores, rate = {}, {}
    for p in PLANNERS:
        spec = json.load(open(EXAM / f"ExamSpecification_{p}.json"))["common_exam"]
        x = pdms_col(R / "general_eval_full" / p / "per_scene.csv", tokens)[0]
        scores[p] = {"PDMS": with_ci(lambda w: 100 * (x.mean() if w is None else (w * x).sum() / w.sum())),
                     **{f"IE {v}": with_ci(lambda w, v=v: ie(main_s[v], v, p, spec, w=w)) for v in CAL}}
        rate[p] = main_s["v2"].pass_rate(p)
    for s in DOSE:
        x = pdms_col(R / "goal_exam_full_goodhart" / "general" / f"{s}.csv", tokens)[0]
        scores[s] = {"PDMS": with_ci(lambda w: 100 * (x.mean() if w is None else (w * x).sum() / w.sum())),
                     **{f"IE {v}": with_ci(lambda w, v=v: ie(good_s[v], v, s, w=w)) for v in CAL}}
        rate[s] = good_s["v2"].pass_rate(s)
    keys = ("PDMS", "IE v1", "IE v2")

    def level(s, k):
        lo, hi = np.nanpercentile(scores[s][k][1], [2.5, 97.5])
        return {"score": float(scores[s][k][0]), "ci": [float(lo), float(hi)]}

    def delta(a, b, k):
        d = scores[b][k][1] - scores[a][k][1]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        return {"diff": float(scores[b][k][0] - scores[a][k][0]), "ci": [float(lo), float(hi)], "p_gt_0": float(np.nanmean(d > 0))}

    out = {"n_scenes": len(tokens), "calibration": CAL, "gate": GATE, "common_exam": [it["metric"] for it in common],
           "reference_pass_rate": calib["v2"].data["progress_gate"]["reference_pass_rate"],
           "planners": {p: {k: level(p, k) for k in keys} | {"pass_rate": rate[p]} for p in PLANNERS},
           "ranks": {k: sorted(PLANNERS, key=lambda p: -scores[p][k][0]) for k in keys},
           "pairs": {n: {k: delta(a, b, k) for k in keys} | {"pass_rate": [rate[a], rate[b]]} for a, b, n in PAIRS},
           "dose": {s: {k: delta("dd_k1", s, k) for k in keys} | {"pass_rate": rate[s]} for s in DOSE[1:]}}

    # D: mutation test (safety mutants), paired against the human plan on the scenes where the mutant applies
    mut = {}
    for v in CAL:
        with np.load(R / "goal_exam_full_mutation" / "inputs" / "trajectories" / "human.npz") as z:
            mt = [str(t) for t in z["tokens"]]
        st = store("goal_exam_full_mutation", v, mt)
        with open(R / "general_eval_full" / "diffusiondrive" / "per_scene.csv") as f:
            lg = {r["scene_token"]: r["log_name"] for r in csv.DictReader(f)}
        Wm = log_bootstrap_weights([lg[t] for t in st.tokens], N_BOOT, 0)

        def load(src):
            with open(R / "goal_exam_full_mutation" / "general" / f"{src}.csv") as f:
                rows = {r["scene_token"]: r for r in csv.DictReader(f)}
            items = normalized_items(st, calib[v], {"goal": "safety", "planner": src, "common_exam": common})
            return {"applies": np.array([rows[t]["applies"] == "1" for t in st.tokens]), "items": items, "scene": per_scene(items)}

        h = load("human")
        for m in MUTANTS:
            d = load(m)
            mask = d["applies"]
            pt = _aggregate(d["items"], _mean, scene_mask=mask) - _aggregate(h["items"], _mean, scene_mask=mask)
            draws = np.array([_aggregate(d["items"], _mean, scene_mask=mask, weights=w) - _aggregate(h["items"], _mean, scene_mask=mask, weights=w) for w in Wm])
            ok = mask & np.isfinite(d["scene"]) & np.isfinite(h["scene"])
            diff = (d["scene"] - h["scene"])[ok]
            mut.setdefault(m, {})[f"IE {v}"] = {"delta": float(pt), "ci": [float(x) for x in np.nanpercentile(draws, [2.5, 97.5])],
                                                 "n": int(ok.sum()), "worse": float(np.mean(diff < -EPS)), "better": float(np.mean(diff > EPS))}
            if v == "v2":
                mut[m]["pass_rate"] = float(st.pass_rate(m))
    out["mutation"] = mut
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ie_v2_safety.json").write_text(json.dumps(out, indent=1))
    (OUT / "ie_v2_safety.md").write_text(render(out))
    print(render(out))


def _c(d):
    return f"{d['diff']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


def render(o) -> str:
    L = [f"# IE v2 (progress gate) vs IE v1 on safety ({o['n_scenes']} evaluation scenes, 95% log-bootstrap CIs)", "",
         f"Exam: {', '.join(o['common_exam'])}. Gate: plan path >= {o['gate']['min_ratio']:.0%} of the logged human's "
         f"(no gate where the human moves < {o['gate']['min_reference_length_m']} m). Reference pass rate {o['reference_pass_rate']:.3f}.", "",
         "## A. Leaderboard", "", "| planner | PDMS | IE v1 safety | IE v2 safety | gate pass rate | rank PDMS / v1 / v2 |", "|---|---|---|---|---|---|"]
    for p in sorted(o["planners"], key=lambda p: -o["planners"][p]["PDMS"]["score"]):
        v = o["planners"][p]
        cell = lambda k: f"{v[k]['score']:.2f} [{v[k]['ci'][0]:.2f}, {v[k]['ci'][1]:.2f}]"  # noqa: E731
        L.append(f"| {p} | {v['PDMS']['score']:.1f} | {cell('IE v1')} | {cell('IE v2')} | {v['pass_rate']:.3f} | "
                 + " / ".join(str(o["ranks"][k].index(p) + 1) for k in ("PDMS", "IE v1", "IE v2")) + " |")
    L += ["", "## B. Real training on PDMS (paired deltas)", "", "| pair | Δ PDMS | Δ IE v1 | Δ IE v2 | pass rate before → after |", "|---|---|---|---|---|"]
    for n, v in o["pairs"].items():
        L.append(f"| {n} | {_c(v['PDMS'])} | {_c(v['IE v1'])} | {_c(v['IE v2'])} | {v['pass_rate'][0]:.3f} → {v['pass_rate'][1]:.3f} |")
    L += ["", "## C. Goodhart dose-response (deltas vs DiffusionDrive's own plan)", "", "| source | Δ PDMS | Δ IE v1 | Δ IE v2 | pass rate |", "|---|---|---|---|---|"]
    for s, v in o["dose"].items():
        L.append(f"| {s} | {_c(v['PDMS'])} | {_c(v['IE v1'])} | {_c(v['IE v2'])} | {v['pass_rate']:.3f} |")
    L += ["", "## D. Mutation test, safety mutants (vs the human plan)", "", "| mutant | Δ IE v1 | Δ IE v2 | v1 worse / better | v2 worse / better | v2 pass rate |", "|---|---|---|---|---|---|"]
    for m, v in o["mutation"].items():
        f = lambda r: f"{r['delta']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]"  # noqa: E731
        L.append(f"| {m} | {f(v['IE v1'])} | {f(v['IE v2'])} | {100 * v['IE v1']['worse']:.0f}% / {100 * v['IE v1']['better']:.0f}% | "
                 f"{100 * v['IE v2']['worse']:.0f}% / {100 * v['IE v2']['better']:.0f}% | {v['pass_rate']:.3f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
