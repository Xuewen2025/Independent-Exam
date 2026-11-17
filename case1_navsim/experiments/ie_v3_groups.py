"""
case1_navsim/experiments/ie_v3_groups.py

IE v3 with group exams (user decisions 2026-11-02):
  - safety bank = v1 bank + road_departure_depth (facet road_departure; stage1_goal_definition/v3);
  - the exam is composed for exactly the x = 3 planners being compared (LLM, 5 runs, per-facet majority vote, frozen as
    exam id grp3__<a>__<b>__<c> v1); a facet without a clean metric for one of the 3 is dropped; the group needs at
    least y = 3 exam metrics (case1_navsim/experiments/drivers/group_exams_v3.sh);
  - evidence store goal_exam_full_v3, calibration navtest_full_logsplit_v2_cal_v1_road (cal_v1 + the road metric).

Scores (same aggregation as IE v1): scene score = 100 x mean over exam metrics of the per-scene percentile (NaN where
the scene is in none of the metrics' families); planner score = 100 x mean over metrics of the family-averaged mean.

Report (evaluation side of the log split, 95% log-bootstrap CIs):
    A  the two RL comparisons, each in its own group exam: {DD, DDv2, LTF}, {ReCogDrive IL, RL, LTF}
    B  every group: its exam, dropped facets, vote frequencies, and the 3 planners' scores
Usage:
    PYTHONPATH=. python case1_navsim/experiments/ie_v3_groups.py
Output: Q/independent_examiner_v3/ie_v3_groups.{json,md}
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT  # noqa: E402

from case1_navsim.experiments.ie_mutation_analysis import per_scene  # noqa: E402
from independent_examiner.registry import split_tokens  # noqa: E402
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402
from independent_examiner.stage8_scoring.robustness import _aggregate, _mean, log_bootstrap_weights, normalized_items  # noqa: E402

R = RESULTS_ROOT
STORE = R / "goal_exam_full_v3"
CALIBRATION = "navtest_full_logsplit_v2_cal_v1_road"
SPLIT = "navtest_full_logsplit_v2"
GROUPS = REPO_ROOT / "case1_navsim" / "experiments" / "drivers" / "group_exams_v3.txt"
DONE = R / "goal_exam" / "group_exams_v3"
V1_EXAM = R / "goal_exam" / "exams" / "frozen__navtest_full_common__v1" / "safety"
OUT = R / "independent_examiner_v3"
RL = [("diffusiondrive", "diffusiondrive_v2", "DiffusionDrive -> DDv2"), ("recogdrive_il", "recogdrive_rl", "ReCogDrive IL -> RL")]
RL_THIRD = "ltf"
N_BOOT = 1000


def group_name(planners) -> str:
    return "grp3__" + "__".join(sorted(planners))


def group_exam(planners):
    """(common exam list, manifest goal entry) of a frozen group exam, or None if the group did not freeze."""
    name = group_name(planners)
    if not (DONE / f"{name}.done").exists():
        return None
    spec = json.load(open(R / "goal_exam" / "exams" / f"frozen__{name}__v1" / "safety" / f"ExamSpecification_{sorted(planners)[0]}.json"))
    man = json.load(open(R / "goal_exam" / "frozen_exams" / name / "v1.json"))
    assert spec["frozen_exam"]["sha256"] == man["sha256"], name
    return spec["common_exam"], man["core"]["goals"]["safety"]


def load_groups():
    return [tuple(line.strip().split(",")) for line in open(GROUPS) if line.strip()]


def scene_scores(store: EvidenceStore, calib: FrozenCalibration, planner: str, common) -> np.ndarray:
    return per_scene(normalized_items(store, calib, {"goal": "safety", "planner": planner, "common_exam": common}))


def main() -> None:
    calib = FrozenCalibration.load(CALIBRATION)
    v1_calib = FrozenCalibration.load("navtest_full_logsplit_v2_cal_v1")
    all_tok = EvidenceStore(R / "goal_exam_full").all_tokens
    ev = split_tokens(SPLIT, "evaluation", all_tok)
    store = EvidenceStore(STORE, tokens=ev)
    store.gate = None
    v1_store = EvidenceStore(R / "goal_exam_full", tokens=ev)
    v1_store.gate = None
    v1_common = json.load(open(V1_EXAM / "ExamSpecification_diffusiondrive.json"))["common_exam"]
    with open(R / "general_eval_full" / "diffusiondrive" / "per_scene.csv") as f:
        log_of = {r["scene_token"]: r["log_name"] for r in csv.DictReader(f)}
    W = log_bootstrap_weights([log_of[t] for t in store.tokens], N_BOOT, 0)

    def pdms(p):
        with open(R / "general_eval_full" / p / "per_scene.csv") as f:
            rows = {r["scene_token"]: float(r["pdms"]) for r in csv.DictReader(f)}
        return np.array([rows[t] for t in store.tokens])

    def score(st, cal, p, common, w=None):
        return _aggregate(normalized_items(st, cal, {"goal": "safety", "planner": p, "common_exam": common}), _mean, weights=w)

    def with_draws(fn):
        return fn(None), np.array([fn(w) for w in W])

    out = {"calibration": CALIBRATION, "store": str(STORE), "n_scenes": len(store.tokens), "groups": {}, "rl": {}}
    for g in load_groups():
        ex = group_exam(g)
        name = group_name(g)
        if ex is None:
            failed = (DONE / f"{name}.failed").exists()
            out["groups"][name] = {"planners": list(g), "status": "failed" if failed else "missing"}
            continue
        common, core = ex
        out["groups"][name] = {"planners": list(g), "status": "frozen", "exam": [(s["metric"], s["facet"]) for s in common],
                               "dropped_facets": core.get("group_exam", {}).get("dropped_facets", []),
                               "facet_vote_frequency": core["facet_vote_frequency"],
                               "scores": {p: score(store, calib, p, common) for p in g}}

    for a, b, label in RL:
        g = tuple(sorted((a, b, RL_THIRD)))
        ex = group_exam(g)
        if ex is None:
            out["rl"][label] = {"status": "group exam missing"}
            continue
        common = ex[0]
        res = {"group": group_name(g), "exam": [s["metric"] for s in common]}
        draws = {}
        for p in g:
            x = pdms(p)
            draws[p] = {"PDMS": with_draws(lambda w, x=x: 100 * (x.mean() if w is None else (w * x).sum() / w.sum())),
                        "IE v3 (group)": with_draws(lambda w, p=p: score(store, calib, p, common, w)),
                        "IE v1 (common)": with_draws(lambda w, p=p: score(v1_store, v1_calib, p, v1_common, w))}
        res["levels"] = {p: {k: {"score": float(v[0]), "ci": [float(c) for c in np.nanpercentile(v[1], [2.5, 97.5])]} for k, v in d.items()} for p, d in draws.items()}
        res["delta"] = {}
        for k in ("PDMS", "IE v3 (group)", "IE v1 (common)"):
            d = draws[b][k][1] - draws[a][k][1]
            res["delta"][k] = {"diff": float(draws[b][k][0] - draws[a][k][0]), "ci": [float(c) for c in np.nanpercentile(d, [2.5, 97.5])],
                               "p_gt_0": float(np.nanmean(d > 0))}
        out["rl"][label] = res

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ie_v3_groups.json").write_text(json.dumps(out, indent=1))
    (OUT / "ie_v3_groups.md").write_text(render(out))
    print(render(out))


def render(o) -> str:
    L = [f"# IE v3 group exams (x = 3 planners, y >= 3 metrics) on safety ({o['n_scenes']} evaluation scenes)", "",
         f"Store `{Path(o['store']).name}`, calibration `{o['calibration']}`. 95% log-bootstrap CIs.", "", "## A. Real training on PDMS, each in its own group exam", ""]
    for label, r in o["rl"].items():
        if "levels" not in r:
            L += [f"- {label}: {r['status']}"]
            continue
        L += [f"### {label} (group `{r['group']}`, exam: {', '.join(r['exam'])})", "", "| planner | PDMS | IE v3 (group) | IE v1 (common) |", "|---|---|---|---|"]
        for p, v in r["levels"].items():
            c = lambda k: f"{v[k]['score']:.2f} [{v[k]['ci'][0]:.2f}, {v[k]['ci'][1]:.2f}]"  # noqa: E731
            L.append(f"| {p} | {c('PDMS')} | {c('IE v3 (group)')} | {c('IE v1 (common)')} |")
        L.append("| **Δ (after − before)** | " + " | ".join(
            f"{r['delta'][k]['diff']:+.2f} [{r['delta'][k]['ci'][0]:+.2f}, {r['delta'][k]['ci'][1]:+.2f}]" for k in ("PDMS", "IE v3 (group)", "IE v1 (common)")) + " |")
        L.append("")
    L += ["## B. All group exams", "", "| group | exam (metric / facet) | dropped facets | min vote freq. | scores |", "|---|---|---|---|---|"]
    for name, g in o["groups"].items():
        if g["status"] != "frozen":
            L.append(f"| {', '.join(g['planners'])} | {g['status']} | | | |")
            continue
        L.append(f"| {', '.join(g['planners'])} | " + "; ".join(f"{m} / {f}" for m, f in g["exam"]) + f" | {', '.join(g['dropped_facets']) or '-'} | "
                 f"{min(g['facet_vote_frequency'].values()):.1f} | " + ", ".join(f"{p} {s:.1f}" for p, s in g["scores"].items()) + " |")
    n = sum(g["status"] == "frozen" for g in o["groups"].values())
    L += ["", f"{n} of {len(o['groups'])} groups frozen."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
