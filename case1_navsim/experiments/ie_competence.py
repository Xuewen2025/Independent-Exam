"""
case1_navsim/experiments/ie_competence.py

IE v4 Driving Competence on NAVSIM navtest (evaluation side of the log split), pairwise over the 28 planner pairs
(user decisions 2026-11-12; independent_examiner/stage8_scoring/competence.py).

Per pair (A, B) and scene, goal scores 0-100 from each goal's frozen exam:
  safety      the pair's safety exam pair__<a>__<b> v1 (IE v6), with the IE v7 collision gate (scene score 0 if IE's own
              at_fault_collision = 1)
  comfort     the common comfort exam navtest_full_common v1
  efficiency  the pair's efficiency exam effpair__<a>__<b> EFF_VERSION (IE v4)
PRIMARY   competence = mean over scenes of gate x (5 S_efficiency + 5 S_safety + 2 S_comfort) / 12 (PDMS form); per scene
          only the metrics and goals with evidence for both plans of the pair (weights renormalised); per-goal
          differences are paired on the same scenes and metrics
ROBUST    dominance verdict over the per-goal planner scores and the weight-robust win share (Dirichlet(1,1,1) weights)
PDMS      the official PDMS on the same scenes, for the comparison "score up, competence up?"
CIs: 95% log bootstrap (1000 draws, seed 0), the same draws for every goal, PDMS and competence.

Report:
    A  the two RL comparisons (DiffusionDrive -> DDv2, ReCogDrive IL -> RL)
    B  all 28 pairs
    C  rankings of the 8 planners: by PDMS, by competence (Copeland on the 95% CI of the pairwise difference, tie-break
       mean margin), and by the robustness verdicts
Usage:
    PYTHONPATH=. python case1_navsim/experiments/ie_competence.py
Output: Q/independent_examiner_v4/competence.{json,md}
"""

from __future__ import annotations

import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT  # noqa: E402

from case1_navsim.experiments.ie_mutation_analysis import per_scene  # noqa: E402
from case1_navsim.experiments.ie_v6_pairs import RL, copeland, load_pairs, pair_exam, rank_key  # noqa: E402
from independent_examiner.registry import split_tokens  # noqa: E402
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402
from independent_examiner.stage8_scoring import competence as C  # noqa: E402
from independent_examiner.stage8_scoring.robustness import log_bootstrap_weights, normalized_items  # noqa: E402

R = RESULTS_ROOT
STORE = R / "goal_exam_full_v4"
CALIBRATION = "navtest_full_logsplit_v2_cal_v1_road_eff3"  # efficiency bank v3 (speedup_utilisation replaces limit_utilisation; v2: unnecessary_decel needs a reference speed)
EFF_VERSION = "v3"  # frozen efficiency pair exams effpair__<a>__<b> (v1, v2: earlier banks, kept for the record)
SPLIT = "navtest_full_logsplit_v2"
EXAMS = R / "goal_exam" / "exams"
COMFORT_EXAM = EXAMS / "frozen__navtest_full_common__v1" / "comfort"
OUT = R / "independent_examiner_v4"
GOALS = ("safety", "comfort", "efficiency")
N_BOOT = 1000


def eff_exam(planners):
    a, b = sorted(planners)
    name = f"effpair__{a}__{b}"
    man = R / "goal_exam" / "frozen_exams" / name / f"{EFF_VERSION}.json"
    if not man.exists():
        return None, name
    spec = json.load(open(EXAMS / f"frozen__{name}__{EFF_VERSION}" / "efficiency" / f"ExamSpecification_{a}.json"))
    assert spec["frozen_exam"]["sha256"] == json.load(open(man))["sha256"], name
    return spec["common_exam"], name


def comfort_exam():
    return json.load(open(COMFORT_EXAM / "ExamSpecification_diffusiondrive.json"))["common_exam"]


def wmean(x, w=None):
    ok = np.isfinite(x) if w is None else np.isfinite(x) & (w > 0)
    return float(np.average(x[ok], weights=None if w is None else w[ok])) if ok.any() else float("nan")


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    calib = FrozenCalibration.load(CALIBRATION)
    ev = split_tokens(SPLIT, "evaluation", EvidenceStore(STORE).all_tokens)
    store = EvidenceStore(STORE, tokens=ev)
    store.gate = None
    tok = store.tokens
    pdms, col = {}, {}
    for p in sorted({p for pr in load_pairs() for p in pr}):
        pdms[p] = pd.read_csv(R / "general_eval_full" / p / "per_scene.csv").set_index("scene_token").loc[tok, "pdms"].to_numpy(float) * 100
        col[p] = pd.read_csv(STORE / "collision" / f"{p}.csv").set_index("scene_token").loc[tok, "at_fault_collision"].to_numpy(float)
    with open(R / "general_eval_full" / "diffusiondrive" / "per_scene.csv") as f:
        log_of = {r["scene_token"]: r["log_name"] for r in csv.DictReader(f)}
    W = log_bootstrap_weights([log_of[t] for t in tok], N_BOOT, 0)
    cexam = comfort_exam()

    def goal_scenes(a, b, goal, common):
        """Per-scene goal scores of A and B on the metrics defined for BOTH plans (competence.paired_items)."""
        ia, ib = C.paired_items(*(normalized_items(store, calib, {"goal": goal, "planner": p, "common_exam": common}) for p in (a, b)))
        return per_scene(ia), per_scene(ib)

    out = {"store": STORE.name, "calibration": CALIBRATION, "n_scenes": len(tok), "weights": C.PDMS_WEIGHTS,
           "comfort_exam": [(s["metric"], s["facet"]) for s in cexam], "pairs": {}}
    planners = sorted(pdms)
    res_comp, res_pdms, res_rob = {}, {}, {}
    for a, b in load_pairs():
        sx, ex = pair_exam((a, b)), eff_exam((a, b))
        if sx is None or ex[0] is None:
            out["pairs"][f"{a}|{b}"] = {"status": "missing", "safety_exam": sx is not None, "efficiency_exam": ex[0] is not None}
            continue
        sexam, eexam = sx[0], ex[0]
        g = {a: {}, b: {}}
        for gl, exam in (("safety", sexam), ("comfort", cexam), ("efficiency", eexam)):
            g[a][gl], g[b][gl] = goal_scenes(a, b, gl, exam)
        for p in (a, b):
            g[p]["safety"] = np.where(col[p] == 1, 0.0, g[p]["safety"])
        g[a], g[b] = C.paired_goal_scores(g[a], g[b])  # each scene: only goals with evidence for both plans
        comp = {p: C.competence_scene_scores(g[p], col[p]) for p in (a, b)}

        def stats(fa, fb):
            point = fa(None) - fb(None)
            draws = np.array([fa(w) - fb(w) for w in W])
            return point, draws, [float(c) for c in np.nanpercentile(draws, [2.5, 97.5])]

        row = {"planners": [a, b], "status": "ok",
               "exams": {"safety": [(s["metric"], s["facet"]) for s in sexam], "efficiency": [(s["metric"], s["facet"]) for s in eexam],
                         "efficiency_exam_id": ex[1]},
               "collision_rate": {p: float(np.mean(col[p])) for p in (a, b)}}
        for key, fa, fb in [("pdms", lambda w: wmean(pdms[a], w), lambda w: wmean(pdms[b], w)),
                            ("competence", lambda w: wmean(comp[a], w), lambda w: wmean(comp[b], w))] + \
                           [(gl, (lambda w, gl=gl: wmean(g[a][gl], w)), (lambda w, gl=gl: wmean(g[b][gl], w))) for gl in GOALS]:
            pt, dr, ci = stats(fa, fb)
            row[key] = {"a": fa(None), "b": fb(None), "diff": pt, "ci": ci, "draws": dr}
        rob = C.compare({gl: row[gl]["diff"] for gl in GOALS}, {gl: row[gl]["draws"] for gl in GOALS}, GOALS)
        row["robustness"] = rob
        for key, res in (("competence", res_comp), ("pdms", res_pdms)):
            lo, hi = row[key]["ci"]
            res[(a, b)] = (1.0 if lo > 0 else 0.0 if hi < 0 else 0.5, row[key]["diff"])
        res_rob[(a, b)] = rob
        out["pairs"][f"{a}|{b}"] = row
        print(f"{a:18s} vs {b:18s} PDMS {row['pdms']['diff']:+6.2f}  competence {row['competence']['diff']:+6.2f} {row['competence']['ci']}  "
              + "  ".join(f"{gl} {row[gl]['diff']:+6.2f}" for gl in GOALS) + f"  -> {rob['verdict']} (win share {rob['win_share']:.2f})", flush=True)

    out["ranking"] = {"pdms": [{"planner": p, "points": v[0], "mean_margin": v[1]} for p, v in ((p, copeland(planners, res_pdms)[p]) for p in rank_key(copeland(planners, res_pdms)))],
                      "competence": [{"planner": p, "points": v[0], "mean_margin": v[1]} for p, v in ((p, copeland(planners, res_comp)[p]) for p in rank_key(copeland(planners, res_comp)))],
                      "robustness": C.rank(planners, res_rob)}
    out["rl"] = {label: out["pairs"].get(f"{a}|{b}", {}) for a, b, label in RL}
    OUT.mkdir(parents=True, exist_ok=True)

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if k != "draws"}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return o

    (OUT / "competence.json").write_text(json.dumps(clean(out), indent=1, default=float))
    (OUT / "competence.md").write_text(render(clean(out)))
    print(render(clean(out)))


def render(o) -> str:
    f = lambda d: f"{d['diff']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"  # noqa: E731
    L = [f"# IE v4 Driving Competence ({o['n_scenes']} evaluation scenes)", "",
         f"Store `{o['store']}`, calibration `{o['calibration']}`. Competence = mean over scenes of collision gate x "
         f"(5 efficiency + 5 safety + 2 comfort) / 12 (PDMS form). 95% log-bootstrap CIs. Comfort exam: "
         + ", ".join(m for m, _ in o["comfort_exam"]) + ".", "",
         "## A. Training on PDMS with RL, each against its own initialisation", "",
         "| comparison | PDMS Δ | competence Δ | safety Δ | comfort Δ | efficiency Δ | robustness verdict | win share over weights |",
         "|---|---|---|---|---|---|---|---|"]
    for label, r in o["rl"].items():
        if r.get("status") != "ok":
            L.append(f"| {label} | missing | | | | | | |")
            continue
        # both RL pairs sort as (A, B) = (before, after); report Δ = after − before
        assert r["planners"] in (["diffusiondrive", "diffusiondrive_v2"], ["recogdrive_il", "recogdrive_rl"]), r["planners"]
        g = lambda d: {"diff": -d["diff"], "ci": [-d["ci"][1], -d["ci"][0]]}  # noqa: E731
        v = {"A better": "before better", "B better": "after better"}.get(r["robustness"]["verdict"], r["robustness"]["verdict"])
        ws = 1 - r["robustness"]["win_share"]
        L.append(f"| {label} | {f(g(r['pdms']))} | {f(g(r['competence']))} | {f(g(r['safety']))} | {f(g(r['comfort']))} | {f(g(r['efficiency']))} | {v} | {ws:.2f} (after better) |")
    L += ["", "## B. All pairs (Δ = A − B)", "",
          "| A | B | PDMS Δ | competence Δ | safety Δ | comfort Δ | efficiency Δ | efficiency exam | verdict | win share |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in o["pairs"].items():
        a, b = k.split("|")
        if r.get("status") != "ok":
            L.append(f"| {a} | {b} | missing | | | | | | | |")
            continue
        L.append(f"| {a} | {b} | {f(r['pdms'])} | {f(r['competence'])} | {f(r['safety'])} | {f(r['comfort'])} | {f(r['efficiency'])} | "
                 + ", ".join(m for m, _ in r["exams"]["efficiency"]) + f" | {r['robustness']['verdict']} | {r['robustness']['win_share']:.2f} |")
    L += ["", "## C. Rankings of the 8 planners (pairwise; Copeland: win 1, tie 0.5)", "",
          "| rank | by PDMS | by competence | by robustness verdicts |", "|---|---|---|---|"]
    for i, (x, y, z) in enumerate(zip(o["ranking"]["pdms"], o["ranking"]["competence"], o["ranking"]["robustness"]), 1):
        L.append(f"| {i} | {x['planner']} ({x['points']}) | {y['planner']} ({y['points']}) | {z['planner']} ({z['points']}) |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
