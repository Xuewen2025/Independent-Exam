"""
case1_navsim/experiments/ie_v6_pairs.py

IE v3 with PAIR exams (amendment v6, user decision 2026-11-03). It replaces the 3-planner group exams of amendment v5.
- Why: with a 3-planner group exam, one planner whose training used DAC (DDv2, ReCogDrive-RL) removed the
  road_departure facet for the whole group. In e070 this left the CV plan that drives into the median at IE 93.
- Exam: composed for exactly the 2 planners being compared (x = 2, y >= 3 metrics). It uses the same bank (v1 +
  road_departure_depth), store, calibration, LLM (5 runs) and per-facet majority vote as v5, and is frozen as
  pair__<a>__<b> v1 (driver case1_navsim/experiments/drivers/pair_exams_v6.sh).
- Road facet: a pair keeps road_departure unless one of its two planners has DAC lineage. CV vs DD keeps it; CV vs DDv2
  still drops it.
- Ranking of more than 2 planners: built only from pairwise results. Each pair is scored in its own exam and the
  winner is the planner with the higher score. A planner's rank is its Copeland points (win 1, tie 0.5, loss 0).
  Ties in points, i.e. cycles, are broken by the mean pairwise margin.
  - Planner level (this report): the pairs are compared on the planner score over the evaluation side. A pair is a
    tie when the 95% log-bootstrap CI of the difference contains 0.
  - Scene level (exp 1, exp1_add_ie_v6.py): the pairs are compared on the per-scene score. Only an exact tie or an
    abstention (NaN) counts as a tie.

Report (evaluation side of the log split, 95% log-bootstrap CIs):
    A  the two RL comparisons in their own pair exam: DD vs DDv2, ReCogDrive IL vs RL
    B  all 28 pair exams: exam, dropped facets, scores, difference with CI
    C  Copeland ranking of the 8 planners from B
Usage:
    PYTHONPATH=. python case1_navsim/experiments/ie_v6_pairs.py
Output: Q/independent_examiner_v3/ie_v6_pairs.{json,md}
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
from case1_navsim.experiments.ie_v3_groups import CALIBRATION, SPLIT, STORE  # noqa: E402
from independent_examiner.registry import split_tokens  # noqa: E402
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402
from independent_examiner.stage8_scoring.robustness import _aggregate, _mean, log_bootstrap_weights, normalized_items  # noqa: E402

R = RESULTS_ROOT
PAIRS = REPO_ROOT / "case1_navsim" / "experiments" / "drivers" / "pair_exams_v6.txt"
DONE = R / "goal_exam" / "pair_exams_v6"
OUT = R / "independent_examiner_v3"
RL = [("diffusiondrive", "diffusiondrive_v2", "DiffusionDrive -> DDv2"), ("recogdrive_il", "recogdrive_rl", "ReCogDrive IL -> RL")]
N_BOOT = 1000


def pair_name(planners) -> str:
    a, b = sorted(planners)
    return f"pair__{a}__{b}"


def pair_exam(planners):
    """(common exam list, manifest goal entry) of a frozen pair exam, or None if the pair did not freeze."""
    name = pair_name(planners)
    if not (DONE / f"{name}.done").exists():
        return None
    spec = json.load(open(R / "goal_exam" / "exams" / f"frozen__{name}__v1" / "safety" / f"ExamSpecification_{sorted(planners)[0]}.json"))
    man = json.load(open(R / "goal_exam" / "frozen_exams" / name / "v1.json"))
    assert spec["frozen_exam"]["sha256"] == man["sha256"], name
    return spec["common_exam"], man["core"]["goals"]["safety"]


def load_pairs():
    return [tuple(sorted(line.strip().split(","))) for line in open(PAIRS) if line.strip()]


def scene_scores(store: EvidenceStore, calib: FrozenCalibration, planner: str, common) -> np.ndarray:
    return per_scene(normalized_items(store, calib, {"goal": "safety", "planner": planner, "common_exam": common}))


def copeland(planners, results):
    """results: {(a, b): (outcome, margin)} with outcome 1 = a wins, 0.5 = tie/abstain, 0 = b wins; margin = S_a - S_b
    (NaN allowed). Returns {p: (points, mean margin)}; rank by points, then mean margin."""
    pts = {p: 0.0 for p in planners}
    mar = {p: [] for p in planners}
    for (a, b), (o, m) in results.items():
        pts[a] += o
        pts[b] += 1 - o
        if np.isfinite(m):
            mar[a].append(m)
            mar[b].append(-m)
    return {p: (pts[p], float(np.mean(mar[p])) if mar[p] else 0.0) for p in planners}


def rank_key(cp):
    return sorted(cp, key=lambda p: (-cp[p][0], -cp[p][1]))


def main() -> None:
    calib = FrozenCalibration.load(CALIBRATION)
    all_tok = EvidenceStore(R / "goal_exam_full").all_tokens
    ev = split_tokens(SPLIT, "evaluation", all_tok)
    store = EvidenceStore(STORE, tokens=ev)
    store.gate = None
    with open(R / "general_eval_full" / "diffusiondrive" / "per_scene.csv") as f:
        log_of = {r["scene_token"]: r["log_name"] for r in csv.DictReader(f)}
    W = log_bootstrap_weights([log_of[t] for t in store.tokens], N_BOOT, 0)

    def score(p, common, w=None):
        return _aggregate(normalized_items(store, calib, {"goal": "safety", "planner": p, "common_exam": common}), _mean, weights=w)

    out = {"calibration": CALIBRATION, "store": str(STORE), "n_scenes": len(store.tokens), "pairs": {}}
    planners = sorted({p for pr in load_pairs() for p in pr})
    results = {}
    for a, b in load_pairs():
        name = pair_name((a, b))
        ex = pair_exam((a, b))
        if ex is None:
            out["pairs"][name] = {"planners": [a, b], "status": "failed" if (DONE / f"{name}.failed").exists() else "missing"}
            continue
        common, core = ex
        sa, sb = score(a, common), score(b, common)
        da = np.array([score(a, common, w) for w in W])
        db = np.array([score(b, common, w) for w in W])
        d = da - db
        ci = [float(c) for c in np.nanpercentile(d, [2.5, 97.5])]
        outcome = 1.0 if ci[0] > 0 else 0.0 if ci[1] < 0 else 0.5
        results[(a, b)] = (outcome, sa - sb)
        out["pairs"][name] = {"planners": [a, b], "status": "frozen", "exam": [(s["metric"], s["facet"]) for s in common],
                              "dropped_facets": core.get("group_exam", {}).get("dropped_facets", []),
                              "facet_vote_frequency": core["facet_vote_frequency"],
                              "scores": {a: sa, b: sb},
                              "ci": {a: [float(c) for c in np.nanpercentile(da, [2.5, 97.5])], b: [float(c) for c in np.nanpercentile(db, [2.5, 97.5])]},
                              "diff": sa - sb, "diff_ci": ci, "p_a_gt_b": float(np.nanmean(d > 0)), "outcome_a": outcome}
    cp = copeland(planners, results)
    out["copeland"] = {p: {"points": cp[p][0], "mean_margin": cp[p][1]} for p in rank_key(cp)}
    out["rl"] = {label: out["pairs"].get(pair_name((a, b)), {}) | {"before": a, "after": b} for a, b, label in RL}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ie_v6_pairs.json").write_text(json.dumps(out, indent=1))
    (OUT / "ie_v6_pairs.md").write_text(render(out))
    print(render(out))


def render(o) -> str:
    L = [f"# IE v3 pair exams (amendment v6: x = 2 planners, y >= 3 metrics) on safety ({o['n_scenes']} evaluation scenes)", "",
         f"Store `{Path(o['store']).name}`, calibration `{o['calibration']}`. 95% log-bootstrap CIs. A pair keeps the "
         "`road_departure` facet unless one of its two planners has DAC lineage (DDv2, ReCogDrive-RL).", "",
         "## A. Real training on PDMS, each in its own pair exam", "", "| comparison | exam | before | after | Δ (after − before) |", "|---|---|---|---|---|"]
    for label, r in o["rl"].items():
        if r.get("status") != "frozen":
            L.append(f"| {label} | {r.get('status', 'missing')} | | | |")
            continue
        a, b = r["before"], r["after"]
        sign = 1 if r["planners"][0] == a else -1
        lo, hi = sorted(sign * c for c in r["diff_ci"])
        L.append(f"| {label} | {', '.join(m for m, _ in r['exam'])} | {r['scores'][a]:.2f} [{r['ci'][a][0]:.2f}, {r['ci'][a][1]:.2f}] | "
                 f"{r['scores'][b]:.2f} [{r['ci'][b][0]:.2f}, {r['ci'][b][1]:.2f}] | {-sign * r['diff']:+.2f} [{-hi:+.2f}, {-lo:+.2f}] |")
    L += ["", "## B. All pair exams", "", "| A | B | exam (metric / facet) | dropped | min vote | S_A | S_B | S_A − S_B [95% CI] | result |", "|---|---|---|---|---|---|---|---|---|"]
    for name, g in o["pairs"].items():
        a, b = g["planners"]
        if g["status"] != "frozen":
            L.append(f"| {a} | {b} | {g['status']} | | | | | | |")
            continue
        res = {1.0: f"{a} safer", 0.0: f"{b} safer", 0.5: "tie (CI ∋ 0)"}[g["outcome_a"]]
        L.append(f"| {a} | {b} | " + "; ".join(f"{m} / {f}" for m, f in g["exam"]) + f" | {', '.join(g['dropped_facets']) or '-'} | "
                 f"{min(g['facet_vote_frequency'].values()):.1f} | {g['scores'][a]:.1f} | {g['scores'][b]:.1f} | "
                 f"{g['diff']:+.2f} [{g['diff_ci'][0]:+.2f}, {g['diff_ci'][1]:+.2f}] | {res} |")
    n = sum(g["status"] == "frozen" for g in o["pairs"].values())
    L += ["", f"{n} of {len(o['pairs'])} pairs frozen. With road kept: "
          f"{sum(g['status'] == 'frozen' and not g['dropped_facets'] for g in o['pairs'].values())}.", "",
          "## C. Ranking of the 8 planners from the pairwise results (Copeland: win 1, tie 0.5; tie-break mean margin)", "",
          "| rank | planner | points (of 7) | mean pairwise margin |", "|---|---|---|---|"]
    for i, (p, v) in enumerate(o["copeland"].items(), 1):
        L.append(f"| {i} | {p} | {v['points']:.1f} | {v['mean_margin']:+.2f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
