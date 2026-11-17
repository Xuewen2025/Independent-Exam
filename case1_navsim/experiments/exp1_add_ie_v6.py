"""
case1_navsim/experiments/exp1_add_ie_v6.py

Experiment 1, amendment v6 (2026-11-03, before session 3 is rated; user decision): adds the evaluator ie_v6 to key.json.
ie_v6 = IE v3 with PAIR exams (case1_navsim/experiments/ie_v6_pairs.py):
  - pair A/B of a scene is scored in the exam composed for exactly those 2 planners (frozen pair__<a>__<b> v1), so the
    road_departure facet is dropped only when A or B itself has DAC lineage, not when the third plan of the scene does;
  - pair_diff["ie_v6"]["safety"][ab] = S_A - S_B in that pair exam (NaN = abstains) -> pair accuracy and H5;
  - per-plan scene score (take-over AUC, planner-level tau) = ranking built from the scene's 3 pairwise results:
    200 x Copeland points (win 1, tie/abstain 0.5) + mean pairwise margin (|margin| <= 100, so it only breaks ties);
    NaN if all of the plan's pairs abstain.
Writes scores["ie_v6"], pair_diff["ie_v6"], ie_v6_exam into key.json, plus scene_scores_ie_v6.json.
New hashes go to prereg_hashes.json under "amendment_v6_ie_v6_pairs". ie_v3 (amendment v5) stays in key.json, descriptive.

Usage:
    PYTHONPATH=. python case1_navsim/experiments/exp1_add_ie_v6.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT  # noqa: E402

from case1_navsim.experiments.ie_v3_groups import CALIBRATION, STORE  # noqa: E402
from case1_navsim.experiments.ie_v6_pairs import copeland, pair_exam, pair_name, scene_scores  # noqa: E402
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402

OUT = RESULTS_ROOT / "exp1_external_validity"


def main() -> None:
    key_path = OUT / "key.json"
    key = json.load(open(key_path))
    if any("ie_v6" in e["scores"] for e in key["scenes"].values()):
        sys.exit("key.json already has ie_v6; amendments are written once")
    store = EvidenceStore(STORE)
    store.gate = None
    calib = FrozenCalibration.load(CALIBRATION)
    idx = {t: i for i, t in enumerate(store.tokens)}
    cache, per_scene_out, missing = {}, {}, set()
    for sid, e in sorted(key["scenes"].items()):
        i = idx[e["token"]]
        diffs, exams = {}, {}
        for ca, cb in combinations(sorted(e["plans"]), 2):
            pa, pb = e["plans"][ca], e["plans"][cb]
            pk = tuple(sorted((pa, pb)))
            if pk not in cache:
                ex = pair_exam(pk)
                cache[pk] = None if ex is None else (ex[0], {p: scene_scores(store, calib, p, ex[0]) for p in pk})
            if cache[pk] is None:
                missing.add(pair_name(pk))
                continue
            common, sc = cache[pk]
            diffs[ca + cb] = float(sc[pa][i] - sc[pb][i])
            exams[ca + cb] = {"exam": pair_name(pk), "metrics": [s["metric"] for s in common]}
        if missing:
            continue
        res = {(a, b): ((0.5 if not np.isfinite(d) or d == 0 else float(d > 0)), d) for (a, b), d in ((tuple(k), v) for k, v in diffs.items())}
        cp = copeland(sorted(e["plans"]), res)
        abstain = {c: all(not np.isfinite(d) for k, d in diffs.items() if c in k) for c in e["plans"]}
        e["scores"]["ie_v6"] = {"safety": {c: (float("nan") if abstain[c] else 200 * cp[c][0] + cp[c][1]) for c in e["plans"]}}
        e.setdefault("pair_diff", {})["ie_v6"] = {"safety": diffs}
        e["ie_v6_exam"] = exams
        per_scene_out[sid] = {"plan_score": e["scores"]["ie_v6"]["safety"], "pair_diff": diffs}
    if missing:
        sys.exit(f"pair exams not frozen yet: {sorted(missing)}")
    (OUT / "scene_scores_ie_v6.json").write_text(json.dumps(per_scene_out, indent=1))
    key["design"] = key["design"] + ("\n\nie_v6 (amendment v6, 2026-11-03, before session 3): IE v3 bank with PAIR exams; pair A/B is "
                                     "scored in the exam of exactly those 2 planners (pair_diff); per-plan score = within-scene Copeland "
                                     f"ranking from the 3 pairwise results; store {STORE.name}, calibration {CALIBRATION}; NaN = abstains.")
    json.dump(key, open(key_path, "w"), indent=1)

    hp = OUT / "prereg_hashes.json"
    h = json.load(open(hp))
    rel = lambda f: str(f.resolve().relative_to(REPO_ROOT))  # noqa: E731
    files = [key_path, OUT / "scene_scores_ie_v6.json", Path(__file__), REPO_ROOT / "case1_navsim/experiments/ie_v6_pairs.py",
             REPO_ROOT / "case1_navsim/experiments/exp1_external_validity_analysis.py", OUT / "PREREGISTRATION.md"]
    names = sorted({x["exam"] for e in key["scenes"].values() for x in e["ie_v6_exam"].values()})
    h["amendment_v6_ie_v6_pairs"] = {"written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                     "pair_manifests": {g: json.load(open(RESULTS_ROOT / "goal_exam" / "frozen_exams" / g / "v1.json"))["sha256"] for g in names},
                                     "sha256": {rel(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    json.dump(h, open(hp, "w"), indent=1)
    n = sum(np.isnan(v) for e in key["scenes"].values() for v in e["pair_diff"]["ie_v6"]["safety"].values())
    print(f"[exp1] ie_v6 added: {len(key['scenes'])} scenes, {len(names)} pair exams, {n} abstaining pairs of {3 * len(key['scenes'])}")


if __name__ == "__main__":
    main()
